from __future__ import annotations

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import torch

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_DEVICE,
    EMBEDDING_MODEL_NAME,
    FAISS_INDEX_PATH,
    INDEX_DIR,
    PARSED_DATA_DIR,
    REBUILD_INDEX,
)
from parser import PDFParser, ParsedChunk


PARSED_JSONL_PATH = PARSED_DATA_DIR / "parsed_chunks.jsonl"
INDEX_METADATA_PATH = INDEX_DIR / "faiss_metadata.json"
INDEX_EMBEDDINGS_PATH = INDEX_DIR / "faiss_embeddings.npy"


@dataclass
class IndexedChunk:
    """
    用于向量化和索引的标准化 chunk。

    字段说明：
        chunk_id: chunk 的唯一标识。
        doc_id: 文档 ID。
        source: 原始文件路径。
        page: 页码。
        content_type: 内容类型，通常为 text 或 table。
        content: 最终参与向量化的文本内容。
        metadata: 附加元数据，后续检索返回时会一起带回。
    """

    chunk_id: str
    doc_id: str
    source: str
    page: int
    content_type: str
    content: str
    metadata: dict[str, Any]


class IngestPipeline:
    """
    数据入库流水线。

    整体流程：
        1. 调用 parser 解析 PDF，得到 ParsedChunk；
        2. 将解析结果保存为 JSONL，便于调试和复用；
        3. 对 text 类型 chunk 做进一步切分；
        4. 使用 embedding 模型将 chunk 文本转为向量；
        5. 建立并保存 FAISS 索引；
        6. 同时保存索引对应的 metadata，便于后续检索回溯原文。
    """

    def __init__(self) -> None:
        """
        初始化入库流水线。

        说明：
            1. 创建解析器实例；
            2. 加载 embedding 模型；
            3. 准备输出目录。
        """
        torch.set_num_threads(1)
        if hasattr(torch, "set_num_interop_threads"):
            torch.set_num_interop_threads(1)
        self.parser = PDFParser()
        self.embedding_model = SentenceTransformer(
            EMBEDDING_MODEL_NAME,
            device=EMBEDDING_DEVICE,
        )

        PARSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        INDEX_DIR.mkdir(parents=True, exist_ok=True)

    def run(self) -> tuple[faiss.Index, list[IndexedChunk]]:
        """
        执行完整的入库流程。

        返回：
            一个二元组：
                - FAISS 索引对象
                - 与索引一一对应的 IndexedChunk 列表

        说明：
            1. 如果 FAISS_INDEX_PATH 存在且 REBUILD_INDEX=False，直接加载现有索引；
            2. 否则执行完整的解析→切分→向量化→建索引流程。
        """
        if FAISS_INDEX_PATH.exists() and not REBUILD_INDEX:
            print(f"检测到已有索引文件：{FAISS_INDEX_PATH}")
            print("当前 REBUILD_INDEX=False，直接加载现有索引")
            return self.load_existing_index()

        print("开始重建索引...")
        parsed_chunks = self.parser.parse_all_pdfs()
        self.parser.save_to_jsonl(parsed_chunks, PARSED_JSONL_PATH)

        indexed_chunks = self.build_indexed_chunks(parsed_chunks)
        index = self.build_faiss_index(indexed_chunks)

        self.save_metadata(indexed_chunks, INDEX_METADATA_PATH)
        faiss.write_index(index, str(FAISS_INDEX_PATH))

        return index, indexed_chunks

    def build_indexed_chunks(self, parsed_chunks: list[ParsedChunk]) -> list[IndexedChunk]:
        """
        将 parser 输出的 ParsedChunk 转成真正用于索引的 IndexedChunk。

        参数：
            parsed_chunks: parser 解析得到的原始 chunk 列表。

        返回：
            可直接用于 embedding 和 FAISS 建库的 IndexedChunk 列表。

        说明：
            1. text 类型会进一步做切分，避免单页文本过长影响检索效果；
            2. table 类型默认直接保留，不再额外切分；
            3. 每个新生成的 chunk 都会继承原始 metadata，并补充 parent_chunk_id。
        """
        indexed_chunks: list[IndexedChunk] = []

        for parsed_chunk in parsed_chunks:
            if parsed_chunk.content_type == "text":
                split_contents = self.split_text(parsed_chunk.content)
                for split_index, split_content in enumerate(split_contents, start=1):
                    indexed_chunks.append(
                        IndexedChunk(
                            chunk_id=f"{parsed_chunk.chunk_id}_split_{split_index}",
                            doc_id=parsed_chunk.doc_id,
                            source=parsed_chunk.source,
                            page=parsed_chunk.page,
                            content_type=parsed_chunk.content_type,
                            content=split_content,
                            metadata={
                                **parsed_chunk.metadata,
                                "parent_chunk_id": parsed_chunk.chunk_id,
                                "split_index": split_index,
                            },
                        )
                    )
            else:
                indexed_chunks.append(
                    IndexedChunk(
                        chunk_id=parsed_chunk.chunk_id,
                        doc_id=parsed_chunk.doc_id,
                        source=parsed_chunk.source,
                        page=parsed_chunk.page,
                        content_type=parsed_chunk.content_type,
                        content=parsed_chunk.content,
                        metadata=parsed_chunk.metadata,
                    )
                )

        return indexed_chunks

    def split_text(self, text: str) -> list[str]:
        """
        将长文本按固定窗口切分成多个小块。

        参数：
            text: 待切分的文本。

        返回：
            切分后的字符串列表。

        说明：
            1. 当前采用最简单稳定的字符级滑动窗口切分；
            2. 每个 chunk 的长度由 CHUNK_SIZE 控制；
            3. 相邻 chunk 之间保留 CHUNK_OVERLAP 个字符重叠，减少上下文断裂；
            4. 如果文本长度本来就不超过 CHUNK_SIZE，则直接返回原文本。
        """
        text = text.strip()
        if not text:
            return []

        if len(text) <= CHUNK_SIZE:
            return [text]

        step = CHUNK_SIZE - CHUNK_OVERLAP
        if step <= 0:
            raise ValueError("CHUNK_SIZE 必须大于 CHUNK_OVERLAP")

        chunks = []
        for start in range(0, len(text), step):
            end = start + CHUNK_SIZE
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            if end >= len(text):
                break

        return chunks

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """
        将文本列表转成向量矩阵。

        参数：
            texts: 待向量化的文本列表。

        返回：
            shape 为 (N, D) 的 numpy 数组，其中：
                N 是文本数量，D 是 embedding 维度。

        说明：
            1. normalize_embeddings=True 表示对向量做归一化；
            2. 归一化后可直接使用内积（Inner Product）近似余弦相似度；
            3. 输出统一转为 float32，便于 FAISS 使用。
        """
        if not texts:
            raise ValueError("texts 不能为空，无法进行向量化")

        embeddings: list[np.ndarray] = []

        for index, text in enumerate(texts, start=1):
            print(f"正在向量化第 {index}/{len(texts)} 条文本")
            embedding = self.embedding_model.encode(
                text,
                batch_size=1,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )

            if embedding.ndim == 2:
                embedding = embedding[0]

            embeddings.append(embedding.astype("float32"))

        return np.vstack(embeddings)

    def build_faiss_index(self, indexed_chunks: list[IndexedChunk]) -> faiss.Index:
        """
        根据 IndexedChunk 列表建立 FAISS 索引。

        参数：
            indexed_chunks: 已标准化的索引 chunk 列表。

        返回：
            建立好的 FAISS 索引对象。

        说明：
            1. 当前使用 IndexFlatIP，适合中小规模项目，简单稳定；
            2. 因为 embedding 已经归一化，所以内积可作为相似度分数；
            3. 如果后续数据规模变大，可以再升级成 IVF、HNSW 等更复杂索引结构；
            4. embeddings 会保存到 faiss_embeddings.npy，用于 MMR 计算。
        """
        if not indexed_chunks:
            raise ValueError("indexed_chunks 为空，无法建立索引")

        texts = [chunk.content for chunk in indexed_chunks]
        embeddings = self.embed_texts(texts)

        # 保存 embeddings 以便后续 MMR 使用
        np.save(str(INDEX_EMBEDDINGS_PATH), embeddings)
        print(f"Embeddings 已保存到: {INDEX_EMBEDDINGS_PATH}")

        embedding_dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(embedding_dim)
        index.add(embeddings)

        return index

    def load_metadata(self, metadata_path: str | Path) -> list[IndexedChunk]:
        """
        从 metadata 文件加载 IndexedChunk 列表。

        参数：
            metadata_path: metadata 文件路径。

        返回：
            加载的 IndexedChunk 列表。
        """
        metadata_path = Path(metadata_path)
        if not metadata_path.exists():
            raise FileNotFoundError(f"metadata 文件不存在：{metadata_path}")

        with metadata_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        indexed_chunks = []
        for item in data:
            # 将字典转换回 IndexedChunk 对象
            chunk = IndexedChunk(
                chunk_id=item["chunk_id"],
                doc_id=item["doc_id"],
                source=item["source"],
                page=item["page"],
                content_type=item["content_type"],
                content=item["content"],
                metadata=item["metadata"]
            )
            indexed_chunks.append(chunk)

        return indexed_chunks

    def load_existing_index(self) -> tuple[faiss.Index, list[IndexedChunk]]:
        """
        加载现有的 FAISS 索引和 metadata。

        返回：
            二元组：(FAISS 索引对象, IndexedChunk 列表)
        """
        if not FAISS_INDEX_PATH.exists():
            raise FileNotFoundError(f"索引文件不存在：{FAISS_INDEX_PATH}")
        if not INDEX_METADATA_PATH.exists():
            raise FileNotFoundError(f"metadata 文件不存在：{INDEX_METADATA_PATH}")

        print(f"加载现有索引：{FAISS_INDEX_PATH}")
        index = faiss.read_index(str(FAISS_INDEX_PATH))
        indexed_chunks = self.load_metadata(INDEX_METADATA_PATH)

        print(f"加载成功：索引包含 {index.ntotal} 个向量，{len(indexed_chunks)} 个 chunk")
        return index, indexed_chunks

    def load_embeddings(self) -> np.ndarray:
        """
        加载保存的 embeddings。

        返回：
            shape 为 (N, D) 的 numpy 数组。
        """
        if not INDEX_EMBEDDINGS_PATH.exists():
            raise FileNotFoundError(f"embeddings 文件不存在：{INDEX_EMBEDDINGS_PATH}，请重建索引")
        embeddings = np.load(str(INDEX_EMBEDDINGS_PATH))
        print(f"加载 embeddings: shape={embeddings.shape}")
        return embeddings

    def save_metadata(self, indexed_chunks: list[IndexedChunk], output_path: str | Path) -> None:
        """
        保存索引对应的 metadata。

        参数：
            indexed_chunks: 已用于建索引的 chunk 列表。
            output_path: metadata 输出路径。

        说明：
            检索阶段通常只会先返回向量索引位置，因此需要额外保存一份
            metadata 文件，把索引位置映射回原始 chunk 内容和来源信息。
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        payload = [asdict(chunk) for chunk in indexed_chunks]
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


def main() -> None:
    """
    脚本入口函数，用于执行完整入库流程并打印基本结果。
    """
    pipeline = IngestPipeline()
    index, indexed_chunks = pipeline.run()

    print(f"解析结果已保存到: {PARSED_JSONL_PATH}")
    print(f"FAISS 索引已保存到: {FAISS_INDEX_PATH}")
    print(f"索引 metadata 已保存到: {INDEX_METADATA_PATH}")
    print(f"最终入库 chunk 数量: {len(indexed_chunks)}")
    print(f"FAISS 向量条目数量: {index.ntotal}")


if __name__ == "__main__":
    main()