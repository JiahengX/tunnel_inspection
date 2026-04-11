from __future__ import annotations

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import faiss
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder

from config import (
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DEVICE,
    FAISS_INDEX_PATH,
    INDEX_DIR,
    TOP_K,
    USE_RERANK,
    RERANK_MODEL_NAME,
)


@dataclass
class RetrievedChunk:
    """
    检索返回的 chunk 数据结构。

    字段说明：
        chunk_id: chunk 的唯一标识。
        doc_id: 文档 ID。
        source: 原始文件路径。
        page: 页码。
        content_type: 内容类型（text/table）。
        content: 文本内容。
        metadata: 附加元数据。
        score: 检索相似度分数（或重排序后的分数）。
        rank: 排名位置（1-based）。
    """
    chunk_id: str
    doc_id: str
    source: str
    page: int
    content_type: str
    content: str
    metadata: dict[str, Any]
    score: float
    rank: int


class Retriever:
    """
    检索器类，负责：
        • 加载 FAISS 索引和元数据
        • 查询向量化
        • top-k 检索
        • 可选的交叉编码器重排序
        • 返回结构化结果
    """

    def __init__(self) -> None:
        """
        初始化检索器。

        说明：
            1. 设置 PyTorch 线程限制，避免内存问题；
            2. 加载 embedding 模型（与建库时相同）；
            3. 加载 FAISS 索引；
            4. 加载索引元数据；
            5. 如果需要重排序，加载交叉编码器。
        """
        print("初始化检索器...")

        # 设置 PyTorch 线程限制，避免 Mac 上的内存问题
        torch.set_num_threads(1)
        if hasattr(torch, "set_num_interop_threads"):
            torch.set_num_interop_threads(1)

        # 加载 embedding 模型
        self.embedding_model = SentenceTransformer(
            EMBEDDING_MODEL_NAME,
            device=EMBEDDING_DEVICE,
        )

        # 加载 FAISS 索引
        if not FAISS_INDEX_PATH.exists():
            raise FileNotFoundError(f"索引文件不存在：{FAISS_INDEX_PATH}。请先运行 build_index.py")
        self.index = faiss.read_index(str(FAISS_INDEX_PATH))
        print(f"加载 FAISS 索引，包含 {self.index.ntotal} 个向量")

        # 加载元数据
        metadata_path = INDEX_DIR / "faiss_metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"元数据文件不存在：{metadata_path}")
        self.metadata = self._load_metadata(metadata_path)
        print(f"加载元数据，包含 {len(self.metadata)} 个 chunk")

        # 检查元数据与索引数量是否一致
        if len(self.metadata) != self.index.ntotal:
            print(f"警告：元数据数量 ({len(self.metadata)}) 与索引向量数量 ({self.index.ntotal}) 不一致")

        # 初始化重排序模型（如果需要）
        self.reranker = None
        if USE_RERANK:
            print(f"加载重排序模型：{RERANK_MODEL_NAME}")
            self.reranker = CrossEncoder(RERANK_MODEL_NAME)

    def _load_metadata(self, metadata_path: Path) -> list[dict[str, Any]]:
        """
        从 JSON 文件加载元数据。

        参数：
            metadata_path: 元数据文件路径。

        返回：
            元数据字典列表。
        """
        with metadata_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[RetrievedChunk]:
        """
        执行检索。

        参数：
            query: 查询文本。
            top_k: 返回的 chunk 数量（默认使用配置中的 TOP_K）。

        返回：
            RetrievedChunk 列表，按相关性排序。
        """
        # 1. 查询向量化
        query_embedding = self.embedding_model.encode(
            query,
            batch_size=1,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        if query_embedding.ndim == 2:
            query_embedding = query_embedding[0]
        query_embedding = query_embedding.astype("float32").reshape(1, -1)

        # 2. FAISS 检索（扩大 top_k 以便重排序筛选）
        search_k = top_k * 3 if USE_RERANK and self.reranker else top_k
        search_k = min(search_k, self.index.ntotal)

        scores, indices = self.index.search(query_embedding, search_k)
        scores = scores[0]  # shape: (search_k,)
        indices = indices[0]  # shape: (search_k,)

        # 3. 获取候选 chunk
        candidates = []
        for idx, (vector_idx, score) in enumerate(zip(indices, scores), start=1):
            if vector_idx < 0 or vector_idx >= len(self.metadata):
                continue  # FAISS 可能返回 -1 表示无效索引

            meta = self.metadata[vector_idx]
            candidate = RetrievedChunk(
                chunk_id=meta["chunk_id"],
                doc_id=meta["doc_id"],
                source=meta["source"],
                page=meta["page"],
                content_type=meta["content_type"],
                content=meta["content"],
                metadata=meta["metadata"],
                score=float(score),
                rank=idx,
            )
            candidates.append(candidate)

        # 4. 重排序（如果启用）
        if USE_RERANK and self.reranker and candidates:
            candidates = self._rerank(query, candidates, top_k)

        # 5. 截取 top_k
        final_candidates = candidates[:top_k]

        # 6. 重新计算排名（1-based）
        for rank, chunk in enumerate(final_candidates, start=1):
            chunk.rank = rank

        return final_candidates

    def _rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        """
        使用交叉编码器对候选结果进行重排序。

        参数：
            query: 查询文本。
            candidates: 候选 chunk 列表。
            top_k: 最终需要的数量。

        返回：
            重排序后的候选列表。
        """
        if not candidates:
            return []

        # 准备 (query, chunk_content) 对
        pairs = [(query, candidate.content) for candidate in candidates]

        # 计算重排序分数
        rerank_scores = self.reranker.predict(pairs)

        # 更新分数并排序
        for candidate, score in zip(candidates, rerank_scores):
            candidate.score = float(score)

        # 按重排序分数降序排列
        candidates.sort(key=lambda x: x.score, reverse=True)

        return candidates[:top_k]

    def print_results(self, query: str, results: list[RetrievedChunk], max_content_length: int = 200) -> None:
        """
        格式化打印检索结果。

        参数：
            query: 查询文本。
            results: 检索结果列表。
            max_content_length: 内容最大显示长度。
        """
        print(f"\n查询: 「{query}」")
        print(f"找到 {len(results)} 个相关结果:")
        print("-" * 80)

        for result in results:
            content_preview = result.content
            if len(content_preview) > max_content_length:
                content_preview = content_preview[:max_content_length] + "..."

            print(f"[#{result.rank}] 分数: {result.score:.4f}")
            print(f"    来源: {Path(result.source).name} (第 {result.page} 页)")
            print(f"    类型: {result.content_type}")
            print(f"    内容: {content_preview}")
            print(f"    Chunk ID: {result.chunk_id}")
            print("-" * 80)


def main() -> None:
    """
    检索器命令行测试入口。
    """
    import sys

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = input("请输入查询语句: ").strip()

    if not query:
        print("查询不能为空")
        return

    retriever = Retriever()
    results = retriever.retrieve(query)

    retriever.print_results(query, results)


if __name__ == "__main__":
    main()