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

try:
    from .config import (
        EMBEDDING_MODEL_NAME,
        EMBEDDING_DEVICE,
        FAISS_INDEX_PATH,
        INDEX_DIR,
        INDEX_EMBEDDINGS_PATH,
        TOP_K,
        USE_RERANK,
        RERANK_MODEL_NAME,
        USE_MMR,
        MMR_LAMBDA,
    )
except ImportError:  # Preserve direct execution of the existing prototype.
    from config import (
        EMBEDDING_MODEL_NAME,
        EMBEDDING_DEVICE,
        FAISS_INDEX_PATH,
        INDEX_DIR,
        INDEX_EMBEDDINGS_PATH,
        TOP_K,
        USE_RERANK,
        RERANK_MODEL_NAME,
        USE_MMR,
        MMR_LAMBDA,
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
        embedding: 向量embedding，用于MMR计算。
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
    embedding: np.ndarray = None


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

        # 加载 embeddings（用于 MMR 计算）
        self.chunk_embeddings: np.ndarray = None
        if INDEX_EMBEDDINGS_PATH.exists():
            self.chunk_embeddings = np.load(str(INDEX_EMBEDDINGS_PATH))
            print(f"加载 chunk embeddings: shape={self.chunk_embeddings.shape}")
        elif USE_MMR:
            print("警告：未找到 embeddings 文件，MMR 将使用 query embedding（效果可能不佳）")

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

    def _compute_embedding_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        计算两个向量的余弦相似度（假设已经normalize）。

        参数：
            emb1: 向量1。
            emb2: 向量2。

        返回：
            相似度分数。
        """
        return float(np.dot(emb1, emb2))

    def _mmr_select(
        self,
        candidates: list[RetrievedChunk],
        select_k: int,
        lambda_param: float,
    ) -> list[RetrievedChunk]:
        """
        MMR 贪心选择算法。

        公式：score = λ * sim(query, doc) - (1-λ) * max_sim(doc, selected_docs)

        参数：
            candidates: 候选chunk列表。
            select_k: 需要选择的数量。
            lambda_param: 相似度权重。

        返回：
            多样化选择后的chunk列表。
        """
        if len(candidates) <= select_k:
            return candidates

        selected: list[RetrievedChunk] = []
        selected_ids: set[str] = set()

        # 第一个：选择与query相似度最高的
        first_idx = max(range(len(candidates)), key=lambda i: candidates[i].score)
        selected.append(candidates[first_idx])
        selected_ids.add(candidates[first_idx].chunk_id)

        # 迭代选择剩余
        while len(selected) < select_k:
            best_mmr = -float("inf")
            best_idx = -1

            for i, chunk in enumerate(candidates):
                if chunk.chunk_id in selected_ids:
                    continue

                query_sim = chunk.score
                max_sim = max(
                    self._compute_embedding_similarity(chunk.embedding, s.embedding)
                    for s in selected
                )
                mmr_score = lambda_param * query_sim - (1 - lambda_param) * max_sim

                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = i

            if best_idx >= 0:
                selected.append(candidates[best_idx])
                selected_ids.add(candidates[best_idx].chunk_id)
            else:
                break

        return selected

    def retrieve(
        self,
        query: str,
        top_k: int = TOP_K,
        use_mmr: bool = USE_MMR,
        lambda_param: float = MMR_LAMBDA,
    ) -> list[RetrievedChunk]:
        """
        执行检索。

        参数：
            query: 查询文本。
            top_k: 返回的 chunk 数量（默认使用配置中的 TOP_K）。
            use_mmr: 是否启用 MMR 多样化。
            lambda_param: MMR 相似度权重，越接近1越注重相关性，越接近0越注重多样性。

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
        query_embedding = query_embedding.astype("float32")

        # 2. FAISS 检索（扩大 top_k 以便 MMR 和重排序筛选）
        need_more = (use_mmr or USE_RERANK) and self.reranker
        search_k = top_k * 4 if need_more else top_k
        search_k = min(search_k, self.index.ntotal)

        scores, indices = self.index.search(query_embedding.reshape(1, -1), search_k)
        scores = scores[0]  # shape: (search_k,)
        indices = indices[0]  # shape: (search_k,)

        # 3. 获取候选 chunk（包含 embedding 用于 MMR）
        candidates = []
        for rank_idx, (vector_idx, score) in enumerate(zip(indices, scores), start=1):
            if vector_idx < 0 or vector_idx >= len(self.metadata):
                continue  # FAISS 可能返回 -1 表示无效索引

            meta = self.metadata[vector_idx]
            # 使用该 chunk 在索引中的实际 embedding
            chunk_emb = self.chunk_embeddings[vector_idx] if self.chunk_embeddings is not None else query_embedding
            candidate = RetrievedChunk(
                chunk_id=meta["chunk_id"],
                doc_id=meta["doc_id"],
                source=meta["source"],
                page=meta["page"],
                content_type=meta["content_type"],
                content=meta["content"],
                metadata=meta["metadata"],
                score=float(score),
                rank=rank_idx,
                embedding=chunk_emb,
            )
            candidates.append(candidate)

        # 4. [MMR 阶段1] 初始多样化选择
        if use_mmr and candidates:
            candidates = self._mmr_select(candidates, select_k=top_k * 2, lambda_param=lambda_param)

        # 5. 重排序（如果启用）
        if USE_RERANK and self.reranker and candidates:
            candidates = self._rerank(query, candidates, top_k * 2)

        # 6. [MMR 阶段2] 重排后最终多样化
        if use_mmr and candidates:
            final_candidates = self._mmr_select(candidates, select_k=top_k, lambda_param=lambda_param)
        else:
            final_candidates = candidates[:top_k]

        # 7. 重新计算排名（1-based）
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
