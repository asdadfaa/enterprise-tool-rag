"""Step 04：FAISS 稠密检索 + BM25 稀疏检索 + RRF 倒数秩融合召回器。

对应编码任务卡：docs/deepseek_prompts/step_04_hybrid_retriever.md
"""

from __future__ import annotations

from pathlib import Path
from src.config import settings
from src.schemas import RetrievedChunk


class HybridRetriever:
    """加载本地持久化的 FAISS、BM25 与 chunks.jsonl，支持单路稠密或双路 RRF 混合召回。"""

    def __init__(
        self,
        index_dir: Path = settings.index_dir,
        embedding_model_dir: Path = settings.embedding_model_dir,
        device: str | None = None,
    ) -> None:
        self.index_dir = index_dir
        self.embedding_model_dir = embedding_model_dir
        self.device = device or settings.resolve_device()
        # TODO [Step 04]: 加载 chunks.jsonl、faiss.index、bm25.pkl 与 SentenceTransformer 模型

    def retrieve(
        self,
        query: str,
        top_k: int = settings.rerank_candidates,
        use_hybrid: bool = True,
    ) -> list[RetrievedChunk]:
        """执行召回并返回候选切片列表。

        核心防坑约束：
        1. **BGE 查询指令前缀**：对用户 `query` 编码向量时，**必须拼接**
           `settings.bge_query_instruction + query`，并开启 `normalize_embeddings=True`！
        2. 当 `use_hybrid=False`（用于 Baseline 消融对比）时，仅返回 FAISS 稠密检索前 `top_k` 结果。
        3. 当 `use_hybrid=True` 时，分别取 FAISS `settings.dense_top_k` 与 BM25 `settings.bm25_top_k`，
           按倒数秩融合公式计算：
           `rrf_score(d) = 1 / (rrf_k + dense_rank) + 1 / (rrf_k + bm25_rank)`（未命中某一路则该项为 0），
           按 `rrf_score` 降序返回前 `top_k` 个 `RetrievedChunk`。
        """
        raise NotImplementedError("请使用 docs/deepseek_prompts/step_04_hybrid_retriever.md 指导 DeepSeek 实现")
