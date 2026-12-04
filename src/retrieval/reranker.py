"""Step 05：基于 BAAI/bge-reranker-base 的交叉编码重排与低置信度拒答判定。

对应编码任务卡：docs/deepseek_prompts/step_05_reranker.md
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.config import settings
from src.schemas import RetrievedChunk


class LocalReranker:
    """使用 CrossEncoder 对粗排候选集做精细语义重排并输出 [0, 1] 置信度。"""

    def __init__(
        self,
        reranker_model_dir: Path = settings.reranker_model_dir,
        device: str | None = None,
    ) -> None:
        self.reranker_model_dir = Path(reranker_model_dir)
        self.device = device or settings.resolve_device()
        if not self.reranker_model_dir.is_dir() or not any(self.reranker_model_dir.iterdir()):
            raise FileNotFoundError(
                f"重排模型目录不存在、不是目录或为空：{self.reranker_model_dir}。"
                "请先运行 uv run python scripts/download_models.py"
            )

        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(str(self.reranker_model_dir), max_length=512, device=self.device)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = settings.final_top_k,
    ) -> tuple[list[RetrievedChunk], bool]:
        """按相关性给候选副本排序，返回前 top_k 条与低置信度标记。"""
        stripped_query = query.strip()
        if not candidates or not stripped_query or top_k <= 0:
            return [], True

        pairs = [(stripped_query, item.chunk.text) for item in candidates]
        # 透传原始 logit，避免 CrossEncoder 的默认 Sigmoid 重复压缩分数。
        raw_logits = self.model.predict(
            pairs, activation_fn=lambda x: x, batch_size=16, show_progress_bar=False
        )
        logits = np.asarray(raw_logits, dtype=np.float64).reshape(-1)
        if len(logits) != len(candidates):
            raise ValueError(f"重排分数数量 {len(logits)} 与候选数量 {len(candidates)} 不一致")

        scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        ranked = [
            item.model_copy(update={"rerank_score": float(score)})
            for item, score in zip(candidates, scores)
        ]
        ranked.sort(key=lambda item: item.rerank_score, reverse=True)
        top_chunks = ranked[:top_k]
        is_low_confidence = top_chunks[0].rerank_score < settings.rerank_score_threshold
        return top_chunks, is_low_confidence


if __name__ == "__main__":
    from src.retrieval.hybrid_retriever import HybridRetriever

    retriever = HybridRetriever()
    reranker = LocalReranker()
    for query in (
        "ERR-4012 怎么处理",
        "差旅住宿报销标准",
        "今天杭州西湖门票多少钱以及如何做红烧肉？",
    ):
        hits, is_low_confidence = reranker.rerank(query, retriever.retrieve(query), top_k=3)
        print(f"\n{query} | is_low_confidence={is_low_confidence}")
        for hit in hits:
            print(
                f"{hit.chunk.doc_name} 第 {hit.chunk.page_num} 页 | "
                f"rerank_score={hit.rerank_score:.6f}"
            )
