"""Step 05：基于 BAAI/bge-reranker-base 的交叉编码重排与低置信度拒答判定。

对应编码任务卡：docs/deepseek_prompts/step_05_reranker.md
"""

from __future__ import annotations

from pathlib import Path
from src.config import settings
from src.schemas import RetrievedChunk


class LocalReranker:
    """使用 CrossEncoder 对粗排候选集做精细语义重排并输出 [0, 1] 置信度。"""

    def __init__(
        self,
        reranker_model_dir: Path = settings.reranker_model_dir,
        device: str | None = None,
    ) -> None:
        self.reranker_model_dir = reranker_model_dir
        self.device = device or settings.resolve_device()
        # TODO [Step 05]: 加载 sentence_transformers.CrossEncoder

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = settings.final_top_k,
    ) -> tuple[list[RetrievedChunk], bool]:
        """对候选切片重排，返回 `(top_k_chunks, is_low_confidence)`。

        设计约束：
        1. 构造 `[(query, item.chunk.text) for item in candidates]` 批量推理，通过 Sigmoid 将原始
           logit 映射为 `0.0 ~ 1.0` 的概率值写入 `item.rerank_score`。
        2. 按 `rerank_score` 降序截断前 `top_k` 条。
        3. 若候选为空，或排名第 1 的 `rerank_score < settings.rerank_score_threshold`，
           则 `is_low_confidence = True`（供上层直接触发无依据拒答兜底）。
        """
        raise NotImplementedError("请使用 docs/deepseek_prompts/step_05_reranker.md 指导 DeepSeek 实现")
