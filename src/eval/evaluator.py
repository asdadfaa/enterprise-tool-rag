"""Step 10：六维指标自动化评测与三轮消融对比报告生成器。

对应编码任务卡：docs/deepseek_prompts/step_10_evaluator.md
"""

from __future__ import annotations

from pathlib import Path
from src.schemas import (
    AskResponse,
    EvalItemResult,
    EvalSample,
    EvalSummaryReport,
    PipelineConfigOverride,
)

# 预设三组标准消融实验配置（一键跑出评测报告核心对比表）
ABLATION_PRESETS: dict[str, PipelineConfigOverride] = {
    "v0.1_baseline_dense": PipelineConfigOverride(
        use_hybrid=False, use_rerank=False, use_tools=False, top_k=5
    ),
    "v0.2_hybrid_rerank": PipelineConfigOverride(
        use_hybrid=True, use_rerank=True, use_tools=False, top_k=5
    ),
    "v0.3_full_agentic_rag": PipelineConfigOverride(
        use_hybrid=True, use_rerank=True, use_tools=True, top_k=5
    ),
}


def compute_page_recall_at_k(sample: EvalSample, response: AskResponse) -> float | None:
    """确定性计算单道可回答题的页码级 Recall@5（无依据拒答题返回 None）。"""
    raise NotImplementedError("请使用 docs/deepseek_prompts/step_10_evaluator.md 指导 DeepSeek 实现")


def compute_citation_precision(sample: EvalSample, response: AskResponse) -> float | None:
    """确定性计算模型输出的引用角标命中标准 `(doc_name, pages)` 的准确率。"""
    raise NotImplementedError("请使用 docs/deepseek_prompts/step_10_evaluator.md 指导 DeepSeek 实现")


def evaluate_single_sample(sample: EvalSample, response: AskResponse) -> EvalItemResult:
    """综合规则匹配（拒答/数值容差）与低温 Judge 模型评估单题答案正确率与幻觉。"""
    raise NotImplementedError("请使用 docs/deepseek_prompts/step_10_evaluator.md 指导 DeepSeek 实现")


def run_ablation_suite(
    dataset_path: Path,
    output_dir: Path,
    preset_names: list[str] | None = None,
) -> list[EvalSummaryReport]:
    """按预设配置批量运行评测集（支持断点续跑），输出逐题 CSV 与汇总 Markdown 表格。"""
    raise NotImplementedError("请使用 docs/deepseek_prompts/step_10_evaluator.md 指导 DeepSeek 实现")
