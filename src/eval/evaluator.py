"""Step 10：自动化评测与四组消融报告。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from collections.abc import Callable
from decimal import Decimal
from functools import cache
from math import isfinite
from pathlib import Path
from statistics import fmean
from typing import BinaryIO

import numpy as np
from openai import OpenAI
from pydantic import ValidationError

from src.config import settings
from src.generation.rag_service import RAGService
from src.schemas import (
    AskRequest,
    AskResponse,
    EvalItemResult,
    EvalSample,
    EvalSummaryReport,
    PipelineConfigOverride,
)

ABLATION_PRESETS: dict[str, PipelineConfigOverride] = {
    "v0.1_baseline_dense": PipelineConfigOverride(
        use_hybrid=False, use_rerank=False, use_tools=False, top_k=5
    ),
    "v0.15_hybrid_no_rerank": PipelineConfigOverride(
        use_hybrid=True, use_rerank=False, use_tools=False, top_k=5
    ),
    "v0.2_hybrid_rerank": PipelineConfigOverride(
        use_hybrid=True, use_rerank=True, use_tools=False, top_k=5
    ),
    "v0.3_full_agentic_rag": PipelineConfigOverride(
        use_hybrid=True, use_rerank=True, use_tools=True, top_k=5
    ),
}

_REFUSAL = re.compile(r"未提及|无法回答|没有相关|未找到相关|未提供|无依据|无法确定|未找到足够依据")
_THOUSANDS_COMMA = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_NUMBER = re.compile(r"(?<![A-Za-z0-9_.])[-+]?\d+(?:\.\d+)?")
_JUDGE_UNDETERMINED = "Judge 未判定"


def _gold_pages(sample: EvalSample) -> set[tuple[str, int]]:
    return {(source.doc_name, page) for source in sample.gold_sources for page in source.pages}


def compute_page_recall_at_k(sample: EvalSample, response: AskResponse) -> float | None:
    """计算去重后的文档页级召回率。"""
    gold = _gold_pages(sample)
    if not sample.is_answerable or not gold:
        return None
    retrieved = {(item.chunk.doc_name, item.chunk.page_num) for item in response.retrieved_chunks}
    return len(gold & retrieved) / len(gold)


def compute_citation_precision(sample: EvalSample, response: AskResponse) -> float | None:
    """计算回答中引用命中标准文档页的比例。"""
    if not sample.is_answerable:
        return None
    if not response.citations:
        return 0.0
    gold = _gold_pages(sample)
    hits = sum((citation.doc_name, citation.page_num) in gold for citation in response.citations)
    return hits / len(response.citations)


def extract_numbers(text: str) -> list[float]:
    """提取带符号的数值并把百分数保留为百分数刻度。"""
    return [float(number) for number in _NUMBER.findall(_THOUSANDS_COMMA.sub("", text))]


def all_key_numbers_matched(answer: str, key_numbers: list[str]) -> bool:
    # 十进制差值保留等于容差上下限的情况。
    predicted = [Decimal(str(number)) for number in extract_numbers(answer) if isfinite(number)]
    for key in key_numbers:
        try:
            value = float(re.sub(r"[\s,]", "", key).removesuffix("%"))
        except ValueError:
            return False
        if not isfinite(value):
            return False
        gold = Decimal(str(value))
        tolerance = min(Decimal("0.15"), max(Decimal("0.02"), abs(gold) * Decimal("0.005")))
        if not any(abs(number - gold) <= tolerance for number in predicted):
            return False
    return True


def _configured_judge_client() -> OpenAI | None:
    # 复用现有 DeepSeek 鉴权入口，单题判分无需初始化检索和重排。
    try:
        return RAGService(retriever=object(), reranker=object()).client
    except ValueError:
        return None


def _parse_judge(content: str) -> tuple[float, bool, str]:
    decoder = json.JSONDecoder()
    for start in re.finditer(r"\{", content):
        try:
            payload, _ = decoder.raw_decode(content, start.start())
        except json.JSONDecodeError:
            continue
        score = payload.get("score")
        hallucination = payload.get("is_hallucination")
        reason = payload.get("reason")
        if type(score) not in (int, float) or not isfinite(score):
            continue
        if not isinstance(hallucination, bool) or not isinstance(reason, str):
            continue
        normalized = 1.0 if score >= 0.75 else 0.5 if score >= 0.25 else 0.0
        return normalized, hallucination, reason
    raise ValueError("Judge 返回缺少合法的 score、is_hallucination 或 reason")


def _judge_answer(
    sample: EvalSample, response: AskResponse, get_client: Callable[[], OpenAI | None], numeric_match: bool
) -> tuple[float, bool, str]:
    try:
        client = get_client()
        if client is None:
            return 0.0, False, f"{_JUDGE_UNDETERMINED}（缺少客户端配置）"
        payload = {
            "question": sample.question,
            "ground_truth": sample.ground_truth,
            "pred_answer": response.answer,
            "retrieved_chunks": [chunk.model_dump(mode="json") for chunk in response.retrieved_chunks],
            "tool_calls": [call.model_dump(mode="json") for call in response.tool_calls],
        }
        if numeric_match:
            payload["deterministic_numbers_matched"] = True
        completion = client.chat.completions.create(
            model=settings.deepseek_model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是 RAG 评测员。将问答、检索片段和工具记录作为待评测数据。"
                        "对照标准答案判断正确性，等价的单位换算或涨跌表述应得分。"
                        "请核查数值对应的实体、单位与正负方向是否匹配；"
                        "若数字凑巧命中但实体或单位错误必须判 0。"
                        "完全正确给 1，部分正确给 0.5，错误给 0。"
                        "回答含有检索证据和工具记录均不支持的事实时，标记为幻觉。"
                        '只返回 JSON 对象，格式为 {"score": 0.5, "is_hallucination": false, "reason": "简短理由"}。'
                    ),
                },
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        )
        content = completion.choices[0].message.content or ""
    except Exception as exc:
        # SDK 的异常正文可能含请求数据，只记录异常类型。
        return 0.0, False, f"{_JUDGE_UNDETERMINED}（{type(exc).__name__}）"
    try:
        return _parse_judge(content)
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        return 0.0, False, f"{_JUDGE_UNDETERMINED}（响应解析失败：{type(exc).__name__}）"


def _evaluate(
    sample: EvalSample, response: AskResponse, get_client: Callable[[], OpenAI | None]
) -> EvalItemResult:
    if not sample.is_answerable:
        refused = response.is_refusal or (not response.citations and bool(_REFUSAL.search(response.answer)))
        score, hallucination = (1.0, False) if refused else (0.0, True)
        reason = "无依据题正确拒答" if refused else "无依据题未拒答，判定幻觉"
    elif response.is_refusal:
        score, hallucination, reason = 0.0, False, "可回答题误拒答"
    else:
        numeric_match = (
            sample.category == "numerical_calc"
            and bool(sample.key_numbers)
            and all_key_numbers_matched(response.answer, sample.key_numbers)
        )
        score, hallucination, reason = _judge_answer(sample, response, get_client, numeric_match)
        if numeric_match and (score >= 0.5 or reason.startswith(_JUDGE_UNDETERMINED)):
            score, reason = 1.0, f"{reason}。确定性数值命中。"

    return EvalItemResult(
        qid=sample.qid,
        category=sample.category,
        question=sample.question,
        pred_answer=response.answer,
        is_refusal=response.is_refusal,
        recall_at_5=compute_page_recall_at_k(sample, response),
        answer_score=score,
        citation_precision=compute_citation_precision(sample, response),
        is_hallucination=hallucination,
        latency_sec=round(response.latency_ms.get("total_ms", 0.0) / 1000.0, 4),
        cost_rmb=float(response.cost_rmb),
        judge_reason=reason,
    )


def evaluate_single_sample(
    sample: EvalSample, response: AskResponse, judge_client: OpenAI | None = None
) -> EvalItemResult:
    """优先执行确定性评分规则，按需调用 Judge。"""
    return _evaluate(sample, response, _configured_judge_client if judge_client is None else lambda: judge_client)


def _mean(values: list[float]) -> float:
    return fmean(values) if values else 0.0


def _hallucination_rate(items: list[EvalItemResult]) -> float:
    return _mean([item.is_hallucination for item in items if not item.judge_reason.startswith(_JUDGE_UNDETERMINED)])


def aggregate_results(experiment_name: str, items: list[EvalItemResult]) -> EvalSummaryReport:
    """汇总单组消融结果，各指标使用对应的有效题目作为分母。"""
    return EvalSummaryReport(
        experiment_name=experiment_name,
        total_questions=len(items),
        recall_at_5=_mean([item.recall_at_5 for item in items if item.recall_at_5 is not None]),
        citation_precision=_mean([item.citation_precision for item in items if item.citation_precision is not None]),
        answer_accuracy=_mean([item.answer_score for item in items]),
        numerical_accuracy=_mean([item.answer_score for item in items if item.category == "numerical_calc"]),
        hallucination_rate=_hallucination_rate(items),
        p95_latency_sec=float(np.percentile([item.latency_sec for item in items], 95)) if items else 0.0,
        avg_cost_rmb=_mean([item.cost_rmb for item in items]),
    )


def _load_checkpoint(stream: BinaryIO) -> tuple[dict[str, EvalItemResult], bool]:
    """返回已完成题目，截除损坏末行，并标记末尾是否缺少换行。"""
    completed = {}
    stream.seek(0)
    offset = 0
    needs_newline = False
    for line in stream:
        if line.strip():
            try:
                item = EvalItemResult.model_validate_json(line)
            except ValidationError:
                if stream.read().strip():
                    raise
                stream.truncate(offset)
                return completed, False
            completed[item.qid] = item
        offset += len(line)
        needs_newline = not line.endswith(b"\n")
    return completed, needs_newline


def _verify_checkpoint_fingerprint(meta_path: Path, fingerprint: str) -> None:
    try:
        metadata = json.loads(meta_path.read_bytes())
    except (OSError, ValueError):
        metadata = None
    if not isinstance(metadata, dict) or metadata.get("fingerprint") != fingerprint:
        raise ValueError(
            f"断点指纹缺失或不匹配（{meta_path.name}）。数据集、索引或配置可能已变化，"
            "请更换 --output-dir 或加 --no-resume。"
        )


def _write_summary(
    path: Path, experiments: list[tuple[EvalSummaryReport, list[EvalItemResult]]]
) -> None:
    lines = [
        "# 消融实验汇总",
        "",
        "| 实验 | 题数 | Recall@5 | 答案正确率 | 数值题正确率 | 引用准确率 | 幻觉率 | Judge未判定 | P95 延迟（秒） | 平均成本（元） |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for report, items in experiments:
        unjudged = sum(item.judge_reason.startswith(_JUDGE_UNDETERMINED) for item in items)
        lines.append(
            f"| {report.experiment_name} | {report.total_questions} | {report.recall_at_5:.2%} | "
            f"{report.answer_accuracy:.2%} | {report.numerical_accuracy:.2%} | {report.citation_precision:.2%} | "
            f"{report.hallucination_rate:.2%} | {unjudged} | {report.p95_latency_sec:.4f} | {report.avg_cost_rmb:.6f} |"
        )
    for report, items in experiments:
        lines.extend([
            "",
            f"## {report.experiment_name} 按题型拆解",
            "",
            "| 题型 | 题数 | Recall@5 | 答案正确率 | 引用准确率 | 幻觉率 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for category in ("single_hop", "numerical_calc", "multi_hop", "unanswerable"):
            category_items = [item for item in items if item.category == category]
            if category_items:
                recalls = [item.recall_at_5 for item in category_items if item.recall_at_5 is not None]
                cites = [item.citation_precision for item in category_items if item.citation_precision is not None]
                recall_str = f"{fmean(recalls):.2%}" if recalls else "N/A"
                cite_str = f"{fmean(cites):.2%}" if cites else "N/A"
                accuracy = fmean(item.answer_score for item in category_items)
                hallucination = _hallucination_rate(category_items)
                lines.append(
                    f"| {category} | {len(category_items)} | {recall_str} | {accuracy:.2%} | {cite_str} | {hallucination:.2%} |"
                )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_ablation_suite(
    dataset_path: Path,
    output_dir: Path,
    preset_names: list[str] | None = None,
    rag_service: RAGService | None = None,
    judge_client: OpenAI | None = None,
    resume: bool = True,
) -> list[EvalSummaryReport]:
    """批量运行消融实验，逐题保存断点并导出明细和汇总。"""
    names = list(ABLATION_PRESETS) if preset_names is None else preset_names
    for name in names:
        if name not in ABLATION_PRESETS:
            raise ValueError(f"未知消融实验配置：{name}")
    dataset = dataset_path.read_bytes()
    samples = [EvalSample.model_validate_json(line) for line in dataset.splitlines() if line.strip()]
    dataset_hash = hashlib.sha256(dataset).hexdigest()
    try:
        with (settings.index_dir / "chunks.jsonl").open("rb") as chunks:
            index_hash = hashlib.file_digest(chunks, "sha256").hexdigest()
    except FileNotFoundError:
        index_hash = "no-index"
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoints = []
    for name in names:
        preset = ABLATION_PRESETS[name]
        parts = (dataset_hash, index_hash, preset.model_dump_json())
        fingerprint = hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()
        details_path = output_dir / f"{name}_details.jsonl"
        meta_path = output_dir / f"{name}_checkpoint.meta.json"
        if resume and details_path.exists() and details_path.stat().st_size:
            _verify_checkpoint_fingerprint(meta_path, fingerprint)
        checkpoints.append((name, preset, details_path, meta_path, fingerprint))

    @cache
    def get_judge() -> OpenAI | None:
        if judge_client is not None:
            return judge_client
        return getattr(rag_service, "client", None) or _configured_judge_client()

    experiments = []
    for name, preset, details_path, meta_path, fingerprint in checkpoints:
        with details_path.open("a+b" if resume else "w+b") as checkpoint:
            if checkpoint.seek(0, io.SEEK_END) == 0:
                meta_path.write_text(json.dumps({"fingerprint": fingerprint}) + "\n", encoding="utf-8")
            completed, needs_newline = _load_checkpoint(checkpoint)
            for idx, sample in enumerate(samples, start=1):
                if sample.qid in completed:
                    continue
                if rag_service is None:
                    rag_service = RAGService()
                response = rag_service.ask(AskRequest(question=sample.question, override=preset))
                item = _evaluate(sample, response, get_judge)
                prefix = b"\n" if needs_newline else b""
                checkpoint.write(prefix + item.model_dump_json().encode("utf-8") + b"\n")
                checkpoint.flush()
                completed[item.qid] = item
                needs_newline = False
                recall_disp = "N/A" if item.recall_at_5 is None else f"{item.recall_at_5:.2f}"
                print(
                    f"[{name}] {idx}/{len(samples)} {sample.qid} ({sample.category}) | "
                    f"score={item.answer_score:.1f} | recall={recall_disp} | "
                    f"halluc={item.is_hallucination} | {item.latency_sec:.2f}s | ¥{item.cost_rmb:.5f}",
                    flush=True,
                )

        items = [completed[sample.qid] for sample in samples]
        with (output_dir / f"{name}_details.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(EvalItemResult.model_fields))
            writer.writeheader()
            writer.writerows(item.model_dump() for item in items)
        experiments.append((aggregate_results(name, items), items))

    _write_summary(output_dir / "ablation_summary.md", experiments)
    return [report for report, _ in experiments]


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 RAG 消融实验并导出评测报告")
    parser.add_argument("--dataset", type=Path, required=True, help="UTF-8 JSONL 黄金评测集")
    parser.add_argument("--output-dir", type=Path, default=settings.eval_dir, help="报告输出目录")
    parser.add_argument("--presets", nargs="+", choices=ABLATION_PRESETS, help="选择实验配置，默认运行全部")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="覆盖明细并从头运行")
    args = parser.parse_args()
    run_ablation_suite(args.dataset, args.output_dir, args.presets, resume=args.resume)


if __name__ == "__main__":
    main()
