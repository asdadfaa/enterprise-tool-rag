import csv
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from src.eval import evaluator
from src.schemas import AskResponse, EvalItemResult, EvalSample


def sample(**kwargs):
    fields = {
        "qid": "Q1",
        "category": "single_hop",
        "question": "营业额是多少？",
        "ground_truth": "营业额为 100 元。",
        "gold_sources": [{"doc_name": "年报.pdf", "pages": [1, 2, 2]}],
    }
    return EvalSample(**(fields | kwargs))


def response(answer="营业额为 100 元。", *, pages=(), citations=(), **kwargs):
    return AskResponse(
        question="营业额是多少？",
        answer=answer,
        retrieved_chunks=[
            {"chunk": {"chunk_id": str(i), "doc_name": doc, "page_num": page, "text": "营业额 100 元"}}
            for i, (doc, page) in enumerate(pages)
        ],
        citations=[
            {"ref_id": i, "doc_name": doc, "page_num": page, "snippet": "营业额 100 元"}
            for i, (doc, page) in enumerate(citations, start=1)
        ],
        latency_ms={"total_ms": 1234.567, "llm_ms": 999},
        cost_rmb=0.003,
        **kwargs,
    )


def judge(content='{"score": 1, "is_hallucination": false, "reason": "有证据"}'):
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(estimated_cost_rmb=100, total_ms=99999),
    )
    return client


@pytest.mark.parametrize(
    ("pages", "expected"),
    [
        ([("年报.pdf", 1), ("年报.pdf", 2), ("年报.pdf", 2)], 1.0),
        ([("年报.pdf", 1), ("年报.pdf", 1)], 0.5),
        ([("另一份年报.pdf", 1), ("年报.pdf", 3)], 0.0),
        ([], 0.0),
    ],
)
def test_page_recall_counts_distinct_document_pages(pages, expected):
    assert evaluator.compute_page_recall_at_k(sample(), response(pages=pages)) == expected


@pytest.mark.parametrize(
    ("citations", "expected"),
    [
        ([("年报.pdf", 1), ("年报.pdf", 2)], 1.0),
        ([("年报.pdf", 1), ("年报.pdf", 1), ("另一份年报.pdf", 1)], 2 / 3),
        ([], 0.0),
    ],
)
def test_citation_precision_counts_individual_citations(citations, expected):
    assert evaluator.compute_citation_precision(sample(), response(citations=citations)) == expected


def test_retrieval_metrics_skip_unanswerable_questions_and_recall_requires_gold():
    predicted = response(pages=[("年报.pdf", 1)], citations=[("年报.pdf", 1)])
    unanswerable = sample(category="unanswerable", is_answerable=False)
    assert evaluator.compute_page_recall_at_k(unanswerable, predicted) is None
    assert evaluator.compute_citation_precision(unanswerable, predicted) is None
    assert evaluator.compute_page_recall_at_k(sample(gold_sources=[]), predicted) is None
    assert evaluator.compute_citation_precision(sample(gold_sources=[]), predicted) == 0.0


def test_extract_numbers_handles_grouping_signs_and_error_codes():
    numbers = evaluator.extract_numbers("营业额 92,495,525,118.30 元，同比 -15.10%，增加 +3，错误 ERR-4012")
    assert numbers[:3] == [92495525118.30, -15.10, 3.0]
    assert -4012.0 not in numbers


@pytest.mark.parametrize(
    ("answer", "keys", "expected"),
    [
        ("92,495,525,118.30 元；-15.1%", ["92,495,525,118.30", " -15.10 % "], True),
        ("EPS 1.44", ["1.297"], False),
        ("EPS 1.317", ["1.297"], True),
        ("101.15", ["101"], True),
        ("101.151", ["101"], False),
        ("100", ["100", "缺失"], False),
        ("100", ["100", "200"], False),
        ("100", ["NaN"], False),
    ],
)
def test_key_numbers_use_bounded_relative_tolerance(answer, keys, expected):
    assert evaluator.all_key_numbers_matched(answer, keys) is expected


@pytest.mark.parametrize(
    ("answer", "flag", "citations", "score", "hallucination"),
    [
        ("拒答", True, [], 1.0, False),
        ("年报未提供相关资料。", False, [], 1.0, False),
        ("年报未提供相关资料。", False, [("年报.pdf", 1)], 0.0, True),
        ("预计是 100 万元。", False, [], 0.0, True),
    ],
)
def test_unanswerable_rules_skip_judge(answer, flag, citations, score, hallucination):
    client = judge()
    item = evaluator.evaluate_single_sample(
        sample(category="unanswerable", is_answerable=False),
        response(answer, is_refusal=flag, citations=citations),
        client,
    )
    assert (item.answer_score, item.is_hallucination) == (score, hallucination)
    assert item.judge_reason
    client.chat.completions.create.assert_not_called()


def test_answerable_refusal_skips_judge_even_when_numbers_match():
    client = judge()
    item = evaluator.evaluate_single_sample(
        sample(category="numerical_calc", key_numbers=["100"]),
        response(is_refusal=True),
        client,
    )
    assert (item.answer_score, item.is_hallucination) == (0.0, False)
    assert "误拒答" in item.judge_reason
    client.chat.completions.create.assert_not_called()


@pytest.mark.parametrize(("judge_score", "expected"), [(0, 0.0), (0.5, 1.0), (1, 1.0)])
def test_numeric_match_respects_judge_and_keeps_hallucination(judge_score, expected):
    client = judge(json.dumps({"score": judge_score, "is_hallucination": True, "reason": "单位核查"}))
    item = evaluator.evaluate_single_sample(
        sample(category="numerical_calc", key_numbers=["100"]), response("营业额为 100 万元。"), client
    )
    assert (item.answer_score, item.is_hallucination) == (expected, True)
    assert "单位核查" in item.judge_reason
    messages = client.chat.completions.create.call_args.kwargs["messages"]
    assert json.loads(messages[-1]["content"])["deterministic_numbers_matched"] is True
    assert "实体、单位与正负方向" in messages[0]["content"]


def test_numeric_miss_falls_back_to_semantic_judgment_with_evidence_and_tool_trace():
    client = judge('说明\n```json\n{"score": 0.82, "is_hallucination": false, "reason": "下降方向一致"}\n```')
    question = sample(category="numerical_calc", key_numbers=["-15.10"], ground_truth="同比 -15.10%")
    predicted = response(
        "同比下降 15.10%",
        pages=[("年报.pdf", 1)],
        tool_calls=[{"tool_name": "calculate", "arguments": {"expression": "85-100"}, "result": "-15"}],
    )
    item = evaluator.evaluate_single_sample(question, predicted, client)
    call = client.chat.completions.create.call_args.kwargs
    assert call["model"] == "deepseek-chat"
    assert call["temperature"] == 0.0
    assert call["response_format"] == {"type": "json_object"}
    payload = json.loads(call["messages"][-1]["content"])
    assert payload["question"] == question.question
    assert payload["ground_truth"] == question.ground_truth
    assert payload["pred_answer"] == predicted.answer
    assert payload["retrieved_chunks"][0]["chunk"]["text"] == "营业额 100 元"
    assert payload["tool_calls"][0]["result"] == "-15"
    assert (item.answer_score, item.is_hallucination, item.judge_reason) == (1.0, False, "下降方向一致")
    assert (item.latency_sec, item.cost_rmb) == (1.2346, 0.003)


@pytest.mark.parametrize(("raw_score", "expected"), [(-1.0, 0.0), (0.24, 0.0), (0.48, 0.5), (1.2, 1.0)])
def test_judge_normalizes_numeric_scores(raw_score, expected):
    client = judge(json.dumps({"score": raw_score, "is_hallucination": False, "reason": "核对结果"}))
    item = evaluator.evaluate_single_sample(sample(category="multi_hop"), response(), client)
    assert item.answer_score == expected


@pytest.mark.parametrize("content", ["坏数据", '{"score": 1, "is_hallucination": "false", "reason": "类型错误"}', '{"score": NaN, "is_hallucination": false, "reason": "坏分数"}'])
def test_judge_invalid_results_do_not_interrupt_evaluation(content):
    item = evaluator.evaluate_single_sample(sample(), response(), judge(content))
    assert (item.answer_score, item.is_hallucination) == (0.0, False)
    assert item.judge_reason.startswith("Judge 未判定")


@pytest.mark.parametrize(("category", "keys", "expected"), [("single_hop", [], 0.0), ("numerical_calc", ["100"], 1.0)])
def test_judge_exception_preserves_deterministic_score(category, keys, expected):
    client = judge()
    client.chat.completions.create.side_effect = TimeoutError("mock timeout")
    item = evaluator.evaluate_single_sample(sample(category=category, key_numbers=keys), response(), client)
    assert (item.answer_score, item.is_hallucination) == (expected, False)
    assert item.judge_reason.startswith("Judge 未判定")
    assert "TimeoutError" in item.judge_reason
    if keys:
        assert "数值命中" in item.judge_reason


def test_numeric_match_without_configured_judge_uses_deterministic_score(monkeypatch):
    service_factory = Mock(side_effect=ValueError("no credentials"))
    monkeypatch.setattr(evaluator, "RAGService", service_factory, raising=False)
    item = evaluator.evaluate_single_sample(sample(category="numerical_calc", key_numbers=["100"]), response())
    assert (item.answer_score, item.is_hallucination) == (1.0, False)
    assert "数值命中" in item.judge_reason


def detail(qid, category, score, recall, precision, latency, cost, hallucination=False):
    return EvalItemResult(
        qid=qid, category=category, answer_score=score, recall_at_5=recall, citation_precision=precision,
        latency_sec=latency, cost_rmb=cost, is_hallucination=hallucination,
        question="营业额是多少？", pred_answer="已有回答", is_refusal=False,
    )


def test_aggregation_uses_eligible_denominators_and_interpolated_p95():
    items = [
        detail("Q1", "single_hop", 1.0, 1.0, 0.0, 1.0, 0.01),
        detail("Q2", "numerical_calc", 0.5, 0.0, 1.0, 2.0, 0.02),
        detail("Q3", "unanswerable", 0.0, None, None, 3.0, 0.03, True),
    ]
    result = evaluator.aggregate_results("demo", items)
    assert result.total_questions == 3
    assert result.recall_at_5 == result.citation_precision == result.answer_accuracy == result.numerical_accuracy == 0.5
    assert result.hallucination_rate == 1 / 3
    assert result.p95_latency_sec == pytest.approx(2.9)
    assert result.avg_cost_rmb == pytest.approx(0.02)


def test_empty_aggregation_returns_zero_metrics():
    result = evaluator.aggregate_results("empty", [])
    assert result.experiment_name == "empty"
    assert set(result.model_dump(exclude={"experiment_name"}).values()) == {0}


def test_aggregation_excludes_unjudged_items_from_hallucination_rate():
    unjudged = evaluator.evaluate_single_sample(sample(), response(), judge("坏数据"))
    hallucinated = evaluator.evaluate_single_sample(
        sample(qid="Q2"), response(), judge('{"score": 0, "is_hallucination": true, "reason": "无证据"}')
    )
    assert evaluator.aggregate_results("demo", [unjudged, hallucinated]).hallucination_rate == 1.0
    assert evaluator.aggregate_results("demo", [unjudged]).hallucination_rate == 0.0


def write_dataset(path, samples):
    path.write_text("".join(row.model_dump_json() + "\n" for row in samples), encoding="utf-8")


def test_suite_reuses_rag_and_judge_across_all_presets(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset.jsonl"
    output = tmp_path / "reports"
    write_dataset(dataset, [sample()])
    service = Mock(ask=Mock(return_value=response()))
    service.client = judge()
    factory = Mock(return_value=service)
    monkeypatch.setattr(evaluator, "RAGService", factory, raising=False)

    reports = evaluator.run_ablation_suite(dataset, output)

    assert [report.experiment_name for report in reports] == [
        "v0.1_baseline_dense", "v0.15_hybrid_no_rerank", "v0.2_hybrid_rerank", "v0.3_full_agentic_rag",
    ]
    factory.assert_called_once_with()
    overrides = [call.args[0].override for call in service.ask.call_args_list]
    assert [(o.use_hybrid, o.use_rerank, o.use_tools, o.top_k) for o in overrides] == [
        (False, False, False, 5), (True, False, False, 5), (True, True, False, 5), (True, True, True, 5),
    ]
    assert service.client.chat.completions.create.call_count == 4
    assert (output / "ablation_summary.md").is_file()


@pytest.mark.parametrize("damaged", [b'\n{"qid":"Q1","pred_answer":"\xe5', b""])
def test_resume_repairs_tail_and_exports_all_rows_in_dataset_order(tmp_path, damaged):
    preset = "v0.1_baseline_dense"
    dataset = tmp_path / "dataset.jsonl"
    write_dataset(dataset, [sample(), sample(qid="Q2", category="numerical_calc", question="第二题")])
    checkpoint = tmp_path / f"{preset}_details.jsonl"
    service = Mock(ask=Mock(return_value=response(pages=[("年报.pdf", 1), ("年报.pdf", 2)])))
    client = judge()
    evaluator.run_ablation_suite(dataset, tmp_path, [preset], service, client)
    service.ask.reset_mock()
    saved = detail("Q2", "numerical_calc", 0.5, 1.0, 0.5, 2.0, 0.007)
    checkpoint.write_bytes(saved.model_dump_json().encode("utf-8") + damaged)

    report, = evaluator.run_ablation_suite(dataset, tmp_path, [preset], service, client)

    service.ask.assert_called_once()
    assert service.ask.call_args.args[0].question == "营业额是多少？"
    assert report.total_questions == 2
    assert report.answer_accuracy == 0.75
    assert report.numerical_accuracy == 0.5
    assert report.p95_latency_sec == pytest.approx(1.96173)
    csv_path = tmp_path / f"{preset}_details.csv"
    assert csv_path.read_text(encoding="utf-8").startswith("\ufeff")
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["qid"] for row in rows] == ["Q1", "Q2"]
    assert set(rows[0]) == set(EvalItemResult.model_fields)
    assert rows[1]["pred_answer"] == "已有回答"
    assert [EvalItemResult.model_validate_json(line).qid for line in checkpoint.read_bytes().splitlines()] == ["Q2", "Q1"]
    summary = (tmp_path / "ablation_summary.md").read_text(encoding="utf-8")
    assert "Recall@5" in summary and "P95" in summary and "75.00%" in summary
    assert summary.index("single_hop") < summary.index("numerical_calc")

    assert evaluator.run_ablation_suite(dataset, tmp_path, [preset], service, client) == [report]
    service.ask.assert_called_once()


@pytest.mark.parametrize("change", ["dataset", "index", "preset", "missing-meta", "invalid-meta"])
def test_checkpoint_rejects_unverified_scores_and_no_resume_replaces_them(tmp_path, monkeypatch, change):
    preset = "v0.1_baseline_dense"
    dataset = tmp_path / "dataset.jsonl"
    output = tmp_path / "reports"
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    chunks = index_dir / "chunks.jsonl"
    chunks.write_bytes(b"old index")
    monkeypatch.setattr(evaluator, "settings", SimpleNamespace(index_dir=index_dir, deepseek_model="mock"))
    write_dataset(dataset, [sample()])
    service = Mock(ask=Mock(return_value=response()))
    client = judge()
    evaluator.run_ablation_suite(dataset, output, [preset], service, client)
    meta = output / f"{preset}_checkpoint.meta.json"
    original = json.loads(meta.read_text(encoding="utf-8"))["fingerprint"]
    assert len(original) == 64
    details = output / f"{preset}_details.jsonl"
    old_details = details.read_bytes()
    if change == "dataset":
        write_dataset(dataset, [sample(question="同编号的新题目")])
    elif change == "index":
        chunks.write_bytes(b"new index")
    elif change == "preset":
        updated = evaluator.ABLATION_PRESETS[preset].model_copy(update={"top_k": 4})
        monkeypatch.setitem(evaluator.ABLATION_PRESETS, preset, updated)
    elif change == "missing-meta":
        meta.unlink()
    else:
        meta.write_text("坏数据", encoding="utf-8")

    service.ask.reset_mock()
    service.ask.return_value = response("重新评分的回答")
    with pytest.raises(ValueError, match="--output-dir.*--no-resume"):
        evaluator.run_ablation_suite(dataset, output, [preset], service, client)
    service.ask.assert_not_called()
    assert details.read_bytes() == old_details

    evaluator.run_ablation_suite(dataset, output, [preset], service, client, resume=False)
    service.ask.assert_called_once()
    assert EvalItemResult.model_validate_json(details.read_bytes()).pred_answer == "重新评分的回答"
    current = json.loads(meta.read_text(encoding="utf-8"))["fingerprint"]
    assert (current != original) is (change in {"dataset", "index", "preset"})
    evaluator.run_ablation_suite(dataset, output, [preset], service, client)
    service.ask.assert_called_once()


def test_summary_reports_unjudged_counts(tmp_path):
    dataset = tmp_path / "dataset.jsonl"
    write_dataset(dataset, [sample(), sample(qid="Q2")])
    service = Mock(ask=Mock(return_value=response()))
    evaluator.run_ablation_suite(dataset, tmp_path, ["v0.1_baseline_dense"], service, judge("坏数据"))
    _, _, header, _, row, *_ = (tmp_path / "ablation_summary.md").read_text(encoding="utf-8").splitlines()
    columns = [cell.strip() for cell in header.split("|")]
    assert [cell.strip() for cell in row.split("|")][columns.index("Judge未判定")] == "2"


def test_cli_no_resume_disables_checkpoint_reuse(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset.jsonl"
    monkeypatch.setattr(sys, "argv", [
        "evaluator", "--dataset", str(dataset), "--output-dir", str(tmp_path), "--no-resume",
    ])
    run = Mock()
    monkeypatch.setattr(evaluator, "run_ablation_suite", run)
    evaluator.main()
    run.assert_called_once_with(dataset, tmp_path, None, resume=False)


def test_suite_flushes_completed_items_before_rag_failure(tmp_path):
    preset = "v0.1_baseline_dense"
    dataset = tmp_path / "dataset.jsonl"
    write_dataset(dataset, [sample(), sample(qid="Q2")])
    checkpoint = tmp_path / f"{preset}_details.jsonl"
    service = Mock()

    def second_question():
        assert EvalItemResult.model_validate_json(checkpoint.read_bytes()).qid == "Q1"
        raise RuntimeError("RAG interrupted")

    service.ask.side_effect = [response(), None]

    def ask(request):
        result = service.ask(request)
        return result if result is not None else second_question()

    with pytest.raises(RuntimeError, match="RAG interrupted"):
        evaluator.run_ablation_suite(dataset, tmp_path, [preset], SimpleNamespace(ask=ask), judge())


def test_suite_validates_presets_before_io(tmp_path):
    with pytest.raises(ValueError, match="unknown-preset"):
        evaluator.run_ablation_suite(tmp_path / "missing.jsonl", tmp_path / "reports", ["unknown-preset"])
    assert not (tmp_path / "reports").exists()


def test_suite_validates_each_dataset_row_before_running_rag(tmp_path):
    dataset = tmp_path / "invalid.jsonl"
    dataset.write_text(sample().model_dump_json() + '\n{"qid":"incomplete"}\n', encoding="utf-8")
    service = Mock()
    with pytest.raises(ValidationError):
        evaluator.run_ablation_suite(dataset, tmp_path / "reports", rag_service=service, judge_client=judge())
    service.ask.assert_not_called()
