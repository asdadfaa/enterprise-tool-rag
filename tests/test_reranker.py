import sys
from types import SimpleNamespace

import pytest

from src.config import settings
from src.retrieval.reranker import LocalReranker
from src.schemas import DocumentChunk, RetrievedChunk


@pytest.mark.parametrize("path_type", ["missing", "empty", "file"])
def test_invalid_model_directory_fails_before_import(tmp_path, monkeypatch, path_type):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    path = tmp_path / path_type
    if path_type == "empty":
        path.mkdir()
    elif path_type == "file":
        path.touch()

    with pytest.raises(FileNotFoundError, match=r"uv run python scripts/download_models\.py"):
        LocalReranker(path, device="cpu")


@pytest.fixture
def fake_encoder(tmp_path, monkeypatch):
    model_dir = tmp_path / "重排模型"
    model_dir.mkdir()
    (model_dir / "config.json").touch()

    class FakeCrossEncoder:
        constructor_calls = []
        predict_calls = []
        logits = None

        def __init__(self, model_path, *, max_length, device):
            self.constructor_calls.append((model_path, max_length, device))

        def predict(self, pairs, *, activation_fn, batch_size, show_progress_bar):
            self.predict_calls.append(pairs)
            assert batch_size == 16
            assert show_progress_bar is False
            assert activation_fn(self.logits) is self.logits
            return self.logits

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=FakeCrossEncoder)
    )
    return model_dir, FakeCrossEncoder


@pytest.mark.parametrize(("device", "expected_device"), [("cpu", "cpu"), (None, "cuda")])
def test_loads_encoder_with_model_path_and_device(fake_encoder, monkeypatch, device, expected_device):
    model_dir, encoder = fake_encoder
    monkeypatch.setattr(settings, "device", "cuda")
    reranker = LocalReranker(str(model_dir), device=device)

    assert reranker.reranker_model_dir == model_dir
    assert encoder.constructor_calls == [(str(model_dir), 512, expected_device)]


@pytest.fixture
def candidates():
    return [
        RetrievedChunk(
            chunk=DocumentChunk(chunk_id=str(page), doc_name="测试制度.pdf", page_num=page, text=text),
            rrf_score=0.01 * page,
        )
        for page, text in enumerate(("表格", "ERR-4012 工单", "住宿限额", "酒店凭证"), start=1)
    ]


@pytest.mark.parametrize(
    ("query", "candidate_count", "top_k"),
    [("差旅", 0, 3), ("", 1, 3), (" \t\n", 1, 3), ("差旅", 1, 0), ("差旅", 1, -1)],
)
def test_invalid_input_skips_prediction(fake_encoder, candidates, query, candidate_count, top_k):
    model_dir, encoder = fake_encoder
    reranker = LocalReranker(model_dir, device="cpu")

    assert reranker.rerank(query, candidates[:candidate_count], top_k) == ([], True)
    assert encoder.predict_calls == []


def test_raw_logits_receive_one_sigmoid(fake_encoder, candidates):
    model_dir, encoder = fake_encoder
    encoder.logits = [-8.0, 0.0, 6.0]
    reranker = LocalReranker(model_dir, device="cpu")
    candidates = candidates[:3]

    hits, _ = reranker.rerank("  差旅 \t", candidates, top_k=3)

    assert encoder.predict_calls == [[("差旅", item.chunk.text) for item in candidates]]
    assert [hit.chunk.page_num for hit in hits] == [3, 2, 1]
    assert [hit.rerank_score for hit in hits] == pytest.approx(
        [0.99752738, 0.5, 0.00033535], abs=1e-8
    )


@pytest.mark.filterwarnings("error:overflow encountered")
def test_extreme_logits_stay_bounded_without_overflow(fake_encoder, candidates):
    model_dir, encoder = fake_encoder
    encoder.logits = [-1000.0, 1000.0]
    reranker = LocalReranker(model_dir, device="cpu")

    hits, _ = reranker.rerank("差旅", candidates[:2])

    high, low = (hit.rerank_score for hit in hits)
    assert 0.0 <= low < 1e-12
    assert 1.0 - 1e-12 < high <= 1.0


def test_top_k_preserves_ties_and_leaves_inputs_intact(fake_encoder, candidates):
    model_dir, encoder = fake_encoder
    encoder.logits = [0.0, 6.0, 6.0, 6.0]
    reranker = LocalReranker(model_dir, device="cpu")
    originals = tuple(candidates)

    hits, _ = reranker.rerank("差旅", candidates, top_k=2)

    assert [hit.chunk.page_num for hit in hits] == [2, 3]
    assert len(candidates) == len(originals)
    assert all(item is original for item, original in zip(candidates, originals))
    assert all(item.rerank_score == 0.0 for item in candidates)
    for hit, original in zip(hits, originals[1:3]):
        assert hit is not original
        assert hit.rrf_score == original.rrf_score


@pytest.mark.parametrize("logits", [0.0, [[0.0]]], ids=["scalar", "column"])
def test_single_candidate_and_dynamic_threshold(fake_encoder, candidates, monkeypatch, logits):
    model_dir, encoder = fake_encoder
    encoder.logits = logits
    reranker = LocalReranker(model_dir, device="cpu")

    monkeypatch.setattr(settings, "rerank_score_threshold", 0.5)
    hits, is_low_confidence = reranker.rerank("差旅", candidates[:1])
    assert len(hits) == 1
    assert hits[0].rerank_score == 0.5
    assert is_low_confidence is False

    monkeypatch.setattr(settings, "rerank_score_threshold", 0.51)
    _, is_low_confidence = reranker.rerank("差旅", candidates[:1])
    assert is_low_confidence is True


@pytest.mark.parametrize("logits", [[], [0.0, 1.0, 2.0]])
def test_prediction_count_must_match_candidates(fake_encoder, candidates, logits):
    model_dir, encoder = fake_encoder
    encoder.logits = logits
    reranker = LocalReranker(model_dir, device="cpu")

    with pytest.raises(ValueError, match="分数数量"):
        reranker.rerank("差旅", candidates[:2])
