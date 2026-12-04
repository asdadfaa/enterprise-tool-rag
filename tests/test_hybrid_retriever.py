import json
import pickle
import sys
from types import SimpleNamespace

import faiss
import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from src.config import settings
from src.ingestion.indexer import IndexBuilder, tokenize_zh
from src.retrieval.hybrid_retriever import HybridRetriever
from src.schemas import DocumentChunk


@pytest.fixture
def index_paths(tmp_path, monkeypatch):
    index_dir = tmp_path / "中文索引"
    model_dir = tmp_path / "中文模型"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    texts = [
        text + " common shared baseline policy handbook"
        for text in ("差旅 住宿", "ERR-4012 工单", "AUTH-105 审批", "财报 营收", "财报 研发")
    ]

    class FakeSentenceTransformer:
        def __init__(self, model_path, *, device):
            assert model_path == str(model_dir)
            assert device == "cpu"

        def encode(self, inputs, *, normalize_embeddings, show_progress_bar, batch_size=None):
            assert normalize_embeddings is True
            if batch_size is None:
                assert show_progress_bar is False
                assert inputs in [
                    [settings.bge_query_instruction + query]
                    for query in ("ERR-4012", "ERR-4012 common", "AUTH-105", "财报", "的")
                ]
                return np.array([1.0, 7.0, 0.0, 7.0])[::2]
            assert show_progress_bar is True
            assert inputs == texts
            return np.array([[1, 0], [0.8, 0.6], [0, 1], [-0.6, 0.8], [-1, 0]])

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=FakeSentenceTransformer)
    )
    chunks = [
        DocumentChunk(chunk_id=str(i), doc_name="测试制度.pdf", page_num=i + 1, text=text)
        for i, text in enumerate(texts)
    ]
    IndexBuilder(model_dir, index_dir, device="cpu").build_and_save(chunks)
    return index_dir, model_dir


@pytest.mark.parametrize("missing", ["faiss.index", "bm25.pkl", "chunks.jsonl"])
def test_missing_index_file_names_rebuild_command(index_paths, missing):
    index_dir, model_dir = index_paths
    (index_dir / "index_manifest.json").unlink(missing_ok=True)
    (index_dir / missing).unlink()

    with pytest.raises(FileNotFoundError, match=r"uv run python scripts/build_index\.py") as error:
        HybridRetriever(index_dir, model_dir, device="cpu")
    assert missing in str(error.value)


@pytest.mark.parametrize("path_type", ["missing", "empty", "file"])
def test_model_directory_must_exist_and_be_nonempty(index_paths, path_type):
    index_dir, model_dir = index_paths
    path = model_dir.parent / path_type
    if path_type == "empty":
        path.mkdir()
    elif path_type == "file":
        path.touch()

    with pytest.raises(FileNotFoundError, match=r"uv run python scripts/download_models\.py"):
        HybridRetriever(index_dir, path, device="cpu")


@pytest.mark.parametrize("mismatched_index", ["faiss.index", "bm25.pkl"])
def test_index_counts_must_match(index_paths, mismatched_index):
    index_dir, model_dir = index_paths
    (index_dir / "index_manifest.json").unlink(missing_ok=True)
    artifact = index_dir / mismatched_index
    if mismatched_index == "faiss.index":
        artifact.write_bytes(faiss.serialize_index(faiss.IndexFlatIP(2)).tobytes())
    else:
        artifact.write_bytes(pickle.dumps(BM25Okapi([["差旅", "住宿"]])))

    with pytest.raises(ValueError, match=r"条数不一致.*uv run python scripts/build_index\.py"):
        HybridRetriever(index_dir, model_dir, device="cpu")


def test_loads_legacy_index_without_manifest(index_paths):
    index_dir, model_dir = index_paths
    (index_dir / "index_manifest.json").unlink(missing_ok=True)
    retriever = HybridRetriever(index_dir, model_dir, device="cpu")
    assert len(retriever.chunks) == 5


@pytest.mark.parametrize("filename", ["faiss.index", "bm25.pkl", "chunks.jsonl"])
@pytest.mark.parametrize("change", ["same-size", "larger", "missing"])
def test_manifest_rejects_changed_or_missing_artifact(index_paths, filename, change):
    index_dir, model_dir = index_paths
    path = index_dir / filename
    if change == "missing":
        path.unlink()
    else:
        data = path.read_bytes()
        path.write_bytes(bytes([data[0] ^ 1]) + data[1:] if change == "same-size" else data + b" ")
    with pytest.raises(ValueError, match=f"索引清单.*{filename}"):
        HybridRetriever(index_dir, model_dir, device="cpu")


def test_manifest_rejects_wrong_chunk_count(index_paths):
    index_dir, model_dir = index_paths
    path = index_dir / "index_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["chunk_count"] = 4
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="索引清单.*chunk_count"):
        HybridRetriever(index_dir, model_dir, device="cpu")


@pytest.fixture
def retriever(index_paths):
    index_dir, model_dir = index_paths
    return HybridRetriever(str(index_dir), str(model_dir), device="cpu")


@pytest.mark.parametrize(("query", "top_k"), [("", 3), (" \t\n", 3), ("不应编码", 0), ("不应编码", -1)])
def test_invalid_query_or_limit_skips_encoding(retriever, query, top_k):
    assert retriever.retrieve(query, top_k=top_k) == []


def test_dense_only_search_strips_query_and_preserves_real_faiss_order(index_paths):
    index_dir, model_dir = index_paths
    (index_dir / "index_manifest.json").unlink()
    chunks_path = index_dir / "chunks.jsonl"
    with chunks_path.open("a", encoding="utf-8") as stream:
        stream.write("\n  \n")
    retriever = HybridRetriever(str(index_dir), str(model_dir), device="cpu")

    hits = retriever.retrieve("  ERR-4012 \t", top_k=2, use_hybrid=False)

    assert [hit.chunk.page_num for hit in hits] == [1, 2]
    assert [hit.dense_rank for hit in hits] == [1, 2]
    assert [hit.dense_score for hit in hits] == pytest.approx([1.0, 0.8])
    assert all(hit.bm25_rank is None and hit.rrf_score == 0.0 for hit in hits)


def test_dense_search_caps_k_and_discards_invalid_indices(retriever, monkeypatch):
    def search(vector, k):
        assert vector.shape == (1, 2)
        assert vector.dtype == np.float32
        assert vector.flags.c_contiguous
        assert k == 5
        return np.array([[1.0, 0.8, 0.5, 0.0, -1.0]]), np.array([[0, 1, 3, -1, 5]])

    monkeypatch.setattr(retriever.faiss_index, "search", search)

    hits = retriever.retrieve("ERR-4012", top_k=10, use_hybrid=False)

    assert [(hit.chunk.page_num, hit.dense_rank) for hit in hits] == [(1, 1), (2, 2), (4, 3)]


def test_rrf_promotes_dual_hit_and_ignores_nonpositive_bm25_scores(retriever, monkeypatch):
    monkeypatch.setattr(settings, "dense_top_k", 5)
    monkeypatch.setattr(settings, "bm25_top_k", 5)
    rrf_k = settings.rrf_k
    query = "ERR-4012 common"
    assert retriever.bm25.get_scores(tokenize_zh(query))[0] < 0
    assert retriever.bm25.get_scores(tokenize_zh("ERR-4012"))[0] == 0

    dense = retriever.retrieve(query, top_k=2, use_hybrid=False)
    hybrid = retriever.retrieve(query, top_k=2)
    exact_match = retriever.retrieve("ERR-4012", top_k=2)

    assert [hit.chunk.page_num for hit in dense] == [1, 2]
    for hits in (hybrid, exact_match):
        assert [hit.chunk.page_num for hit in hits] == [2, 1]
        both, dense_only = hits
        assert (both.dense_rank, both.bm25_rank) == (2, 1)
        assert both.rrf_score == 1.0 / (rrf_k + 2) + 1.0 / (rrf_k + 1)
        assert dense_only.bm25_rank is None
        assert dense_only.rrf_score == 1.0 / (rrf_k + 1)


def test_rrf_tie_prefers_dense_hit_to_bm25_only_hit(retriever, monkeypatch):
    monkeypatch.setattr(settings, "dense_top_k", 1)
    expected_score = 1.0 / (settings.rrf_k + 1)

    hits = retriever.retrieve("AUTH-105", top_k=5)

    assert [hit.chunk.page_num for hit in hits] == [1, 3]
    dense_only, sparse_only = hits
    assert dense_only.dense_score == 1.0
    assert (sparse_only.dense_rank, sparse_only.dense_score, sparse_only.bm25_rank) == (None, None, 1)
    assert dense_only.rrf_score == sparse_only.rrf_score == expected_score


def test_bm25_score_tie_uses_lower_chunk_index_before_limiting(retriever, monkeypatch):
    monkeypatch.setattr(settings, "dense_top_k", 1)
    monkeypatch.setattr(settings, "bm25_top_k", 1)

    hits = retriever.retrieve("财报", top_k=5)

    assert [(hit.chunk.page_num, hit.bm25_rank) for hit in hits] == [(1, None), (4, 1)]


def test_empty_tokens_skip_bm25_scoring(retriever, monkeypatch):
    def unexpected_scoring(_):
        pytest.fail("空词元不应调用 BM25")

    monkeypatch.setattr(retriever.bm25, "get_scores", unexpected_scoring)
    expected_score = 1.0 / (settings.rrf_k + 1)

    hits = retriever.retrieve("的", top_k=1)

    assert hits[0].bm25_rank is None
    assert hits[0].rrf_score == expected_score
