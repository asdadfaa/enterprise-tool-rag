import hashlib
import json
import pickle
import sys
from types import SimpleNamespace

import faiss
import numpy as np
import pytest

from src.ingestion.indexer import IndexBuilder, tokenize_zh
from src.schemas import DocumentChunk


def test_tokenize_zh_preserves_exact_terms_and_filters_noise():
    tokens = tokenize_zh(
        "文档，章节：正文！是 在 的 和\t报销 流程 (2023/2024)；"
        "10.5% 和 9.66%，20.25 + %；ERR-4012、AUTH-105、APPROVE-501、FIN-208、INV-309。"
    )

    assert tokens == [
        "报销", "流程", "2023", "2024", "10.5%", "9.66%", "20.25", "%",
        "err-4012", "auth-105", "approve-501", "fin-208", "inv-309",
    ]


def test_build_rejects_empty_chunks_before_checking_model(tmp_path):
    builder = IndexBuilder(tmp_path / "missing", tmp_path / "index", device="cpu")

    with pytest.raises(ValueError, match="^chunks 列表不能为空$"):
        builder.build_and_save([])


@pytest.mark.parametrize("model_path_type", ["missing", "empty", "file"])
def test_build_requires_nonempty_model_directory(tmp_path, model_path_type):
    model_path = tmp_path / "model"
    if model_path_type == "empty":
        model_path.mkdir()
    elif model_path_type == "file":
        model_path.touch()
    builder = IndexBuilder(model_path, tmp_path / "index", device="cpu")
    chunk = DocumentChunk(chunk_id="a", doc_name="制度.pdf", page_num=1, text="差旅报销")

    with pytest.raises(FileNotFoundError, match=r"uv run python scripts/download_models\.py"):
        builder.build_and_save([chunk])


def test_build_round_trips_aligned_indexes_in_chinese_path(tmp_path, monkeypatch):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    index_dir = tmp_path / "中文索引目录"
    chunks = [
        DocumentChunk(chunk_id="annual", doc_name="财报.pdf", page_num=3, text="2024 年营业收入"),
        DocumentChunk(
            chunk_id="error", doc_name="制度.pdf", page_num=2,
            section_path="报销 > 异常", text="ERR-4012 提交工单\n附上截图。",
        ),
        DocumentChunk(
            chunk_id="travel", doc_name="制度.pdf", page_num=5,
            text="| 城市 | 住宿标准 |", has_table=True,
        ),
    ]

    class FakeSentenceTransformer:
        def __init__(self, model_path, *, device):
            assert model_path == str(model_dir)
            assert device == "cpu"

        def encode(self, texts, *, normalize_embeddings, show_progress_bar, batch_size):
            assert texts == ["2024 年营业收入", "ERR-4012 提交工单\n附上截图。", "| 城市 | 住宿标准 |"]
            assert normalize_embeddings is True
            assert show_progress_bar is True
            assert batch_size == 2
            return np.eye(3, dtype=np.float64).T

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=FakeSentenceTransformer)
    )
    builder = IndexBuilder(str(model_dir), str(index_dir), device="cpu")
    builder.build_and_save(chunks, batch_size=2)

    faiss_path = index_dir / "faiss.index"
    bm25_path = index_dir / "bm25.pkl"
    chunks_path = index_dir / "chunks.jsonl"
    for path in (faiss_path, bm25_path, chunks_path):
        assert path.is_file() and path.stat().st_size > 0
    manifest_path = index_dir / "index_manifest.json"
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == {
        "schema_version": 1,
        "chunk_count": 3,
        "files": {
            path.name: {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for path in (faiss_path, bm25_path, chunks_path)
            for data in [path.read_bytes()]
        },
    }
    assert {path.name for path in index_dir.iterdir()} == {
        "faiss.index", "bm25.pkl", "chunks.jsonl", "index_manifest.json",
    }

    index = faiss.deserialize_index(np.frombuffer(faiss_path.read_bytes(), dtype=np.uint8))
    assert index.ntotal == len(chunks)
    assert index.d == 3
    assert index.metric_type == faiss.METRIC_INNER_PRODUCT
    scores, ids = index.search(np.eye(3, dtype=np.float32), 1)
    assert scores.ravel().tolist() == [1.0, 1.0, 1.0]
    assert ids.ravel().tolist() == [0, 1, 2]

    bm25 = pickle.loads(bm25_path.read_bytes())
    scores = bm25.get_scores(tokenize_zh("ERR-4012 怎么处理"))
    assert scores[1] > max(scores[0], scores[2])

    restored_chunks = [
        DocumentChunk.model_validate_json(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
    ]
    assert restored_chunks == chunks
