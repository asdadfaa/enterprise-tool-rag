"""Step 04：FAISS 稠密检索 + BM25 稀疏检索 + RRF 倒数秩融合召回器。

对应编码任务卡：docs/deepseek_prompts/step_04_hybrid_retriever.md
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import faiss
import numpy as np

from src.config import settings
from src.ingestion.indexer import index_file_metadata, tokenize_zh
from src.schemas import DocumentChunk, RetrievedChunk


def _load_index_manifest(path: Path) -> dict | None:
    try:
        manifest = json.loads(path.read_bytes())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise ValueError("索引清单无法读取，请重新构建索引。") from exc
    if (
        not isinstance(manifest, dict)
        or type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != 1
        or not isinstance(manifest.get("files"), dict)
    ):
        raise ValueError("索引清单格式或版本不正确，请重新构建索引。")
    if type(manifest.get("chunk_count")) is not int or manifest["chunk_count"] < 0:
        raise ValueError("索引清单缺少有效的 chunk_count，请重新构建索引。")
    return manifest


class HybridRetriever:
    """加载本地持久化的 FAISS、BM25 与 chunks.jsonl，支持单路稠密或双路 RRF 混合召回。"""

    def __init__(
        self,
        index_dir: Path = settings.index_dir,
        embedding_model_dir: Path = settings.embedding_model_dir,
        device: str | None = None,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.embedding_model_dir = Path(embedding_model_dir)
        self.device = device or settings.resolve_device()

        chunks_path = self.index_dir / "chunks.jsonl"
        faiss_path = self.index_dir / "faiss.index"
        bm25_path = self.index_dir / "bm25.pkl"
        paths = (chunks_path, faiss_path, bm25_path)
        manifest = _load_index_manifest(self.index_dir / "index_manifest.json")
        missing = [path.name for path in paths if not path.is_file()]
        if missing:
            if manifest is not None:
                raise ValueError(f"索引清单所列文件缺失：{', '.join(missing)}。请重新构建索引。")
            raise FileNotFoundError(
                f"索引目录 {self.index_dir} 缺少 {', '.join(missing)}。"
                "请先运行 uv run python scripts/build_index.py"
            )
        if manifest is not None:
            artifacts = {}
            for path in paths:
                try:
                    data = path.read_bytes()
                except OSError as exc:
                    raise ValueError(f"索引清单所列文件 {path.name} 无法读取，请重新构建索引。") from exc
                if manifest["files"].get(path.name) != index_file_metadata(data):
                    raise ValueError(f"索引清单校验失败，{path.name} 的大小或 SHA-256 不匹配，请重新构建索引。")
                artifacts[path.name] = data
            chunk_lines = [line for line in artifacts[chunks_path.name].splitlines() if line.strip()]
            if manifest["chunk_count"] != len(chunk_lines):
                raise ValueError("索引清单中的 chunk_count 与切片条数不一致，请重新构建索引。")

        if not self.embedding_model_dir.is_dir() or not any(self.embedding_model_dir.iterdir()):
            raise FileNotFoundError(
                f"模型目录不存在、不是目录或为空：{self.embedding_model_dir}。"
                "请先运行 uv run python scripts/download_models.py"
            )

        if manifest is None:
            with chunks_path.open(encoding="utf-8") as stream:
                self.chunks = [DocumentChunk.model_validate_json(line) for line in stream if line.strip()]
            self.bm25 = pickle.loads(bm25_path.read_bytes())
            try:
                index_bytes = np.frombuffer(faiss_path.read_bytes(), dtype=np.uint8)
                self.faiss_index = faiss.deserialize_index(index_bytes)
            except Exception:
                self.faiss_index = faiss.read_index(str(faiss_path))
        else:
            self.chunks = [DocumentChunk.model_validate_json(line) for line in chunk_lines]
            self.bm25 = pickle.loads(artifacts[bm25_path.name])
            self.faiss_index = faiss.deserialize_index(np.frombuffer(artifacts[faiss_path.name], dtype=np.uint8))

        if len(self.chunks) != self.faiss_index.ntotal or len(self.chunks) != self.bm25.corpus_size:
            raise ValueError("索引条数不一致。请重新运行 uv run python scripts/build_index.py")

        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(str(self.embedding_model_dir), device=self.device)

    def retrieve(
        self,
        query: str,
        top_k: int = settings.rerank_candidates,
        use_hybrid: bool = True,
    ) -> list[RetrievedChunk]:
        """执行向量单路或双路召回，返回最多 top_k 个候选切片。"""
        stripped_query = query.strip()
        if not stripped_query or top_k <= 0 or not self.chunks:
            return []

        embedding = self.model.encode(
            [settings.bge_query_instruction + stripped_query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        query_vec = np.ascontiguousarray(embedding, dtype=np.float32)
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)

        dense_limit = settings.dense_top_k if use_hybrid else top_k
        dense_k = min(dense_limit, len(self.chunks))
        scores, indices = self.faiss_index.search(query_vec, dense_k)
        dense_hits = {
            int(idx): (rank, float(score))
            for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1)
            if 0 <= idx < len(self.chunks)
        }
        if not use_hybrid:
            return [
                RetrievedChunk(chunk=self.chunks[idx], dense_rank=rank, dense_score=score)
                for idx, (rank, score) in dense_hits.items()
            ]

        tokens = tokenize_zh(query)
        bm25_hits: dict[int, int] = {}
        if tokens:
            positive_scores = [
                (idx, float(score))
                for idx, score in enumerate(self.bm25.get_scores(tokens))
                if float(score) > 0.0
            ]
            positive_scores.sort(key=lambda hit: (-hit[1], hit[0]))
            bm25_hits = {
                idx: rank
                for rank, (idx, _) in enumerate(positive_scores[:settings.bm25_top_k], start=1)
            }

        rrf_k = settings.rrf_k
        rrf_scores = {idx: 1.0 / (rrf_k + rank) for idx, (rank, _) in dense_hits.items()}
        for idx, rank in bm25_hits.items():
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        ranked_indices = sorted(
            rrf_scores,
            key=lambda idx: (-rrf_scores[idx], -dense_hits.get(idx, (None, float("-inf")))[1], idx),
        )
        results = []
        for idx in ranked_indices[:top_k]:
            dense_rank, dense_score = dense_hits.get(idx, (None, None))
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    dense_rank=dense_rank,
                    dense_score=dense_score,
                    bm25_rank=bm25_hits.get(idx),
                    rrf_score=rrf_scores[idx],
                )
            )
        return results


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "差旅住宿报销标准"
    retriever = HybridRetriever()
    for use_hybrid in (False, True):
        mode = "双路 RRF" if use_hybrid else "FAISS 单路"
        print(f"\n{mode}（use_hybrid={use_hybrid}）")
        for hit in retriever.retrieve(query, top_k=3, use_hybrid=use_hybrid):
            print(
                f"{hit.chunk.doc_name} 第 {hit.chunk.page_num} 页 | "
                f"dense_rank={hit.dense_rank} bm25_rank={hit.bm25_rank} "
                f"dense_score={hit.dense_score} rrf_score={hit.rrf_score:.6f}"
            )
