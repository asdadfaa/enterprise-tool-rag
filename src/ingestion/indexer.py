"""Step 03：BGE 稠密向量索引（FAISS）与稀疏关键词索引（BM25）构建与持久化。

对应编码任务卡：docs/deepseek_prompts/step_03_indexer.md
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
from contextlib import ExitStack
from pathlib import Path
from string import punctuation
from tempfile import NamedTemporaryFile

import faiss
import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from src.config import settings
from src.schemas import DocumentChunk


_IDENTIFIER = re.compile(r"(?<![a-z0-9])([a-z0-9]+(?:-[a-z0-9]+)+)(?![a-z0-9])")
_PUNCTUATION = set(punctuation + "，。！？；：、（）【】《》〈〉「」『』“”‘’〔〕［］｛｝…—·～") - {"%"}
_STOP_WORDS = set(
    "的 了 在 是 和 与 或 及 文档 章节 正文 吗 呢 啊 吧 就 都 而 对 为 "
    "等 中 上 下 于 将 可 以 被 把 这 那".split()
)


def index_file_metadata(data: bytes) -> dict[str, int | str]:
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _stage_file(target: Path, data: bytes, cleanup: ExitStack) -> Path:
    with NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        cleanup.callback(temporary.unlink, missing_ok=True)
        stream.write(data)
    return temporary


def tokenize_zh(text: str) -> list[str]:
    """为建库和检索提供一致的 BM25 分词，保留带连字符的完整编号。"""
    tokens = []
    # 捕获组让 split 交替返回普通文本和完整编号。
    for position, part in enumerate(_IDENTIFIER.split(text.lower())):
        if position % 2:
            tokens.append(part)
        else:
            tokens.extend(
                token for token in jieba.lcut(part)
                if token.strip() and token not in _PUNCTUATION and token not in _STOP_WORDS
            )
    return tokens


class IndexBuilder:
    """负责将 DocumentChunk 列表编码并持久化为本地 FAISS + BM25 + JSONL 元数据索引。"""

    def __init__(
        self,
        embedding_model_dir: Path = settings.embedding_model_dir,
        index_dir: Path = settings.index_dir,
        device: str | None = None,
    ) -> None:
        self.embedding_model_dir = Path(embedding_model_dir)
        self.index_dir = Path(index_dir)
        self.device = device or settings.resolve_device()

    def build_and_save(self, chunks: list[DocumentChunk], batch_size: int = 32) -> None:
        """构建双路索引并落盘到 `index_dir`。

        落盘产物（文件名固定，供 HybridRetriever 读取）：
        1. `index_dir / "chunks.jsonl"`：按 0..N-1 顺序每行写入 `chunk.model_dump_json()`（UTF-8）。
        2. `index_dir / "faiss.index"`：使用 `SentenceTransformer` 编码 `chunk.text`（注意：文档入库
           **不加** 查询前缀，但**必须开启 `normalize_embeddings=True`**），存入 `faiss.IndexFlatIP(dim)`。
        3. `index_dir / "bm25.pkl"`：对每个 `chunk.text` 调用 `tokenize_zh` 后构建 `BM25Okapi` 并序列化。
        """
        if not chunks:
            raise ValueError("chunks 列表不能为空")
        if not self.embedding_model_dir.is_dir() or not any(self.embedding_model_dir.iterdir()):
            raise FileNotFoundError(
                f"模型目录不存在、不是目录或为空：{self.embedding_model_dir}。"
                "请先运行 uv run python scripts/download_models.py"
            )

        from sentence_transformers import SentenceTransformer

        texts = [chunk.text for chunk in chunks]
        model = SentenceTransformer(str(self.embedding_model_dir), device=self.device)
        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True,
            batch_size=batch_size,
        )
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)

        tokenized_corpus = [tokenize_zh(text) for text in texts]
        bm25 = BM25Okapi(tokenized_corpus)
        artifacts = {
            "faiss.index": faiss.serialize_index(index).tobytes(),
            "bm25.pkl": pickle.dumps(bm25),
            "chunks.jsonl": "".join(chunk.model_dump_json() + "\n" for chunk in chunks).encode("utf-8"),
        }

        self.index_dir.mkdir(parents=True, exist_ok=True)
        with ExitStack() as cleanup:
            staged = {
                self.index_dir / name: _stage_file(self.index_dir / name, data, cleanup)
                for name, data in artifacts.items()
            }
            for target, temporary in staged.items():
                os.replace(temporary, target)

            files = {}
            for target in staged:
                with target.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    metadata = {"size": stream.tell(), "sha256": digest}
                if metadata != index_file_metadata(artifacts[target.name]):
                    raise ValueError(f"发布索引时 {target.name} 已被替换，请重新构建索引。")
                files[target.name] = metadata
            manifest = {"schema_version": 1, "chunk_count": len(chunks), "files": files}
            manifest_path = self.index_dir / "index_manifest.json"
            temporary = _stage_file(manifest_path, json.dumps(manifest).encode("utf-8"), cleanup)
            os.replace(temporary, manifest_path)
