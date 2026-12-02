"""Step 03：BGE 稠密向量索引（FAISS）与稀疏关键词索引（BM25）构建与持久化。

对应编码任务卡：docs/deepseek_prompts/step_03_indexer.md
"""

from __future__ import annotations

from pathlib import Path
from src.config import settings
from src.schemas import DocumentChunk


def tokenize_zh(text: str) -> list[str]:
    """中文 BM25 分词函数（供建库与检索两端共用，确保分词口径 100% 一致）。

    设计约束：
    1. 使用 `jieba.lcut` 分词，统一转小写，剔除空白符与长度为 1 的常见标点符号。
    2. 保留数字、年份（如 '2024'）、百分比与英文编号，保障精确词项匹配能力。
    """
    raise NotImplementedError("请使用 docs/deepseek_prompts/step_03_indexer.md 指导 DeepSeek 实现")


class IndexBuilder:
    """负责将 DocumentChunk 列表编码并持久化为本地 FAISS + BM25 + JSONL 元数据索引。"""

    def __init__(
        self,
        embedding_model_dir: Path = settings.embedding_model_dir,
        index_dir: Path = settings.index_dir,
        device: str | None = None,
    ) -> None:
        self.embedding_model_dir = embedding_model_dir
        self.index_dir = index_dir
        self.device = device or settings.resolve_device()

    def build_and_save(self, chunks: list[DocumentChunk], batch_size: int = 32) -> None:
        """构建双路索引并落盘到 `index_dir`。

        落盘产物（文件名固定，供 HybridRetriever 读取）：
        1. `index_dir / "chunks.jsonl"`：按 0..N-1 顺序每行写入 `chunk.model_dump_json()`（UTF-8）。
        2. `index_dir / "faiss.index"`：使用 `SentenceTransformer` 编码 `chunk.text`（注意：文档入库
           **不加** 查询前缀，但**必须开启 `normalize_embeddings=True`**），存入 `faiss.IndexFlatIP(dim)`。
        3. `index_dir / "bm25.pkl"`：对每个 `chunk.text` 调用 `tokenize_zh` 后构建 `BM25Okapi` 并序列化。
        """
        raise NotImplementedError("请使用 docs/deepseek_prompts/step_03_indexer.md 指导 DeepSeek 实现")
