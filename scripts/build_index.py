"""离线构建知识库索引 CLI 入口脚本（串联 Step 01 -> Step 02 -> Step 03）。

用法：
    将 PDF 放入 data/raw_docs/ 后执行：
    uv run python scripts/build_index.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings
from src.ingestion.chunker import chunk_pages
from src.ingestion.indexer import IndexBuilder
from src.ingestion.pdf_parser import parse_directory


def main() -> None:
    settings.ensure_dirs()
    pdf_files = list(settings.raw_docs_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"[提示] {settings.raw_docs_dir} 下暂无 PDF 文件，请先参考 docs/corpus_guide.md 放入语料！")
        return

    t0 = time.perf_counter()
    print(f"[1/3] 正在解析 {len(pdf_files)} 份 PDF 文档（保表 Markdown + 页眉页脚清洗）...")
    pages = parse_directory(settings.raw_docs_dir)
    print(f"      共提取有效页面：{len(pages)} 页")

    print("[2/3] 正在执行保表与章节感知切块...")
    chunks = chunk_pages(pages)
    table_chunks = sum(1 for c in chunks if c.has_table)
    print(f"      共生成知识切片：{len(chunks)} 块（其中含表格切片：{table_chunks} 块）")

    print(f"[3/3] 正在构建 FAISS + BM25 索引（设备：{settings.resolve_device()}）...")
    builder = IndexBuilder()
    builder.build_and_save(chunks)
    elapsed = time.perf_counter() - t0
    print(f"[完成] 索引已保存至 {settings.index_dir}，总耗时 {elapsed:.2f}s")


if __name__ == "__main__":
    main()
