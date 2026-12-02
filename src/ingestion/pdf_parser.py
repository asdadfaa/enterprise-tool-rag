"""Step 01：PDF 结构化保表解析与页眉页脚清洗模块。

对应编码任务卡：docs/deepseek_prompts/step_01_pdf_parser.md
"""

from __future__ import annotations

import logging
import re
from collections import Counter, deque
from pathlib import Path

import pymupdf4llm

from src.schemas import ParsedPage


logger = logging.getLogger(__name__)

_PAGE_NUMBER = re.compile(
    r"\d+|[-–—]\s*\d+\s*[-–—]|第\s*\d+\s*页|Page\s+\d+|\d+\s*/\s*\d+",
    re.IGNORECASE,
)
_TABLE_BREAK = re.compile(r"[ \t]*(?:<br[ \t]*/?>[ \t]*)+", re.IGNORECASE)


def _strip_edge_page_numbers(lines: deque[str]) -> None:
    while lines and (not lines[0].strip() or _PAGE_NUMBER.fullmatch(lines[0].strip())):
        lines.popleft()
    while lines and (not lines[-1].strip() or _PAGE_NUMBER.fullmatch(lines[-1].strip())):
        lines.pop()


def _normalize_edge(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip())


def _join_table_break(match: re.Match[str]) -> str:
    """仅在换行两侧都是英文字母时补一个空格。"""
    left = match.string[match.start() - 1 : match.start()]
    right = match.string[match.end() : match.end() + 1]
    return " " if (left + right).isascii() and left.isalpha() and right.isalpha() else ""


def strip_repeated_headers_footers(
    raw_pages: list[tuple[int, str]],
    freq_ratio: float = 0.4,
) -> list[tuple[int, str]]:
    """清除页面边缘的独立页码，并清理长文档的重复页眉页脚。"""
    pages = [(page_num, deque(markdown.splitlines())) for page_num, markdown in raw_pages]
    for _, lines in pages:
        _strip_edge_page_numbers(lines)

    if len(pages) >= 4:
        headers = Counter(_normalize_edge(lines[0]) for _, lines in pages if lines)
        footers = Counter(_normalize_edge(lines[-1]) for _, lines in pages if lines)
        for _, lines in pages:
            if not lines:
                continue
            first, last = lines[0], lines[-1]
            if (
                not first.lstrip().startswith("|")
                and headers[_normalize_edge(first)] / len(pages) >= freq_ratio
            ):
                lines.popleft()
            if (
                lines
                and not last.lstrip().startswith("|")
                and footers[_normalize_edge(last)] / len(pages) >= freq_ratio
            ):
                lines.pop()
            _strip_edge_page_numbers(lines)

    return [(page_num, "\n".join(lines)) for page_num, lines in pages]


def parse_pdf_to_pages(pdf_path: Path) -> list[ParsedPage]:
    """将 PDF 按页转换为保留表格和标题的 Markdown。"""
    chunks = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)
    raw_pages = []
    for chunk in chunks:
        metadata = chunk.get("metadata") or {}
        page_num = metadata.get("page_number")
        if page_num is None:
            page_num = metadata.get("page")
        raw_pages.append((page_num, chunk["text"]))

    offset = 1 if raw_pages and raw_pages[0][0] == 0 else 0
    numbered_pages = [
        (index if page_num is None else page_num + offset, markdown)
        for index, (page_num, markdown) in enumerate(raw_pages, start=1)
    ]

    pages = []
    for page_num, markdown in strip_repeated_headers_footers(numbered_pages):
        lines = [
            _TABLE_BREAK.sub(_join_table_break, line) if line.lstrip().startswith("|") else line
            for line in markdown.splitlines()
        ]
        markdown = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
        if markdown:
            pages.append(ParsedPage(doc_name=pdf_path.name, page_num=page_num, markdown_text=markdown))
    return pages


def parse_directory(raw_docs_dir: Path) -> list[ParsedPage]:
    """遍历目录下全部 .pdf 文件（按文件名排序）并汇总返回所有 ParsedPage。"""
    pages = []
    for pdf_path in sorted(raw_docs_dir.glob("*.pdf"), key=lambda path: path.name):
        try:
            pages.extend(parse_pdf_to_pages(pdf_path))
        except Exception as exc:
            logger.warning("跳过解析失败的 PDF %s：%s", pdf_path.name, exc)
    return pages


if __name__ == "__main__":
    from src.config import settings

    pdf_path = min(settings.raw_docs_dir.glob("*.pdf"), key=lambda path: path.name, default=None)
    if pdf_path is None:
        print(f"目录中没有 PDF：{settings.raw_docs_dir}")
    else:
        pages = parse_pdf_to_pages(pdf_path)
        print(f"{pdf_path.name}，共 {len(pages)} 页")
        for page in pages[:2]:
            print(f"\n第 {page.page_num} 页\n{page.markdown_text[:300]}")
