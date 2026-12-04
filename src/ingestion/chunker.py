"""Step 02：保表与章节面包屑感知的结构化切块模块。

对应编码任务卡：docs/deepseek_prompts/step_02_chunker.md
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from collections.abc import Iterator
from itertools import groupby

from src.config import settings
from src.schemas import DocumentChunk, ParsedPage


_HEADING = re.compile(r"^(#{1,4})\s+(.+)$")
_TEXT_SEPARATORS = ("\n\n", "\n", "。", "；", "！", "？", "，", " ")


def _sections(
    markdown: str, headings: list[tuple[int, str]]
) -> Iterator[tuple[str, list[str]]]:
    lines: list[str] = []
    for line in markdown.splitlines():
        match = _HEADING.fullmatch(line)
        if match is None:
            lines.append(line)
            continue

        level = len(match[1])
        title = " ".join(re.sub(r"[*#]", "", match[2]).split())
        title = re.sub(r"(?<=[（(]) +| +(?=[）)])", "", title)
        if not title:
            continue
        if lines:
            yield " > ".join(title for _, title in headings), lines
            lines = []
        while headings and headings[-1][0] >= level:
            headings.pop()
        headings.append((level, title))

    if lines:
        yield " > ".join(title for _, title in headings), lines


def _split_table(rows: list[str], limit: int) -> Iterator[str]:
    table = "\n".join(rows)
    if len(table) <= limit or len(rows) <= 2:
        yield table
        return

    header = "\n".join(rows[:2])
    batch = [header]
    length = len(header)
    for row in rows[2:]:
        row_length = len(row) + 1
        if len(batch) > 1 and length + row_length > limit:
            yield "\n".join(batch)
            batch = [header]
            length = len(header)
        batch.append(row)
        length += row_length
    yield "\n".join(batch)


def _text_end(text: str, start: int, limit: int, separator_index: int = 0) -> int:
    if separator_index == len(_TEXT_SEPARATORS):
        return limit
    separator = _TEXT_SEPARATORS[separator_index]
    position = text.rfind(separator, start, limit)
    if position >= start:
        return position + len(separator.rstrip())
    return _text_end(text, start, limit, separator_index + 1)


def _split_text(text: str, size: int, overlap: int) -> Iterator[str]:
    start = fresh_start = 0
    while fresh_start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # 重叠部分和块首空白不能再次充当切分边界。
            search_start = end - len(text[fresh_start:end].lstrip())
            end = _text_end(text, search_start, end)
        body = text[start:end].strip()
        effective_length = sum(
            not char.isspace() and not unicodedata.category(char).startswith("P") for char in body
        )
        if effective_length >= 10 or any(char.isdigit() for char in body):
            yield body
        fresh_start = end
        start = max(0, end - overlap)


def _blocks(
    lines: list[str], chunk_size: int, chunk_overlap: int
) -> Iterator[tuple[bool, str]]:
    table_limit = int(chunk_size * 1.8)
    for has_table, group in groupby(lines, lambda line: line.startswith("|")):
        if has_table:
            for body in _split_table(list(group), table_limit):
                yield True, body
        else:
            for body in _split_text("\n".join(group).strip(), chunk_size, chunk_overlap):
                yield False, body


def chunk_pages(
    pages: list[ParsedPage],
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> list[DocumentChunk]:
    """按输入顺序切块，在同一文档内跨页继承章节路径。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    chunk_overlap = max(0, min(chunk_overlap, chunk_size - 1))
    chunks: list[DocumentChunk] = []
    headings: list[tuple[int, str]] = []
    page_counts: Counter[tuple[str, int]] = Counter()
    current_doc: str | None = None
    for page in pages:
        if page.doc_name != current_doc:
            headings.clear()
            current_doc = page.doc_name
            doc_hash = hashlib.md5(current_doc.encode("utf-8")).hexdigest()[:8]

        page_key = (page.doc_name, page.page_num)
        for section_path, lines in _sections(page.markdown_text, headings):
            prefix = f"[文档: {page.doc_name} | 章节: {section_path or '正文'}]\n"
            for has_table, body in _blocks(lines, chunk_size, chunk_overlap):
                page_counts[page_key] += 1
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc_hash}_p{page.page_num:03d}_c{page_counts[page_key]:02d}",
                        doc_name=page.doc_name,
                        page_num=page.page_num,
                        section_path=section_path,
                        text=prefix + body.strip(),
                        has_table=has_table,
                    )
                )
    return chunks


if __name__ == "__main__":
    doc_name = "示例财报.pdf"
    section = "近三年主要财务指标"
    header = "|财务指标|2024 年|2023 年|2022 年|\n|---|---|---|---|"
    rows = [
        f"|第{index}项{'经营活动现金流与主营业务收入' * 3}|92,495,525,118.30|89,339,957,907.66|83,166,386,550.79|"
        for index in range(1, 16)
    ]
    paragraph = "报告期内，公司持续完善经营管理并按年度披露主要财务指标。" * 25
    page = ParsedPage(
        doc_name=doc_name,
        page_num=1,
        markdown_text="\n".join([f"# {section}", paragraph, "", header, *rows]),
    )
    chunks = chunk_pages([page])
    prefix = f"[文档: {doc_name} | 章节: {section}]\n"
    tables = [chunk for chunk in chunks if chunk.has_table]
    assert len(tables) > 1 and all(chunk.text.startswith(prefix + header + "\n") for chunk in tables)
    assert [
        row for chunk in tables for row in chunk.text.removeprefix(prefix + header + "\n").splitlines()
    ] == rows
    print(f"共 {len(chunks)} 块，正文 {len(chunks) - len(tables)} 块，表格 {len(tables)} 块。")
    for chunk in tables:
        body = chunk.text.removeprefix(prefix)
        print(f"\n{chunk.chunk_id}，表格正文 {len(body)} 字，数据 {len(body.splitlines()) - 2} 行")
        print("\n".join(chunk.text.splitlines()[:3]))
