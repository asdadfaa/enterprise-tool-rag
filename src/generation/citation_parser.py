"""Step 07：编号锚定（[[id]]）解析、越界拦截与确定性页码回填模块。

对应编码任务卡：docs/deepseek_prompts/step_07_citation_parser.md
"""

from __future__ import annotations

import re

from src.schemas import Citation, RetrievedChunk


_FENCED_CODE = re.compile(
    r"^ {0,3}(?P<fence>(?P<marker>[\x60~])(?P=marker){2,})(?!(?P=marker))[^\r\n]*"
    r"(?:\r?\n.*?(?:^ {0,3}(?P=fence)(?P=marker)*[ \t]*(?=\r?$)|\Z)|\Z)",
    re.MULTILINE | re.DOTALL,
)
_TEXT_TOKEN = re.compile(
    r"""
    (?P<inline_code>(?<!\x60)(?P<ticks>\x60+)(?!\x60).*?(?<!\x60)(?P=ticks)(?!\x60))
    | (?<!\[)\[\[
        (?P<group>
            [ \t]* [0-9]+
            (?:(?:[ \t]*(?:[,，、;；]|\]\[)[ \t]*|[ \t]+) [0-9]+)*
            [ \t]*
        )
      \]\](?!\])
    | (?<![A-Za-z0-9_!\[])\[(?P<single>0?[1-9]|1[0-9]|20)\](?![\](:])
    """,
    re.DOTALL | re.VERBOSE,
)
_NUMBER = re.compile(r"[0-9]+")
_CHUNK_HEADER = re.compile(
    r"^\[文档:[^\r\n]*?\|[ \t]*章节:[^\r\n]*?\][ \t]*(?:\r?\n|$)"
)


def extract_and_verify_citations(
    raw_answer: str,
    context_chunks: list[RetrievedChunk],
) -> tuple[str, list[Citation]]:
    """清洗正文角标，并按首次出现的顺序从上下文回填引用卡片。"""
    max_id = len(context_chunks)
    max_digits = len(str(max_id))
    parts: list[str] = []
    citations: dict[int, Citation] = {}

    def append_text(text: str) -> None:
        cursor = 0
        adjacent_ids: set[int] = set()
        for token in _TEXT_TOKEN.finditer(text):
            if token.start() > cursor:
                parts.append(text[cursor:token.start()])
                adjacent_ids.clear()
            cursor = token.end()

            if token["inline_code"] is not None:
                parts.append(token[0])
                adjacent_ids.clear()
                continue

            for number in _NUMBER.findall(token["group"] or token["single"]):
                # 先按位数筛掉越界长数字，避免超出 int 的字符串转换上限。
                digits = number.lstrip("0")
                if not digits or len(digits) > max_digits:
                    continue
                ref_id = int(digits)
                if ref_id > max_id or ref_id in adjacent_ids:
                    continue
                parts.append(f"[[{ref_id}]]")
                adjacent_ids.add(ref_id)

                if ref_id not in citations:
                    chunk = context_chunks[ref_id - 1].chunk
                    snippet = _CHUNK_HEADER.sub("", chunk.text, count=1)
                    citations[ref_id] = Citation(
                        ref_id=ref_id,
                        doc_name=chunk.doc_name,
                        page_num=chunk.page_num,
                        section_path=chunk.section_path,
                        snippet=snippet if len(snippet) <= 200 else snippet[:197] + "...",
                    )
        parts.append(text[cursor:])

    cursor = 0
    for fence in _FENCED_CODE.finditer(raw_answer):
        append_text(raw_answer[cursor:fence.start()])
        parts.append(fence[0])
        cursor = fence.end()
    append_text(raw_answer[cursor:])
    return "".join(parts), list(citations.values())


if __name__ == "__main__":
    from src.schemas import DocumentChunk

    context_chunks = [
        RetrievedChunk(
            chunk=DocumentChunk(
                chunk_id=f"travel-{page}",
                doc_name="travel_policy_2025.pdf",
                page_num=page,
                section_path="差旅标准",
                text=f"[文档: travel_policy_2025.pdf | 章节: 差旅标准]\n{body}",
            )
        )
        for page, body in [(4, "住宿限额为500元。"), (7, "报销时请附住宿发票。"), (12, "交通费用按实际支出报销。")]
    ]
    answer, citations = extract_and_verify_citations(
        "住宿上限为500元[[1, 2]]，详见规定[[9]]。",
        context_chunks,
    )
    assert answer == "住宿上限为500元[[1]][[2]]，详见规定。"
    assert [(citation.ref_id, citation.page_num) for citation in citations] == [
        (1, context_chunks[0].chunk.page_num),
        (2, context_chunks[1].chunk.page_num),
    ]
    print(answer)
    for citation in citations:
        print(f"[[{citation.ref_id}]] {citation.doc_name} 第{citation.page_num}页 · {citation.snippet}")
