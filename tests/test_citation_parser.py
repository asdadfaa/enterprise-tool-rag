import pytest

from src.generation.citation_parser import extract_and_verify_citations
from src.schemas import Citation, DocumentChunk, RetrievedChunk


def make_chunk(number: int, text: str = "差旅报销原文") -> RetrievedChunk:
    return RetrievedChunk(
        chunk=DocumentChunk(
            chunk_id=f"travel-{number}",
            doc_name="travel_policy_2025.pdf",
            page_num=number * 2,
            section_path=f"差旅标准 > 第{number}节",
            text=text,
        )
    )


@pytest.fixture
def context_chunks() -> list[RetrievedChunk]:
    return [make_chunk(number) for number in range(1, 6)]


@pytest.mark.parametrize(
    ("raw_answer", "expected_ids"),
    [
        ("住宿标准[[1]]。", [1]),
        ("住宿标准[[1]][[3]]。", [1, 3]),
        ("先看[[3]]，再看[[5]]。", [3, 5]),
        ("先看[[5]]，再看[[3]]。", [5, 3]),
    ],
)
def test_preserves_context_ids_and_order(raw_answer, expected_ids, context_chunks):
    answer, citations = extract_and_verify_citations(raw_answer, context_chunks)

    assert answer == raw_answer
    assert citations == [
        Citation(
            ref_id=number,
            doc_name="travel_policy_2025.pdf",
            page_num=number * 2,
            section_path=f"差旅标准 > 第{number}节",
            snippet="差旅报销原文",
        )
        for number in expected_ids
    ]


@pytest.mark.parametrize(
    ("marker", "expected"),
    [
        ("[[1, 2]]", "[[1]][[2]]"),
        ("[[1，2]]", "[[1]][[2]]"),
        ("[[1、3]]", "[[1]][[3]]"),
        ("[[1、2、3]]", "[[1]][[2]][[3]]"),
        ("[[1; 2]]", "[[1]][[2]]"),
        ("[[1；2]]", "[[1]][[2]]"),
        ("[[1 2]]", "[[1]][[2]]"),
        ("[[1][2]]", "[[1]][[2]]"),
        ("[[1][2][3]]", "[[1]][[2]][[3]]"),
        ("[[01]]", "[[1]]"),
        ("[[1, 9]]", "[[1]]"),
        ("[[0]][[00]][[9]]", ""),
        ("[[1, 1]]", "[[1]]"),
        ("[[1]][[1]]", "[[1]]"),
    ],
)
def test_normalizes_and_validates_markers(marker, expected, context_chunks):
    answer, citations = extract_and_verify_citations(f"资料{marker}。", context_chunks[:3])

    assert answer == f"资料{expected}。"
    assert "".join(f"[[{citation.ref_id}]]" for citation in citations) == expected


def test_repeated_reference_stays_at_both_claims(context_chunks):
    raw_answer = "住宿标准A[[1]]，交通标准B[[1]]。"
    answer, citations = extract_and_verify_citations(raw_answer, context_chunks)

    assert answer == raw_answer
    assert [citation.ref_id for citation in citations] == [1]


def test_single_bracket_citation_uses_range_and_context():
    chunks = [make_chunk(number) for number in range(1, 21)]
    answer, citations = extract_and_verify_citations("见[1]与[20]、[21]、[0]。", chunks)

    assert answer == "见[[1]]与[[20]]、[21]、[0]。"
    assert [citation.ref_id for citation in citations] == [1, 20]

    assert extract_and_verify_citations("见[2]。", chunks[:1]) == ("见。", [])


@pytest.mark.parametrize(
    "text",
    [
        "[1](https://example.com)",
        "[1]: https://example.com",
        "![1](a.png)",
        "arr[1] / v2[1]",
        "[2024] / [2024年] / [甲] / [0]",
        "[[[1]]]",
        "[1]]",
    ],
)
def test_preserves_non_citation_brackets(text, context_chunks):
    assert extract_and_verify_citations(text, context_chunks) == (text, [])


@pytest.mark.parametrize(
    "code",
    [
        "`[1]` / `[[1]]` / `arr[2]`",
        "``带 ` 的 [[1]]``",
        "```python\n[1]\n[[2]]\narr[2]\n```",
        "~~~python\r\n[1]\r\n[[2]]\r\n~~~",
        "````text\n```\n[[2]]\n````",
    ],
)
def test_preserves_code_and_parses_citations_outside_it(code, context_chunks):
    answer, citations = extract_and_verify_citations(f"{code}\n参见[3]。", context_chunks)

    assert answer == f"{code}\n参见[[3]]。"
    assert [citation.ref_id for citation in citations] == [3]


def test_unclosed_fence_preserves_code_to_end(context_chunks):
    raw_answer = "参见[[3]]。\n```python\n[1]\n[[2]]"
    answer, citations = extract_and_verify_citations(raw_answer, context_chunks)

    assert answer == raw_answer
    assert [citation.ref_id for citation in citations] == [3]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("住宿500元。", "住宿500元。"),
        ("住" * 200, "住" * 200),
        ("住" * 201, "住" * 197 + "..."),
    ],
)
def test_snippet_excludes_chunk_header_and_caps_length(body, expected):
    text = f"[文档: travel_policy_2025.pdf | 章节: 第三章 > 住宿]\r\n{body}"
    _, citations = extract_and_verify_citations("[[1]]", [make_chunk(1, text)])

    assert citations[0].snippet == expected


def test_headerless_snippet_preserves_original_text():
    text = "  保留原文空格。\n第二行。"
    _, citations = extract_and_verify_citations("[[1]]", [make_chunk(1, text)])

    assert citations[0].snippet == text


def test_empty_answer_or_context(context_chunks):
    assert extract_and_verify_citations("", context_chunks) == ("", [])
    assert extract_and_verify_citations("原文[[1]][1][[0]]。", []) == ("原文。", [])
