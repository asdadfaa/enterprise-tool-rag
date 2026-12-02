from logging import WARNING
from pathlib import Path
from shutil import copyfile

import pymupdf4llm
import pytest

from src.ingestion.pdf_parser import (
    parse_directory,
    parse_pdf_to_pages,
    strip_repeated_headers_footers,
)


RAW_DOCS = Path(__file__).resolve().parents[1] / "data" / "raw_docs"


@pytest.mark.parametrize(
    ("first_number", "last_number"),
    [("第 1 页", "- 2 -"), ("pAgE 3", "1 / 2"), ("— 5 —", "6")],
)
def test_short_document_keeps_repeated_text(first_number, last_number):
    body = "差旅管理办法\n\n附件说明"
    raw_pages = [
        (1, f"\n  {first_number}  \n\n{body}\n"),
        (2, f"{body}\n\n  {last_number}  \n\n"),
    ]

    assert strip_repeated_headers_footers(raw_pages) == [(1, body), (2, body)]


def test_long_document_removes_repeated_edges_and_keeps_body():
    labels = "甲乙丙丁戊己庚辛壬癸子丑"
    table = "| 项目 | 金额 |"
    raw_pages = [
        (
            page_num,
            (table if page_num <= 5 else f"报告第 {page_num} 页\nPage {page_num}") + "\n"
            f"{label}\n42\n正文结束\n保密文件 {page_num} / 12\n- {page_num} -",
        )
        for page_num, label in enumerate(labels, start=1)
    ]

    expected = [
        (page_num, (f"{table}\n" if page_num <= 5 else "") + f"{label}\n42\n正文结束")
        for page_num, label in enumerate(labels, start=1)
    ]
    assert strip_repeated_headers_footers(raw_pages) == expected


def test_annual_report_preserves_financial_table():
    report = RAW_DOCS / "海康威视_2024年年度报告摘要.pdf"
    pages = parse_pdf_to_pages(report)

    assert [page.page_num for page in pages] == [1, 2, 3, 4, 5, 6, 7]
    assert {page.doc_name for page in pages} == {report.name}
    header = "杭州海康威视数字技术股份有限公司 2024 年年度报告摘要"
    assert all(header not in page.markdown_text for page in pages)

    table_lines = [line for line in pages[2].markdown_text.splitlines() if line.startswith("|")]
    assert any("|营业收入（元）|92,495,525,118.30|" in line and "|3.53%|" in line for line in table_lines)
    assert any("|归属于上市公司股东的净利润（元）|11,977,327,023.54|" in line for line in table_lines)
    assert all(
        "<br" not in line.lower()
        for page in pages
        for line in page.markdown_text.splitlines()
        if line.startswith("|")
    )


def test_travel_policy_preserves_title_standards_and_error_table():
    pages = parse_pdf_to_pages(RAW_DOCS / "travel_policy_2025.pdf")

    assert [page.page_num for page in pages] == [1, 2]
    first_page, second_page = [page.markdown_text for page in pages]
    assert "星辰智算科技员工差旅费报销管理办法（2025版）" in first_page.splitlines()[0]
    assert (
        "|**城市等级**|**职级**|**住宿限额(元/晚)**|**市内交通包干(元/天)**|"
        "**伙食补助(元/天)**|**单日综合参考上限(元)**|\n"
        "|---|---|---|---|---|---|\n"
        "|一线城市|普通员工|550|80|100|730|\n"
        "|一线城市|经理级|750|120|120|990|\n"
        "|一线城市|总监级|1000|160|150|1310|\n"
        "|省会城市|普通员工|420|60|80|560|\n"
        "|省会城市|经理级|600|90|100|790|\n"
        "|省会城市|总监级|800|120|120|1040|\n"
        "|其他城市|普通员工|320|50|60|430|\n"
        "|其他城市|经理级|480|70|80|630|\n"
        "|其他城市|总监级|650|100|100|850|"
    ) in first_page
    assert "|ERR-4012|住宿限额校验|" in first_page
    assert "确属超标需补提" in first_page
    assert "设备未完成二次验证" in second_page


def test_parser_handles_metadata_fallbacks_and_table_break_variants(monkeypatch):
    chunks = [
        {
            "metadata": {"page_number": 0, "page": 99},
            "text": "正文<br>换行\n\n\n\n|<BR />扣除非经常性损<br>益|3.<br/>53%|Travel<BR>Policy<br />|",
        },
        {"metadata": {"page": 1}, "text": "旧版元数据"},
        {"metadata": {"page_number": 2}, "text": "\nPage 3\n"},
        {"text": "后续正文"},
    ]
    monkeypatch.setattr(pymupdf4llm, "to_markdown", lambda path, *, page_chunks: chunks)

    pages = parse_pdf_to_pages(Path("sample.pdf"))

    assert [(page.page_num, page.markdown_text) for page in pages] == [
        (1, "正文<br>换行\n\n|扣除非经常性损益|3.53%|Travel Policy|"),
        (2, "旧版元数据"),
        (4, "后续正文"),
    ]


def test_directory_skips_corrupt_pdf_and_returns_pages_in_filename_order(tmp_path, caplog):
    valid_pdf = RAW_DOCS / "travel_policy_2025.pdf"
    copyfile(valid_pdf, tmp_path / "z-last.pdf")
    (tmp_path / "m-corrupt.pdf").write_bytes(b"This is not a PDF.")
    copyfile(valid_pdf, tmp_path / "a-first.pdf")

    pages = parse_directory(tmp_path)

    assert [(page.doc_name, page.page_num) for page in pages] == [
        ("a-first.pdf", 1),
        ("a-first.pdf", 2),
        ("z-last.pdf", 1),
        ("z-last.pdf", 2),
    ]
    assert any(
        record.levelno == WARNING and "m-corrupt.pdf" in record.getMessage()
        for record in caplog.records
    )
