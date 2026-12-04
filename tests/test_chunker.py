from hashlib import md5
from itertools import groupby
from pathlib import Path

from src.ingestion.chunker import chunk_pages
from src.ingestion.pdf_parser import parse_pdf_to_pages
from src.schemas import ParsedPage


RAW_DOCS = Path(__file__).resolve().parents[1] / "data" / "raw_docs"


def test_tracks_heading_changes_and_inherits_only_within_document():
    pages = [
        ParsedPage(
            doc_name="差旅.pdf",
            page_num=1,
            markdown_text=(
                "这一段是文档开头的独立正文。\n"
                "# **管理办法** ##\n"
                "这一段介绍公司差旅管理办法。\n"
                "## **适用   范围**\n"
                "这一段介绍管理办法的适用范围。\n"
                "#### （ **1** ） 差旅标准 ###\n"
                "这一段介绍国内出差的住宿标准。\n"
                "## **报销细则** ##\n"
                "这一段介绍差旅费用的报销流程。"
            ),
        ),
        ParsedPage(doc_name="差旅.pdf", page_num=2, markdown_text="第二页继续介绍差旅费用报销流程。"),
        ParsedPage(doc_name="财报.pdf", page_num=1, markdown_text="新文档开头直接介绍年度经营成果。"),
        ParsedPage(doc_name="差旅.pdf", page_num=3, markdown_text="切回首份文档以后从正文重新开始。"),
    ]

    chunks = chunk_pages(pages)

    assert [(chunk.doc_name, chunk.page_num, chunk.section_path, chunk.text) for chunk in chunks] == [
        ("差旅.pdf", 1, "", "[文档: 差旅.pdf | 章节: 正文]\n这一段是文档开头的独立正文。"),
        ("差旅.pdf", 1, "管理办法", "[文档: 差旅.pdf | 章节: 管理办法]\n这一段介绍公司差旅管理办法。"),
        (
            "差旅.pdf", 1, "管理办法 > 适用 范围",
            "[文档: 差旅.pdf | 章节: 管理办法 > 适用 范围]\n这一段介绍管理办法的适用范围。",
        ),
        (
            "差旅.pdf", 1, "管理办法 > 适用 范围 > （1） 差旅标准",
            "[文档: 差旅.pdf | 章节: 管理办法 > 适用 范围 > （1） 差旅标准]\n"
            "这一段介绍国内出差的住宿标准。",
        ),
        (
            "差旅.pdf", 1, "管理办法 > 报销细则",
            "[文档: 差旅.pdf | 章节: 管理办法 > 报销细则]\n这一段介绍差旅费用的报销流程。",
        ),
        (
            "差旅.pdf", 2, "管理办法 > 报销细则",
            "[文档: 差旅.pdf | 章节: 管理办法 > 报销细则]\n第二页继续介绍差旅费用报销流程。",
        ),
        ("财报.pdf", 1, "", "[文档: 财报.pdf | 章节: 正文]\n新文档开头直接介绍年度经营成果。"),
        ("差旅.pdf", 3, "", "[文档: 差旅.pdf | 章节: 正文]\n切回首份文档以后从正文重新开始。"),
    ]


def test_preserves_tables_at_limit_and_repeats_headers_for_complete_rows():
    header = "|项目|金额|\n|---|---|"
    small_table = f"{header}\n|{'住宿' * 33}|500|"
    assert len(small_table) == 90
    rows = [f"|第{index}项{'差旅费用' * (25 if index == 7 else 3)}|{100 + index}|" for index in range(15)]
    large_table = "\n".join([header, *rows])
    lone_row = f"|{'补充项目' * 30}|600|"
    page = ParsedPage(
        doc_name="财务.pdf",
        page_num=1,
        markdown_text=(
            f"# **财务指标**\n这是表格前面独立的说明文字。\n{small_table}\n"
            f"这是两张表格中间的说明文字。\n{large_table}\n\n{lone_row}"
        ),
    )
    prefix = "[文档: 财务.pdf | 章节: 财务指标]\n"

    chunks = chunk_pages([page], chunk_size=50, chunk_overlap=0)

    assert [(chunk.has_table, chunk.text) for chunk in chunks[:3]] == [
        (False, prefix + "这是表格前面独立的说明文字。"),
        (True, prefix + small_table),
        (False, prefix + "这是两张表格中间的说明文字。"),
    ]
    subtables = chunks[3:-1]
    assert len(subtables) > 1
    assert all(chunk.has_table and chunk.text.startswith(prefix + header + "\n") for chunk in subtables)
    subtable_rows = [chunk.text.removeprefix(prefix + header + "\n").splitlines() for chunk in subtables]
    assert [row for batch in subtable_rows for row in batch] == rows
    assert [rows[7]] in subtable_rows
    assert all(len(chunk.text.removeprefix(prefix)) <= 90 for chunk in subtables if rows[7] not in chunk.text)
    assert chunks[-1].has_table and chunks[-1].text == prefix + lone_row


def test_splits_text_at_preferred_boundaries_with_overlap():
    first = "差旅申请需要提前确认目的地和出发时间。"
    second = "财务人员根据预算核对明细。"
    third = "出差人员应保存票据和交通凭证。"
    fourth = "跨部门审批结束之后及时归档。"
    page = ParsedPage(
        doc_name="正文.pdf", page_num=1, markdown_text=f"{first}\n\n{second}{third}{fourth}"
    )

    chunks = chunk_pages([page], chunk_size=36, chunk_overlap=6)

    assert [chunk.text.split("\n", 1)[1] for chunk in chunks] == [
        first,
        first[-6:] + "\n\n" + second + third,
        third[-6:] + fourth,
    ]
    assert all(not chunk.has_table for chunk in chunks)


def test_hard_splits_noise_and_short_numbers_with_stable_page_ids():
    word = "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥" * 3
    pages = [
        ParsedPage(
            doc_name="制度.pdf",
            page_num=1,
            markdown_text=f"   \n# 噪声\n短句。？！\n# 金额\n金额：7\n# 连续正文\n{word}",
        ),
        ParsedPage(doc_name="另一份.pdf", page_num=1, markdown_text="这是第二份文档独立的正文内容。"),
        ParsedPage(doc_name="制度.pdf", page_num=1, markdown_text="这是首份文档同一页的补充内容。"),
    ]

    chunks = chunk_pages(pages, chunk_size=24, chunk_overlap=6)

    assert [chunk.text.split("\n", 1)[1] for chunk in chunks] == [
        "金额：7", word[:24], word[18:42], word[36:60], word[54:],
        "这是第二份文档独立的正文内容。", "这是首份文档同一页的补充内容。",
    ]
    ids = [chunk.chunk_id for chunk in chunks]
    policy_hash = md5("制度.pdf".encode("utf-8")).hexdigest()[:8]
    other_hash = md5("另一份.pdf".encode("utf-8")).hexdigest()[:8]
    assert ids == [
        *(f"{policy_hash}_p001_c0{index}" for index in range(1, 6)),
        f"{other_hash}_p001_c01",
        f"{policy_hash}_p001_c06",
    ]
    assert len(ids) == len(set(ids))
    assert chunks == chunk_pages(pages, chunk_size=24, chunk_overlap=6)


def test_chunks_real_policy_and_annual_report_preserving_table_context():
    travel_name = "travel_policy_2025.pdf"
    report_name = "海康威视_2024年年度报告摘要.pdf"
    travel_pages = parse_pdf_to_pages(RAW_DOCS / travel_name)
    report_pages = parse_pdf_to_pages(RAW_DOCS / report_name)

    chunks = chunk_pages(travel_pages + report_pages)

    standards_header = "|**城市等级**|**职级**|"
    standards = [
        chunk for chunk in chunks
        if chunk.doc_name == travel_name and chunk.has_table and standards_header in chunk.text
    ]
    assert len(standards) == 1
    assert standards[0].page_num == 1
    assert standards[0].section_path.endswith(" > 二、多级差旅报销标准表")
    standards_body = standards[0].text.split("\n", 1)[1]
    assert len(standards_body) == 344
    assert "|一线城市|普通员工|550|80|100|730|" in standards_body
    assert standards_body.endswith("|其他城市|总监级|650|100|100|850|")

    error_tables = [
        chunk for chunk in chunks
        if chunk.doc_name == travel_name and chunk.page_num == 2 and chunk.has_table
    ]
    assert len(error_tables) == 1
    assert error_tables[0].section_path == (
        "星辰智算科技员工差旅费报销管理办法（2025版） > 四、星辰智办报销系统常见报错码排障表"
    )
    assert "|AUTH-105|" in error_tables[0].text

    finance_section = "（1）近三年主要会计数据和财务指标"
    finance = [
        chunk for chunk in chunks
        if chunk.doc_name == report_name and chunk.page_num == 3 and chunk.has_table
        and chunk.section_path.endswith(finance_section)
    ]
    assert len(finance) >= 2
    source_page = next(page for page in report_pages if page.page_num == 3)
    source_table = next(
        rows for is_table, group in groupby(source_page.markdown_text.splitlines(), lambda line: line.startswith("|"))
        if is_table and (rows := list(group))[0].startswith("||2024 年|")
    )
    assert len("\n".join(source_table)) == 997
    finance_bodies = [chunk.text.split("\n", 1)[1].splitlines() for chunk in finance]
    assert all(body[0].startswith("||2024 年|") and body[1].startswith("|---|") for body in finance_bodies)
    assert all(body[:2] == source_table[:2] for body in finance_bodies)
    assert [row for body in finance_bodies for row in body[2:]] == source_table[2:]

    ids = [chunk.chunk_id for chunk in chunks]
    assert len(ids) == len(set(ids))
