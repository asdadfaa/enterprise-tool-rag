"""Step 01：PDF 结构化保表解析与页眉页脚清洗模块。

对应编码任务卡：docs/deepseek_prompts/step_01_pdf_parser.md
"""

from __future__ import annotations

from pathlib import Path
from src.schemas import ParsedPage


def strip_repeated_headers_footers(
    raw_pages: list[tuple[int, str]],
    freq_ratio: float = 0.4,
) -> list[tuple[int, str]]:
    """识别并剥离整本 PDF 中高频重复出现的页眉与页脚行。

    设计约束（供 DeepSeek 实现时严格遵守）：
    1. 若总页数 < 4，直接原样返回，避免误删短文档正文。
    2. 统计每页非空首行与末行（归一化去除纯页码数字如 '第 12 页'、'12 / 68' 后）出现的页数占比；
       若占比 >= freq_ratio，视为页眉/页脚并在各页首尾剔除。
    3. 同步剔除单独成行的纯页码行（如 '- 5 -'、'Page 5'）。
    """
    raise NotImplementedError("请使用 docs/deepseek_prompts/step_01_pdf_parser.md 指导 DeepSeek 实现")


def parse_pdf_to_pages(pdf_path: Path) -> list[ParsedPage]:
    """将单个 PDF 文件按页解析为保留 Markdown 表格与标题的 ParsedPage 列表。

    设计约束：
    1. 使用 `pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)` 按页提取 Markdown。
    2. 页码 `page_num` 必须严格转为 **从 1 开始（1-based）** 的整数，与 PDF 阅读器显示页码一致。
    3. 调用 `strip_repeated_headers_footers` 清洗页眉页脚，跳过清洗后完全空白的页面。
    """
    raise NotImplementedError("请使用 docs/deepseek_prompts/step_01_pdf_parser.md 指导 DeepSeek 实现")


def parse_directory(raw_docs_dir: Path) -> list[ParsedPage]:
    """遍历目录下全部 .pdf 文件（按文件名排序）并汇总返回所有 ParsedPage。"""
    raise NotImplementedError("请使用 docs/deepseek_prompts/step_01_pdf_parser.md 指导 DeepSeek 实现")
