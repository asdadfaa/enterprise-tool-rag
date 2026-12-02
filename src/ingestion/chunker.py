"""Step 02：保表与章节面包屑感知的结构化切块模块。

对应编码任务卡：docs/deepseek_prompts/step_02_chunker.md
"""

from __future__ import annotations

from src.config import settings
from src.schemas import DocumentChunk, ParsedPage


def chunk_pages(
    pages: list[ParsedPage],
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> list[DocumentChunk]:
    """将解析后的页面列表切分为结构化 DocumentChunk 列表。

    核心防坑约束（供 DeepSeek 实现时严格遵守）：
    1. **章节路径追踪**：识别 Markdown 标题行（`#`、`##`、`###`），维护当前层级栈并拼成
       `section_path`（如 `'第三章 差旅标准 > 3.2 住宿限额'`），跨页延续直到遇到同级或上级新标题。
    2. **表格原子性保护**：连续以 `|` 开头的 Markdown 表格块严禁在普通段落切分器中按字数拦腰截断！
       - 若整个表格 <= `chunk_size * 1.8`，将整张表作为一个独立 Chunk（`has_table=True`）；
       - 若超大表格超过上限需要按行切分为多个子块，**必须将表头前两行（列名行 + `|---|` 分隔行）
         复制到每一个子表格块开头**，确保任意子块单独被检索到时仍具备完整列名语义。
    3. **普通文本递归切分**：优先按 `["\\n\\n", "\\n", "。", "；", "！", "？", "，"]` 边界切分，
       目标长度 `chunk_size`，相邻块保留 `chunk_overlap` 字符重叠。
    4. **上下文前缀注入**：生成的每个 `DocumentChunk.text` 头部统一拼接：
       `[文档: {doc_name} | 章节: {section_path or '正文'}]\\n{正文或表格内容}`，提升向量自包含度。
    """
    raise NotImplementedError("请使用 docs/deepseek_prompts/step_02_chunker.md 指导 DeepSeek 实现")
