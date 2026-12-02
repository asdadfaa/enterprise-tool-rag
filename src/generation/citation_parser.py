"""Step 07：编号锚定（[[id]]）解析、越界拦截与确定性页码回填模块。

对应编码任务卡：docs/deepseek_prompts/step_07_citation_parser.md
"""

from __future__ import annotations

from src.schemas import Citation, RetrievedChunk


def extract_and_verify_citations(
    raw_answer: str,
    context_chunks: list[RetrievedChunk],
) -> tuple[str, list[Citation]]:
    """从模型回答中解析 `[[k]]` 引用角标，剔除越界虚构编号并映射为真实文档与页码。

    设计约束：
    1. 兼容模型偶发写出的 `[1]`（注意避开 Markdown 链接 `[text](url)`）或标准 `[[1]]`、
       `[[1, 2]]`（需自动拆分为 `[[1]][[2]]`）格式。
    2. 合法编号范围为 `1 <= k <= len(context_chunks)`：
       - 若 `k` 合法：从 `context_chunks[k - 1].chunk` 确定性读取真实 `doc_name`、`page_num`、
         `section_path` 与前 180 字 `snippet` 构建 `Citation`（按首次出现顺序去重）。
       - 若 `k` 越界（例如只传了 5 段上下文但模型输出了 `[[8]]`）：从 `cleaned_answer` 中直接移除该非法角标！
    3. 返回 `(cleaned_answer, citations)`。
    """
    raise NotImplementedError("请使用 docs/deepseek_prompts/step_07_citation_parser.md 指导 DeepSeek 实现")
