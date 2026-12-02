"""Step 08：RAG 核心生成编排服务（上下文组装 + DeepSeek Function Calling 循环 + SSE 流式输出）。

对应编码任务卡：docs/deepseek_prompts/step_08_rag_service.md
"""

from __future__ import annotations

from collections.abc import Iterator
from src.config import settings
from src.schemas import AskRequest, AskResponse, RetrievedChunk

# 架构层锁定的防幻觉与编号溯源系统提示词模板
SYSTEM_PROMPT = """你是一位严谨的企业知识库 AI 助手。请严格且唯一地依据下方提供的 `<source>` 参考资料回答用户问题。

【核心铁律】
1. 严禁编造事实或动用外部常识猜测：若 `<source>` 中不包含回答问题所需的依据，请直接回答：“根据现有知识库文档，未找到足够依据回答该问题。”，且不要附加任何引用编号。
2. 强制工具核算：凡涉及两个及以上数字的四则运算、同比增幅、占比、差额或差旅报销额度汇总，必须先从 `<source>` 提取准确原始数值（注意核对单位如万元/亿元是否一致），然后调用计算工具获取精确结果；若缺失任一必要原始数值，严禁猜测数值调工具，直接说明缺失哪项数据。
3. 编号锚定溯源：在引用某条资料的结论或数字句末，必须且只能使用双中括号数字编号标注出处，例如 `[[1]]` 或 `[[1]][[3]]`，编号严格对应 `<source id="k">` 中的 `id`，严禁自行编造文档名或页码。"""


def format_sources_xml(chunks: list[RetrievedChunk]) -> str:
    """将 Top-K 切片格式化为带编号的 `<source id="1" doc="..." page="...">` XML 文本块。"""
    blocks: list[str] = []
    for idx, item in enumerate(chunks, start=1):
        c = item.chunk
        blocks.append(
            f'<source id="{idx}" doc="{c.doc_name}" page="{c.page_num}" '
            f'section="{c.section_path}">\n{c.text}\n</source>'
        )
    return "\n\n".join(blocks)


class RAGService:
    """串联混合检索、Rerank 阈值拒答、Function Calling 工具循环与引用校验的核心编排类。"""

    def __init__(self) -> None:
        self.settings = settings
        # TODO [Step 08]: 初始化 HybridRetriever、LocalReranker 与 OpenAI(DeepSeek) 客户端

    def ask(self, request: AskRequest) -> AskResponse:
        """同步执行完整 RAG 问答闭环（供 `/api/ask` 接口、CLI 与自动化评测脚本调用）。

        标准流程：
        1. 读取 `request.override`（若为 None 则使用默认全开策略）。
        2. 调用 `HybridRetriever.retrieve` 获取候选集（记录 `retrieve_ms`）。
        3. 若 `use_rerank=True`，调用 `LocalReranker.rerank`（记录 `rerank_ms`）；
           若判定 `is_low_confidence=True`，直接构造标准拒答 `AskResponse(is_refusal=True, cost_rmb=0.0)` 返回！
        4. 拼装 `SYSTEM_PROMPT` + `format_sources_xml` + 用户问题，调用 `deepseek-chat`：
           - 若 `use_tools=True`，挂载 `TOOLS_SCHEMA`，最多循环 `settings.max_tool_rounds` 轮处理 `tool_calls`。
        5. 调用 `extract_and_verify_citations` 校验角标并生成 `citations`，统计 Token 耗用与人民币成本。
        """
        raise NotImplementedError("请使用 docs/deepseek_prompts/step_08_rag_service.md 指导 DeepSeek 实现")

    def ask_stream(self, request: AskRequest) -> Iterator[str]:
        """以 Server-Sent Events (SSE, `data: {...}\\n\\n`) 流式推送问答过程事件（供前端打字机展示）。

        推送 JSON 事件类型约定：
        - `{"type": "retrieval", "chunks": [...]}`：检索与重排完成后立即推送命中参考片段；
        - `{"type": "tool", "record": {...}}`：若触发计算工具，推送工具调用参数与计算结果；
        - `{"type": "token", "delta": "..."}`：最终回答逐词流式增量；
        - `{"type": "done", "response": {...}}`：流结束时推送校验后的完整 `AskResponse`（含准确引用卡片与耗时成本）。
        """
        raise NotImplementedError("请使用 docs/deepseek_prompts/step_08_rag_service.md 指导 DeepSeek 实现")
