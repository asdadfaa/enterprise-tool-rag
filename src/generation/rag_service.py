"""Step 08：RAG 核心生成编排服务（上下文组装 + DeepSeek Function Calling 循环 + SSE 流式输出）。

对应编码任务卡：docs/deepseek_prompts/step_08_rag_service.md
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Iterator
from math import isfinite
from time import perf_counter
from typing import Any

from openai import OpenAI

from src.config import settings
from src.generation.citation_parser import extract_and_verify_citations
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import LocalReranker
from src.schemas import AskRequest, AskResponse, PipelineConfigOverride, RetrievedChunk, ToolCallRecord
from src.tools.calculator import TOOLS_SCHEMA, dispatch_tool_call

REFUSAL_ANSWER = "根据现有知识库文档，未找到足够依据回答该问题。"

# 架构层锁定的防幻觉与编号溯源系统提示词模板
SYSTEM_PROMPT = """你是一位严谨的企业知识库 AI 助手。请严格且唯一地依据下方提供的 `<source>` 参考资料回答用户问题。

【核心铁律】
1. 严禁编造事实或动用外部常识猜测：若 `<source>` 中不包含回答问题所需的依据，请直接回答：“根据现有知识库文档，未找到足够依据回答该问题。”，且不要附加任何引用编号。
2. 强制工具核算：凡涉及两个及以上数字的四则运算、同比增幅、占比、差额或差旅报销额度汇总，必须先从 `<source>` 提取准确原始数值（注意核对单位如万元/亿元是否一致），然后调用计算工具获取精确结果；若缺失任一必要原始数值，严禁猜测数值调工具，直接说明缺失哪项数据。
3. 编号锚定溯源：在引用某条资料的结论或数字句末，必须且只能使用双中括号数字编号标注出处，例如 `[[1]]` 或 `[[1]][[3]]`，编号严格对应 `<source id="k">` 中的 `id`，严禁自行编造文档名或页码。
4. 当用户要求分别列出多项、多个主体或各期明细数据时，即使你调用计算工具求出了合计值，回答中也必须先逐项列出各自的原始分项数值，再给出汇总结果，严禁只输出总和而遗漏分项明细。"""


_SOURCE_TAG_RE = re.compile(r"(?i)<(/?source\b)")


def format_sources_xml(chunks: list[RetrievedChunk]) -> str:
    """将 Top-K 切片格式化为带编号的 `<source id="1" doc="..." page="...">` XML 文本块（防标签逃逸注入）。"""
    blocks: list[str] = []
    for idx, item in enumerate(chunks, start=1):
        c = item.chunk
        safe_doc = html.escape(c.doc_name, quote=True)
        safe_section = html.escape(c.section_path, quote=True)
        safe_text = _SOURCE_TAG_RE.sub(r"&lt;\1", c.text)
        blocks.append(
            f'<source id="{idx}" doc="{safe_doc}" page="{c.page_num}" '
            f'section="{safe_section}">\n{safe_text}\n</source>'
        )
    return "\n\n".join(blocks)


class RAGService:
    """串联混合检索、Rerank 阈值拒答、Function Calling 工具循环与引用校验的核心编排类。"""

    def __init__(
        self,
        retriever: Any | None = None,
        reranker: Any | None = None,
        client: Any | None = None,
    ) -> None:
        self.settings = settings
        if client is None:
            api_key = self.settings.deepseek_api_key.strip()
            if not api_key or "replace-with" in api_key:
                raise ValueError("缺少有效的 DEEPSEEK_API_KEY，请在 .env 中配置真实密钥。")
            client = OpenAI(
                api_key=api_key,
                base_url=self.settings.deepseek_base_url,
                timeout=30.0,
            )
        self.client = client
        self.retriever = HybridRetriever() if retriever is None else retriever
        self.reranker = LocalReranker() if reranker is None else reranker

    def _estimate_cost(self, usage_dict: dict[str, int]) -> float:
        prompt = usage_dict.get("prompt_tokens", 0)
        completion = usage_dict.get("completion_tokens", 0)
        hit = max(0, min(usage_dict.get("cache_hit_tokens", 0), prompt))
        miss = max(0, prompt - hit)
        cost = (
            miss * self.settings.price_input_cache_miss_per_m
            + hit * self.settings.price_input_cache_hit_per_m
            + completion * self.settings.price_output_per_m
        ) / 1_000_000
        return round(cost, 6)

    @staticmethod
    def _accumulate_usage(total: dict[str, int], usage: Any) -> None:
        if usage is None:
            return
        cache_hit = getattr(usage, "prompt_cache_hit_tokens", None)
        if cache_hit is None:
            cache_hit = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None)
        total["cache_hit_tokens"] += cache_hit or 0
        total["prompt_tokens"] += getattr(usage, "prompt_tokens", None) or 0
        total["completion_tokens"] += getattr(usage, "completion_tokens", None) or 0

    def _detect_refusal(self, answer_text: str, has_valid_citations: bool = False) -> bool:
        text = answer_text.strip()
        if not text:
            return True
        strong_phrases = (
            "未找到足够依据", "没有足够依据", "未找到相关依据",
        )
        opening = text.lstrip('“"「> *#')
        if opening.startswith((REFUSAL_ANSWER, "知识库中未提及", *strong_phrases)):
            return True
        if len(text) <= 120 and any(phrase in text for phrase in strong_phrases):
            return True
        weak_phrases = ("知识库中未提及", "无法回答", "无法确定", "现有资料不足", "缺乏依据", "未提及")
        return not has_valid_citations and any(phrase in text for phrase in weak_phrases)

    def _retrieve_context(
        self, request: AskRequest, cfg: PipelineConfigOverride
    ) -> tuple[list[RetrievedChunk], bool, dict[str, float]]:
        started = perf_counter()
        candidates = self.retriever.retrieve(
            request.question,
            top_k=self.settings.rerank_candidates if cfg.use_rerank else cfg.top_k,
            use_hybrid=cfg.use_hybrid,
        )
        latency = {"retrieve_ms": (perf_counter() - started) * 1000, "rerank_ms": 0.0, "llm_ms": 0.0}
        if not cfg.use_rerank:
            top_chunks = candidates[:cfg.top_k]
            return top_chunks, not top_chunks, latency

        started = perf_counter()
        top_chunks, low_confidence = self.reranker.rerank(request.question, candidates, top_k=cfg.top_k)
        latency["rerank_ms"] = (perf_counter() - started) * 1000
        return top_chunks, low_confidence or not top_chunks, latency

    @staticmethod
    def _messages(question: str, chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"【参考资料】\n{format_sources_xml(chunks)}\n\n【用户问题】\n{question}"},
        ]

    def _completion_options(self, cfg: PipelineConfigOverride) -> Iterator[dict[str, Any]]:
        options = {"model": self.settings.deepseek_model, "temperature": 0.1}
        if cfg.use_tools:
            for _ in range(self.settings.max_tool_rounds):
                yield {**options, "tools": TOOLS_SCHEMA, "tool_choice": "auto"}
        yield options

    @staticmethod
    def _finite_tool_float(raw: str) -> float:
        value = float(raw)
        if not isfinite(value):
            raise ValueError("工具参数无法表示为有限的 JSON 数值")
        return value

    def _execute_tools(
        self, messages: list[dict[str, Any]], content: str | None, calls: list[dict[str, Any]]
    ) -> Iterator[ToolCallRecord]:
        messages.append({"role": "assistant", "content": content, "tool_calls": calls})
        for call in calls:
            name = call["function"]["name"]
            raw_args = call["function"]["arguments"] or "{}"
            try:
                parsed_args = json.loads(
                    raw_args, parse_float=self._finite_tool_float, parse_constant=self._finite_tool_float
                )
            except (ValueError, RecursionError):
                parsed_args = None
            arguments = parsed_args if isinstance(parsed_args, dict) else {"_raw": raw_args}
            # Step 06 直接解析原始 JSON，以 Decimal 保留财务数值精度。
            result = dispatch_tool_call(name, raw_args)
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
            yield ToolCallRecord(tool_name=name, arguments=arguments, result=result)

    def _build_response(
        self,
        request: AskRequest,
        raw_answer: str,
        chunks: list[RetrievedChunk],
        records: list[ToolCallRecord],
        usage: dict[str, int],
        latency: dict[str, float],
        started: float,
    ) -> AskResponse:
        answer, citations = extract_and_verify_citations(raw_answer, chunks)
        is_refusal = self._detect_refusal(answer, has_valid_citations=bool(citations))
        if is_refusal:
            answer = re.sub(r"\[\[[0-9]+\]\]", "", answer)
            citations = []
        cost = self._estimate_cost(usage)
        latency["total_ms"] = (perf_counter() - started) * 1000
        return AskResponse(
            question=request.question,
            answer=answer,
            is_refusal=is_refusal,
            citations=citations,
            retrieved_chunks=chunks,
            tool_calls=records,
            latency_ms={key: round(value, 2) for key, value in latency.items()},
            token_usage=usage,
            cost_rmb=cost,
        )

    def ask(self, request: AskRequest) -> AskResponse:
        """同步执行完整 RAG 问答。"""
        started = perf_counter()
        cfg = request.override or PipelineConfigOverride(top_k=self.settings.final_top_k)
        chunks, refuse, latency = self._retrieve_context(request, cfg)
        usage = dict.fromkeys(("prompt_tokens", "completion_tokens", "cache_hit_tokens"), 0)
        records: list[ToolCallRecord] = []
        raw_answer = REFUSAL_ANSWER
        if not refuse:
            llm_started = perf_counter()
            messages = self._messages(request.question, chunks)
            for options in self._completion_options(cfg):
                completion = self.client.chat.completions.create(messages=messages, **options)
                self._accumulate_usage(usage, getattr(completion, "usage", None))
                message = completion.choices[0].message
                raw_answer = message.content or ""
                tool_calls = getattr(message, "tool_calls", None)
                if "tools" not in options or not tool_calls:
                    break
                calls = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.function.name, "arguments": call.function.arguments or "{}"},
                    }
                    for call in tool_calls
                ]
                records.extend(self._execute_tools(messages, message.content, calls))
            latency["llm_ms"] = (perf_counter() - llm_started) * 1000
        return self._build_response(request, raw_answer, chunks, records, usage, latency, started)

    def ask_stream(self, request: AskRequest) -> Iterator[str]:
        """以 SSE 推送命中片段、工具记录、文本增量和最终校验结果。"""
        started = perf_counter()
        cfg = request.override or PipelineConfigOverride(top_k=self.settings.final_top_k)
        chunks, refuse, latency = self._retrieve_context(request, cfg)
        usage = dict.fromkeys(("prompt_tokens", "completion_tokens", "cache_hit_tokens"), 0)
        records: list[ToolCallRecord] = []
        yield self._sse({"type": "retrieval", "chunks": [item.model_dump() for item in chunks]})

        if refuse:
            raw_answer = REFUSAL_ANSWER
            yield self._sse({"type": "token", "delta": raw_answer})
        else:
            llm_started = perf_counter()
            messages = self._messages(request.question, chunks)
            for options in self._completion_options(cfg):
                completion = self.client.chat.completions.create(
                    messages=messages, stream=True, stream_options={"include_usage": True}, **options
                )
                parts: list[str] = []
                calls: dict[int, dict[str, Any]] = {}
                try:
                    for item in completion:
                        self._accumulate_usage(usage, getattr(item, "usage", None))
                        if not item.choices:
                            continue
                        delta = item.choices[0].delta
                        if delta.content:
                            parts.append(delta.content)
                            yield self._sse({"type": "token", "delta": delta.content})
                        if "tools" in options:
                            for tool_delta in getattr(delta, "tool_calls", None) or []:
                                self._merge_tool_delta(calls, tool_delta)
                finally:
                    close = getattr(completion, "close", None)
                    if close is not None:
                        close()

                raw_answer = "".join(parts)
                if not calls:
                    break
                ordered_calls = [calls[index] for index in sorted(calls)]
                for record in self._execute_tools(messages, raw_answer or None, ordered_calls):
                    records.append(record)
                    yield self._sse({"type": "tool", "record": record.model_dump()})
            latency["llm_ms"] = (perf_counter() - llm_started) * 1000

        response = self._build_response(request, raw_answer, chunks, records, usage, latency, started)
        yield self._sse({"type": "done", "response": response.model_dump()})

    @staticmethod
    def _merge_tool_delta(calls: dict[int, dict[str, Any]], delta: Any) -> None:
        call = calls.setdefault(
            delta.index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
        )
        call["id"] += delta.id or ""
        if delta.function is not None:
            call["function"]["name"] += delta.function.name or ""
            call["function"]["arguments"] += delta.function.arguments or ""

    @staticmethod
    def _sse(payload: dict[str, Any]) -> str:
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
