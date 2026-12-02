"""全链路冻结数据契约（Frozen Data Contracts）。

重要说明：
1. 本文件由架构层冻结，定义了五层架构（数据层→检索层→工具层→生成层→服务/评测层）之间
   传递的全部 Pydantic 数据结构。
2. 在指导 DeepSeek 编写任意模块代码时，请勿随意改动本文件中的类名与字段名，以确保各模块
   拼接时 100% 零接口错位。
"""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


# =====================================================================
# 1. 数据解析与切块层契约
# =====================================================================
class ParsedPage(BaseModel):
    """PDF 单页结构化解析结果。"""

    doc_name: str = Field(..., description="PDF 文件名，例如 '员工差旅管理办法.pdf'")
    page_num: int = Field(..., ge=1, description="从 1 开始计数的真实 PDF 页码")
    markdown_text: str = Field(..., description="清洗页眉页脚后、保留 Markdown 表格与标题的单页文本")


class DocumentChunk(BaseModel):
    """入库最小知识单元（切片）。"""

    chunk_id: str = Field(..., description="全局唯一切片 ID，例如 'docHash_p004_c02'")
    doc_name: str = Field(..., description="来源 PDF 文件名")
    page_num: int = Field(..., ge=1, description="来源 PDF 页码（1-based）")
    section_path: str = Field(default="", description="所属章节层级面包屑，如 '第三章 差旅标准 > 3.2 住宿限额'")
    text: str = Field(..., description="包含章节前缀与正文/完整表头的最终切片文本")
    has_table: bool = Field(default=False, description="该切片是否包含 Markdown 表格")


# =====================================================================
# 2. 检索与重排层契约
# =====================================================================
class RetrievedChunk(BaseModel):
    """携带多阶段检索与重排得分的命中切片。"""

    chunk: DocumentChunk
    dense_score: float | None = Field(default=None, description="FAISS 余弦相似度得分")
    dense_rank: int | None = Field(default=None, description="稠密检索排名（从 1 开始）")
    bm25_rank: int | None = Field(default=None, description="BM25 稀疏检索排名（从 1 开始）")
    rrf_score: float = Field(default=0.0, description="双路倒数秩融合（RRF）得分")
    rerank_score: float = Field(
        default=0.0,
        description="Cross-Encoder 经 Sigmoid 归一化后的相关性得分（0.0 ~ 1.0）",
    )


# =====================================================================
# 3. 生成、溯源与工具调用层契约
# =====================================================================
class Citation(BaseModel):
    """确定性回填后的引用出处卡片。"""

    ref_id: int = Field(..., ge=1, description="对应回答正文中的 [[ref_id]] 编号")
    doc_name: str = Field(..., description="真实文档名称")
    page_num: int = Field(..., ge=1, description="真实页码")
    section_path: str = Field(default="", description="章节路径")
    snippet: str = Field(..., description="命中切片原文摘要（供前端展开核对）")


class ToolCallRecord(BaseModel):
    """单次 Function Calling 工具执行轨迹。"""

    tool_name: str = Field(..., description="调用的工具函数名")
    arguments: dict[str, Any] = Field(default_factory=dict, description="模型传入的参数字典")
    result: str = Field(..., description="工具执行返回的字符串结果")


class PipelineConfigOverride(BaseModel):
    """流水线运行开关（供前端调试栏与第 3 周消融实验一键切换策略）。"""

    use_hybrid: bool = Field(default=True, description="True: BM25+FAISS 双路 RRF；False: 仅单路向量检索")
    use_rerank: bool = Field(default=True, description="True: 启用 BGE-Reranker 重排与阈值拒答；False: 跳过重排")
    use_tools: bool = Field(default=True, description="True: 启用计算器 Function Calling；False: 纯文本生成")
    top_k: int = Field(default=5, ge=1, le=10, description="最终送入大模型的上下文切片数量")


# =====================================================================
# 4. 服务接口层契约（FastAPI 请求与响应）
# =====================================================================
class AskRequest(BaseModel):
    """问答接口请求体。"""

    question: str = Field(..., min_length=1, max_length=1000, description="用户提问内容")
    override: PipelineConfigOverride | None = Field(
        default=None,
        description="可选流水线策略覆盖（不传则使用全局最优完整配置）",
    )


class AskResponse(BaseModel):
    """问答接口完整响应体。"""

    question: str
    answer: str = Field(..., description="携带 [[id]] 引用角标的 Markdown 格式回答")
    is_refusal: bool = Field(default=False, description="是否触发了无依据拒答")
    citations: list[Citation] = Field(default_factory=list, description="去重且校验合法的引用出处列表")
    retrieved_chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="召回重排后的候选切片列表（供调试面板展示）",
    )
    tool_calls: list[ToolCallRecord] = Field(default_factory=list, description="本次问答触发的工具调用记录")
    latency_ms: dict[str, float] = Field(
        default_factory=dict,
        description="各阶段耗时毫秒数，包含 retrieve_ms, rerank_ms, llm_ms, total_ms",
    )
    token_usage: dict[str, int] = Field(
        default_factory=dict,
        description="Token 消耗统计，包含 prompt_tokens, completion_tokens, cache_hit_tokens",
    )
    cost_rmb: float = Field(default=0.0, description="本次请求估算 API 成本（人民币元）")


# =====================================================================
# 5. 量化评测与消融实验层契约（100 题黄金测试集）
# =====================================================================
QuestionCategory = Literal["single_hop", "numerical_calc", "multi_hop", "unanswerable"]


class GoldSource(BaseModel):
    """标准答案对应的真实文档与页码集合（锚定页码而非易变的 chunk_id）。"""

    doc_name: str
    pages: list[int] = Field(..., min_length=1)


class EvalSample(BaseModel):
    """黄金测试集单道题目定义（对应 golden_100.jsonl 每行结构）。"""

    qid: str = Field(..., description="题目编号，如 Q001")
    category: QuestionCategory = Field(..., description="四维题型分类标签")
    question: str
    ground_truth: str = Field(..., description="人工核验后的标准答案")
    key_numbers: list[str] = Field(
        default_factory=list,
        description="数值计算题必含的关键结果数字字符串（如 ['36.31', '9.66']），用于确定性容差校验",
    )
    gold_sources: list[GoldSource] = Field(
        default_factory=list,
        description="可回答题的标准出处列表；无依据拒答题为空列表",
    )
    is_answerable: bool = Field(default=True, description="知识库中是否存在依据")


class EvalItemResult(BaseModel):
    """单道评测题运行结果明细。"""

    qid: str
    category: QuestionCategory
    question: str
    pred_answer: str
    is_refusal: bool
    recall_at_5: float | None = Field(default=None, description="可回答题的页级 Recall@5（拒答题为 None）")
    answer_score: float = Field(..., ge=0.0, le=1.0, description="答案正确性得分（0.0 / 0.5 / 1.0）")
    citation_precision: float | None = Field(default=None, description="引用角标命中率")
    is_hallucination: bool = Field(default=False, description="是否存在无中生有或拒答失败幻觉")
    latency_sec: float
    cost_rmb: float
    judge_reason: str = Field(default="", description="判分依据简述")


class EvalSummaryReport(BaseModel):
    """单组实验聚合六维指标报告。"""

    experiment_name: str
    total_questions: int
    recall_at_5: float
    answer_accuracy: float
    numerical_accuracy: float
    citation_precision: float
    hallucination_rate: float
    p95_latency_sec: float
    avg_cost_rmb: float
