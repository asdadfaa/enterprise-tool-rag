"""Step 06：基于 AST 语法树白名单的安全计算器与标准化财务核算工具。

对应编码任务卡：docs/deepseek_prompts/step_06_calculator_tool.md
安全红线：严禁在本文件任何位置使用 Python 内置 `eval()` 或 `exec()`！
"""

from __future__ import annotations

from typing import Any

# 已由架构层锁定的 OpenAI / DeepSeek Function Calling 标准工具定义（请勿更改函数名与参数名）
TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "safe_calculate",
            "description": (
                "安全算术计算器。当问题涉及加减乘除、括号四则混合运算、报销总额累加、"
                "差额或多步百分比计算时必须调用此工具，严禁大模型心算。仅支持纯数学表达式。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "纯数字与运算符组成的算式，例如 '(412.09 - 375.78) / 375.78 * 100' 或 '500 * 3 + 120 * 3'",
                    },
                    "unit_note": {
                        "type": "string",
                        "description": "计算前确认单位已对齐的简要说明，例如 '单位均为亿元' 或 '住宿元/晚 × 天数'",
                    },
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_financial_metric",
            "description": (
                "标准化财务与统计指标计算工具：支持计算同比增长率(yoy_growth)、"
                "占比(ratio)和差值(diff)，自动保留两位小数并附带百分比格式。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "metric_type": {
                        "type": "string",
                        "enum": ["yoy_growth", "ratio", "diff"],
                        "description": "yoy_growth=(本期-同期)/|同期|*100%; ratio=部分/整体*100%; diff=本期-同期",
                    },
                    "current_value": {
                        "type": "number",
                        "description": "本期数值或分子数值（需与基准数值单位一致）",
                    },
                    "base_value": {
                        "type": "number",
                        "description": "上年同期数值、基准数值或分母数值",
                    },
                },
                "required": ["metric_type", "current_value", "base_value"],
            },
        },
    },
]


def safe_calculate(expression: str, unit_note: str = "") -> str:
    """基于 `ast.parse(expression, mode='eval')` 白名单求值，返回精确结果字符串。

    设计约束：
    1. 仅允许 AST 节点：`Expression`, `BinOp`, `UnaryOp`, `Constant`(int/float),
       以及运算符 `Add`, `Sub`, `Mult`, `Div`, `Pow`(指数上限 <= 10), `Mod`, `USub`, `UAdd`。
    2. 遇到除零或非法字符时不要抛出未捕获异常导致服务崩溃，而是返回清晰的错误提示字符串（如
       `'计算错误：除数不能为 0'`），便于大模型在下一轮修正或说明。
    """
    raise NotImplementedError("请使用 docs/deepseek_prompts/step_06_calculator_tool.md 指导 DeepSeek 实现")


def compute_financial_metric(metric_type: str, current_value: float, base_value: float) -> str:
    """计算标准化财务指标并返回带公式说明与四舍五入结果的字符串。"""
    raise NotImplementedError("请使用 docs/deepseek_prompts/step_06_calculator_tool.md 指导 DeepSeek 实现")


def dispatch_tool_call(tool_name: str, arguments: dict[str, Any]) -> str:
    """统一工具路由分发入口：根据 `tool_name` 调用对应函数并返回字符串结果。"""
    raise NotImplementedError("请使用 docs/deepseek_prompts/step_06_calculator_tool.md 指导 DeepSeek 实现")
