"""Step 06：基于 AST 语法树白名单的安全计算器与标准化财务核算工具。

对应编码任务卡：docs/deepseek_prompts/step_06_calculator_tool.md
仅通过 AST 白名单求值，避免动态执行用户输入。
"""

from __future__ import annotations

import ast
import json
import operator
import re
from decimal import ROUND_HALF_UP, Context, Decimal, localcontext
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


_TRANSLATION = str.maketrans("（）×÷＋－＊／−﹢﹣％", "()*/+-*/-+-%")
_GROUPED_NUMBER = re.compile(r"(?<![\w.,])[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?(?![\w.,])")
_PERCENT = re.compile(
    r"(?<![\w.,])(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\s*%(?!\s*[\d.(])"
)
_MAX_EXPRESSION_LENGTH = 500
_MAX_AST_DEPTH = 20
_MAX_POWER = 10
_MAX_MAGNITUDE = Decimal("1e15")
_DECIMAL_CONTEXT = Context(prec=50, rounding=ROUND_HALF_UP, Emin=-999, Emax=999)

_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _apply_binary(op: type[ast.operator], left: Decimal, right: Decimal) -> Decimal:
    if not right and op in (ast.Div, ast.Mod):
        raise ValueError("除数不能为 0")
    if op is ast.Pow:
        if right.copy_abs() > _MAX_POWER:
            raise ValueError(f"指数绝对值不能超过 {_MAX_POWER}")
        if left < 0 and right != right.to_integral_value():
            raise ValueError("不支持复数结果")
        if not right:
            return Decimal(1)
        if not left and right < 0:
            raise ValueError("除数不能为 0")

    if op is ast.Mod:
        # Decimal 的取模要求整数商能放进当前精度，即使余数本身很小。
        with localcontext() as context:
            context.prec = max(context.prec, left.adjusted() - right.adjusted() + 2)
            remainder = left % right
        # Python 的取模结果跟随除数的符号。
        if remainder and remainder.is_signed() != right.is_signed():
            return remainder + right
        return remainder
    return _BINARY_OPERATORS[op](left, right)


def _evaluate(node: ast.AST, source: str, depth: int = 1) -> Decimal:
    if depth > _MAX_AST_DEPTH:
        raise ValueError(f"算式深度不能超过 {_MAX_AST_DEPTH} 层")

    if isinstance(node, ast.Expression):
        return _evaluate(node.body, source, depth + 1)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        result = Decimal(str(node.value))
        if isinstance(node.value, float) and result and result.is_finite():
            # 使用原始十进制字面量，避免解析成 float 时提前越过舍入中点。
            result = Decimal(ast.get_source_segment(source, node))
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        result = _UNARY_OPERATORS[type(node.op)](_evaluate(node.operand, source, depth + 1))
    elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate(node.left, source, depth + 1)
        right = _evaluate(node.right, source, depth + 1)
        result = _apply_binary(type(node.op), left, right)
    else:
        raise ValueError(f"仅支持数字和允许的算术运算，遇到不支持的表达式节点 {type(node).__name__}")

    if not result.is_finite() or result.copy_abs() > _MAX_MAGNITUDE:
        raise ValueError("数值超出范围，绝对值不能超过 1e15，且必须为有限实数")
    return result


def safe_calculate(expression: str, unit_note: str = "") -> str:
    """计算白名单内的算式，返回四位和两位小数或中文错误信息。"""
    if not isinstance(expression, str) or not isinstance(unit_note, str):
        return "计算错误: 算式和单位说明必须是字符串"
    expression = expression.strip()
    if not expression:
        return "计算错误: 算式不能为空"
    if len(expression) > _MAX_EXPRESSION_LENGTH:
        return f"计算错误: 算式长度不能超过 {_MAX_EXPRESSION_LENGTH} 个字符"

    cleaned_expr = expression.translate(_TRANSLATION)
    cleaned_expr = _GROUPED_NUMBER.sub(lambda match: match[0].replace(",", ""), cleaned_expr)
    cleaned_expr = _PERCENT.sub(lambda match: f"({match[0][:-1].rstrip()}/100)", cleaned_expr)

    try:
        tree = ast.parse(cleaned_expr, mode="eval")
        with localcontext(_DECIMAL_CONTEXT):
            result = _evaluate(tree, cleaned_expr)
            output = f"计算成功: {expression} = {result:.4f}（保留两位小数: {result:.2f}）"
    except SyntaxError:
        return "计算错误: 算式语法无效"
    except ValueError as error:
        return f"计算错误: {error}"
    except ArithmeticError:
        return "计算错误: 运算结果超出数值范围或无法求得有限实数"

    note = unit_note.strip()
    return output + (f" [单位说明: {note}]" if note else "")


def _financial_value(value: Any, field: str, *, allow_string: bool = False) -> Decimal:
    if type(value) not in (int, float, Decimal) and not (allow_string and isinstance(value, str)):
        raise ValueError(f"{field} 必须是有限数值")
    try:
        number = value if isinstance(value, Decimal) else Decimal(str(value))
    except (ArithmeticError, ValueError):
        raise ValueError(f"{field} 必须是有限数值") from None
    if not number.is_finite():
        raise ValueError(f"{field} 必须是有限数值")
    return number


def compute_financial_metric(metric_type: str, current_value: float, base_value: float) -> str:
    """按财务口径计算同比增长率、占比或差值。"""
    if not isinstance(metric_type, str) or metric_type not in ("yoy_growth", "ratio", "diff"):
        return f"计算错误: 未知财务指标 '{metric_type}'，支持 yoy_growth / ratio / diff"

    try:
        current = _financial_value(current_value, "current_value（本期数值）")
        base = _financial_value(base_value, "base_value（基期数值）")
        with localcontext(_DECIMAL_CONTEXT):
            if metric_type == "diff":
                return f"差值 = {current - base:.2f}"
            if metric_type == "ratio":
                if not base:
                    return "计算错误: 占比计算的分母不能为 0"
                return f"占比 = {current / base * 100:.2f}%"

            if not base:
                return "计算错误: 同比增长率的基期值为 0，无法计算"
            diff = current - base
            rate = diff / base.copy_abs() * 100
            output = f"差额 = {diff:+.2f}，同比增长率 = {rate:+.2f}%（精确值 {rate:+.4f}%）"
            if base < 0:
                output += "（基期为负数，分母取基期值的绝对值）"
            return output
    except ValueError as error:
        return f"计算错误: {error}"
    except ArithmeticError:
        return "计算错误: 财务指标超出数值范围"


def dispatch_tool_call(tool_name: str, arguments: dict[str, Any]) -> str:
    """解包字典或 JSON 对象，校验参数后调用指定工具。"""
    try:
        if isinstance(arguments, str):
            arguments = json.loads(arguments, parse_float=Decimal)
        if not isinstance(arguments, dict):
            return "工具调用错误: 参数必须是字典或 JSON 对象"

        if tool_name == "safe_calculate":
            if not isinstance(arguments.get("expression"), str) or not isinstance(arguments.get("unit_note", ""), str):
                return "工具调用错误: expression 必须是字符串，unit_note 如有提供也必须是字符串"
            return safe_calculate(**arguments)
        if tool_name == "compute_financial_metric":
            if not isinstance(arguments.get("metric_type"), str):
                return "工具调用错误: metric_type 必须是字符串"
            converted = arguments.copy()
            for field in ("current_value", "base_value"):
                converted[field] = _financial_value(arguments.get(field), field, allow_string=True)
            return compute_financial_metric(**converted)
        return f"工具调用错误: 未知工具 '{tool_name}'"
    except json.JSONDecodeError:
        return "工具调用错误: 参数不是有效的 JSON 对象"
    except RecursionError:
        return "工具调用错误: JSON 参数嵌套过深"
    except (ArithmeticError, TypeError, ValueError) as error:
        return f"工具调用错误: {error}"


if __name__ == "__main__":
    arithmetic = safe_calculate("（500 × 3）÷ 2", "元")
    yoy = compute_financial_metric("yoy_growth", 412.09, 375.78)
    zero = safe_calculate("1 / 0")
    blocked = safe_calculate("__import__('os').system('whoami')")
    assert "保留两位小数: 750.00" in arithmetic
    assert "同比增长率 = +9.66%" in yoy
    assert zero == "计算错误: 除数不能为 0"
    assert blocked.startswith("计算错误: ") and "Call" in blocked
    for result in (arithmetic, yoy, zero, blocked):
        print(result)
