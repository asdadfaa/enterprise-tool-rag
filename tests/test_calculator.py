import ast
import inspect

import pytest

from src.tools import calculator
from src.tools.calculator import (
    TOOLS_SCHEMA,
    compute_financial_metric,
    dispatch_tool_call,
    safe_calculate,
)


def test_tool_schema_preserves_names_and_parameters():
    assert [tool["type"] for tool in TOOLS_SCHEMA] == ["function", "function"]
    functions = {tool["function"]["name"]: tool["function"]["parameters"] for tool in TOOLS_SCHEMA}
    assert set(functions) == {"safe_calculate", "compute_financial_metric"}
    calculate = functions["safe_calculate"]
    assert calculate["type"] == "object"
    assert {name: spec["type"] for name, spec in calculate["properties"].items()} == {
        "expression": "string",
        "unit_note": "string",
    }
    assert calculate["required"] == ["expression"]
    financial = functions["compute_financial_metric"]
    assert financial["type"] == "object"
    assert {name: spec["type"] for name, spec in financial["properties"].items()} == {
        "metric_type": "string",
        "current_value": "number",
        "base_value": "number",
    }
    assert financial["required"] == ["metric_type", "current_value", "base_value"]
    assert financial["properties"]["metric_type"]["enum"] == ["yoy_growth", "ratio", "diff"]


def test_calculator_uses_ast_parsing_without_dynamic_execution():
    tree = ast.parse(inspect.getsource(calculator))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    assert any(
        isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "ast"
        and call.func.attr == "parse"
        and any(kw.arg == "mode" and ast.literal_eval(kw.value) == "eval" for kw in call.keywords)
        for call in calls
    )
    assert all(
        getattr(call.func, "id", None) not in {"eval", "exec"}
        and getattr(call.func, "attr", None) not in {"eval", "exec"}
        for call in calls
    )


@pytest.mark.parametrize(
    ("expression", "precise", "rounded"),
    [
        ("92,495,528,153.20 - 89,339,856,855.70", "3155671297.5000", "3155671297.50"),
        ("（500 × 3）÷ 2", "750.0000", "750.00"),
        ("（+500 ＊ 3）／ 2 − 10 － 5 ＋ 3", "738.0000", "738.00"),
        ("92,495.52 - 89,339.86", "3155.6600", "3155.66"),
        ("100 * 15%", "15.0000", "15.00"),
        ("15.5% + 4.5%", "0.2000", "0.20"),
        ("10 % 3", "1.0000", "1.00"),
        ("10%3", "1.0000", "1.00"),
        ("10%(3)", "1.0000", "1.00"),
        ("-10 % 3", "2.0000", "2.00"),
        ("10%(-3)", "-2.0000", "-2.00"),
        ("1 % 1e-60", "0.0000", "0.00"),
        ("0.1 + 0.2", "0.3000", "0.30"),
        ("2.675", "2.6750", "2.68"),
        ("2.6749999999999999", "2.6750", "2.67"),
        ("-2.675", "-2.6750", "-2.68"),
        ("4 ** 0.5", "2.0000", "2.00"),
        ("2 ** -10", "0.0010", "0.00"),
        ("1e15", "1000000000000000.0000", "1000000000000000.00"),
    ],
)
def test_safe_calculate_formats_normalized_arithmetic(expression, precise, rounded):
    result = safe_calculate(expression, "  元  ")
    assert result.startswith("计算成功: ")
    assert f"= {precise}（保留两位小数: {rounded}）" in result
    assert result.endswith(" [单位说明: 元]")


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('whoami')",
        "open('README.md').read()",
        "(lambda x: x)(1)",
        "[x for x in range(5)]",
        "().__class__.__bases__",
        "abs(-1)",
        "True + 1",
        "a + 1",
        "[1][0]",
        "[1, 2]",
        "(1, 2)",
        "1,2",
        "1,2,345",
        "1,234,56",
    ],
)
def test_safe_calculate_rejects_non_arithmetic_nodes(expression):
    assert safe_calculate(expression).startswith("计算错误: ")


@pytest.mark.parametrize(
    ("expression", "reason"),
    [
        (None, "字符串"),
        (True, "字符串"),
        ("  ", "空"),
        ("1 +", "语法"),
        ("1" * 501, "500"),
        ("+" * 20 + "1", "深度"),
        ("9**9**9", "指数"),
        ("2**11", "指数"),
        ("2**-11", "指数"),
        ("(10**10)**10", "范围"),
        ("1e15 * 2 / 2", "范围"),
        ("1e999", "范围"),
        ("(-4)**0.5", "复数"),
        ("1 / 0", "除数不能为 0"),
        ("0 / 0", "除数不能为 0"),
        ("1 % 0", "除数不能为 0"),
    ],
)
def test_safe_calculate_returns_readable_errors(expression, reason):
    result = safe_calculate(expression)
    assert result.startswith("计算错误: ")
    assert reason in result


def test_safe_calculate_allows_boundary_length_and_depth():
    assert safe_calculate("(" * 199 + " " * 101 + "1" + ")" * 199).startswith("计算成功: ")
    assert safe_calculate("+" * 18 + "1").startswith("计算成功: ")


def test_financial_yoy_keeps_explicit_sign_and_precision():
    assert compute_financial_metric("yoy_growth", 412.09, 375.78) == (
        "差额 = +36.31，同比增长率 = +9.66%（精确值 +9.6626%）"
    )
    result = compute_financial_metric("yoy_growth", 92_495_528_153.20, 89_339_856_855.70)
    assert result == "差额 = +3155671297.50，同比增长率 = +3.53%（精确值 +3.5322%）"


def test_financial_yoy_explains_negative_base():
    result = compute_financial_metric("yoy_growth", -60, -100)
    assert "差额 = +40.00，同比增长率 = +40.00%" in result
    assert "基期" in result and "绝对值" in result


def test_financial_ratio_and_diff_use_half_up_rounding():
    assert compute_financial_metric("ratio", 2.675, 100) == "占比 = 2.68%"
    assert compute_financial_metric("diff", 0.475, 3.15) == "差值 = -2.68"


@pytest.mark.parametrize("invalid", [True, None, float("nan"), float("inf"), -float("inf"), "2"])
def test_financial_metric_rejects_invalid_inputs_in_either_position(invalid):
    assert compute_financial_metric("diff", invalid, 1).startswith("计算错误: ")
    assert compute_financial_metric("diff", 1, invalid).startswith("计算错误: ")


@pytest.mark.parametrize("metric_type", ["yoy_growth", "ratio"])
def test_financial_metric_requires_a_nonzero_denominator(metric_type):
    result = compute_financial_metric(metric_type, 1, -0.0)
    assert result.startswith("计算错误: ") and "0" in result


def test_financial_metric_reports_unknown_metric_and_choices():
    result = compute_financial_metric("median", 1, 2)
    assert result.startswith("计算错误: ")
    assert "'median'" in result and "yoy_growth / ratio / diff" in result


def test_dispatch_accepts_dict_and_json_arguments():
    assert "= 3.0000" in dispatch_tool_call("safe_calculate", {"expression": "1 + 2"})
    assert "= 3.0000" in dispatch_tool_call("safe_calculate", '{"expression":"1 + 2"}')
    assert dispatch_tool_call(
        "compute_financial_metric", {"metric_type": "diff", "current_value": "924.96", "base_value": 900}
    ) == "差值 = 24.96"
    assert dispatch_tool_call(
        "compute_financial_metric", '{"metric_type":"diff","current_value":0.475,"base_value":"3.15"}'
    ) == "差值 = -2.68"


@pytest.mark.parametrize("arguments", [None, [], "{", "[]", "null", '"expression"', {}])
def test_dispatch_returns_errors_for_invalid_arguments(arguments):
    assert dispatch_tool_call("safe_calculate", arguments).startswith("工具调用错误: ")


@pytest.mark.parametrize("invalid", [True, None, "NaN", "Infinity", "oops"])
def test_dispatch_rejects_invalid_numeric_arguments(invalid):
    args = {"metric_type": "diff", "current_value": invalid, "base_value": 1}
    assert dispatch_tool_call("compute_financial_metric", args).startswith("工具调用错误: ")


def test_dispatch_reports_unknown_tool_and_preserves_calculation_errors():
    assert dispatch_tool_call("missing", {}).startswith("工具调用错误: 未知工具 'missing'")
    assert dispatch_tool_call("safe_calculate", {"expression": "1 / 0"}) == "计算错误: 除数不能为 0"
