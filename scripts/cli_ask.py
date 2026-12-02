"""命令行快速问答与链路调试脚本（串联检索、重排、工具调用与引用溯源打印）。

用法：
    uv run python scripts/cli_ask.py "一线城市出差住宿标准是多少？"
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.rag_service import RAGService
from src.schemas import AskRequest


def main() -> None:
    question = (
        " ".join(sys.argv[1:]).strip()
        if len(sys.argv) > 1
        else input("请输入你的问题：").strip()
    )
    if not question:
        print("问题不能为空。")
        return

    service = RAGService()
    resp = service.ask(AskRequest(question=question))

    print("\n" + "=" * 68)
    print(f"【提问】{resp.question}")
    print("-" * 68)
    if resp.tool_calls:
        print("【触发工具调用】")
        for tc in resp.tool_calls:
            print(f"  - {tc.tool_name}({tc.arguments}) => {tc.result}")
        print("-" * 68)

    print(f"【回答】（拒答状态: {resp.is_refusal}）\n{resp.answer}")
    print("-" * 68)
    if resp.citations:
        print("【权威出处卡片】")
        for cit in resp.citations:
            print(f"  [{cit.ref_id}] 《{cit.doc_name}》 第 {cit.page_num} 页 ({cit.section_path})")
    print(f"【性能与成本】耗时={resp.latency_ms} | 估算花费=¥{resp.cost_rmb:.5f}")
    print("=" * 68)


if __name__ == "__main__":
    main()
