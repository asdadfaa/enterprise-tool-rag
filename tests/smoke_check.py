"""工程骨架与数据契约连通性冒烟测试脚本。

用法（运行完 scripts/setup_env_windows.ps1 后执行）：
    uv run python tests/smoke_check.py
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    print("1. 正在校验全局配置与目录创建...")
    from src.config import settings

    settings.ensure_dirs()
    assert settings.raw_docs_dir.exists()
    assert settings.index_dir.exists()
    assert settings.eval_dir.exists()
    print(f"   [OK] 根目录: {PROJECT_ROOT} | 推理设备自动探测: {settings.resolve_device()}")

    print("2. 正在校验冻结 Pydantic 契约与黄金测试集样板...")
    from src.schemas import AskRequest, AskResponse, DocumentChunk, EvalSample

    sample_file = settings.eval_dir / "golden_sample_4.jsonl"
    assert sample_file.exists(), "缺少 golden_sample_4.jsonl"
    samples = [
        EvalSample.model_validate_json(line)
        for line in sample_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(samples) == 4
    categories = {s.category for s in samples}
    assert categories == {"single_hop", "numerical_calc", "multi_hop", "unanswerable"}
    print("   [OK] 四维评测样板题 JSONL 契约验证通过！")

    print("3. 正在校验五层架构模块与函数接口可导入性...")
    modules_to_check = [
        "src.ingestion.pdf_parser",
        "src.ingestion.chunker",
        "src.ingestion.indexer",
        "src.retrieval.hybrid_retriever",
        "src.retrieval.reranker",
        "src.tools.calculator",
        "src.generation.citation_parser",
        "src.generation.rag_service",
        "src.api.main",
        "src.eval.evaluator",
    ]
    for mod_name in modules_to_check:
        importlib.import_module(mod_name)
    print(f"   [OK] 全部 {len(modules_to_check)} 个核心业务模块导入无语法与循环依赖错误！")

    # 简单验证预置请求/响应模型构造
    req = AskRequest(question="测试问题")
    resp = AskResponse(question=req.question, answer="测试回答[[1]]", is_refusal=False)
    assert resp.question == "测试问题"
    print("\n全部工程骨架冒烟检查通过！现在可以按 docs/deepseek_prompts/README.md 逐步推进。")


if __name__ == "__main__":
    main()
