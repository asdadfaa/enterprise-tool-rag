"""通过阿里魔搭社区（ModelScope）国内直连满速下载本地向量模型与重排模型。

用法：
    uv run python scripts/download_models.py

说明：
    本脚本已完整实现，无需修改。它会将：
    - BAAI/bge-base-zh-v1.5 下载至 ./models/bge-base-zh-v1.5 (~400MB)
    - BAAI/bge-reranker-base 下载至 ./models/bge-reranker-base (~1.1GB)
    完全绕开国内直连 HuggingFace 超时问题。
"""

from __future__ import annotations

import sys
from pathlib import Path

# 确保直接运行脚本时能导入 src 包
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings


MODELS_TO_DOWNLOAD = [
    ("BAAI/bge-base-zh-v1.5", settings.embedding_model_dir),
    ("BAAI/bge-reranker-base", settings.reranker_model_dir),
]


def main() -> None:
    try:
        from modelscope.hub.snapshot_download import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "未检测到 modelscope 库，请先运行 `uv sync` 安装项目依赖。"
        ) from exc

    settings.ensure_dirs()
    for repo_id, target_dir in MODELS_TO_DOWNLOAD:
        if (target_dir / "config.json").exists():
            print(f"[跳过] 模型已存在：{target_dir}")
            continue
        print(f"[开始下载] {repo_id} -> {target_dir} ...")
        snapshot_download(
            model_id=repo_id,
            local_dir=str(target_dir),
        )
        print(f"[下载完成] {repo_id} 已就绪！\n")

    print("全部本地检索与重排模型已准备完毕！")


if __name__ == "__main__":
    main()
