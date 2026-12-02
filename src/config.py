"""全局配置中心：统一管理路径、模型参数、检索超参数与计费单价。

注意：此文件已完整实现，所有子模块统一通过 `from src.config import settings` 读取配置，
严禁在业务代码中硬编码反斜杠路径或 API 密钥。
"""

from __future__ import annotations

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# 项目根目录（自动定位到 d:\Antigravity1 或容器内 /app）
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """基于环境变量与 .env 文件的强类型配置类。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- DeepSeek API ---
    deepseek_api_key: str = Field(default="", description="DeepSeek API 密钥")
    deepseek_base_url: str = Field(default="https://api.deepseek.com")
    deepseek_model: str = Field(default="deepseek-chat")

    # --- 目录与本地模型路径 ---
    raw_docs_dir: Path = Field(default=PROJECT_ROOT / "data" / "raw_docs")
    index_dir: Path = Field(default=PROJECT_ROOT / "data" / "index")
    eval_dir: Path = Field(default=PROJECT_ROOT / "data" / "eval")
    embedding_model_dir: Path = Field(default=PROJECT_ROOT / "models" / "bge-base-zh-v1.5")
    reranker_model_dir: Path = Field(default=PROJECT_ROOT / "models" / "bge-reranker-base")
    device: str = Field(default="auto", description="auto | cuda | cpu")

    # --- 切块与检索重排参数 ---
    bge_query_instruction: str = Field(
        default="为这个句子生成表示以用于检索相关文章：",
        description="BGE 中文检索模型官方查询前缀（仅对问题添加，文档入库不添加）",
    )
    chunk_size: int = Field(default=400, ge=100, le=1500)
    chunk_overlap: int = Field(default=60, ge=0, le=400)
    dense_top_k: int = Field(default=20, ge=1)
    bm25_top_k: int = Field(default=20, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    rerank_candidates: int = Field(default=15, ge=1)
    final_top_k: int = Field(default=5, ge=1)
    rerank_score_threshold: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Sigmoid 归一化后的最低相关性阈值，低于此分数直接拒答",
    )

    # --- 工具调用与计费统计（元 / 百万 Tokens） ---
    max_tool_rounds: int = Field(default=3, ge=1, le=6)
    price_input_cache_miss_per_m: float = Field(default=2.0)
    price_input_cache_hit_per_m: float = Field(default=0.5)
    price_output_per_m: float = Field(default=8.0)

    def resolve_device(self) -> str:
        """自动解析推理设备：若配置为 auto，检测 CUDA 可用性后回退至 cpu。"""
        if self.device.lower() != "auto":
            return self.device.lower()
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def ensure_dirs(self) -> None:
        """确保数据、索引、评测与模型父目录存在。"""
        for directory in (
            self.raw_docs_dir,
            self.index_dir,
            self.eval_dir,
            self.embedding_model_dir.parent,
        ):
            directory.mkdir(parents=True, exist_ok=True)


settings = Settings()
