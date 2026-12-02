"""Step 09：FastAPI 服务入口（提供 /health、/api/docs、/api/ask、/api/ask/stream 与静态首页）。

对应编码任务卡：docs/deepseek_prompts/step_09_fastapi_and_web.md
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import FileResponse

from src.config import PROJECT_ROOT, settings
from src.schemas import AskRequest, AskResponse

app = FastAPI(
    title="企业多源知识库 AI 助手 API",
    version="0.1.0",
    description="支持保表混合检索、Cross-Encoder 重排、确定性页码引用溯源与 Function Calling 安全计算",
)


@app.get("/health")
def health_check() -> dict[str, object]:
    """容器与服务健康探针接口。"""
    index_ready = (settings.index_dir / "faiss.index").exists()
    return {
        "status": "ok",
        "device": settings.resolve_device(),
        "index_ready": index_ready,
    }


@app.get("/")
def serve_homepage() -> FileResponse:
    """托管单页前端应用 static/index.html。"""
    return FileResponse(PROJECT_ROOT / "static" / "index.html")


@app.get("/api/docs")
def list_knowledge_docs() -> dict[str, list[str]]:
    """列出当前 data/raw_docs 下已放入的 PDF 文档清单。"""
    settings.ensure_dirs()
    docs = sorted(p.name for p in settings.raw_docs_dir.glob("*.pdf"))
    return {"documents": docs}


@app.post("/api/ask", response_model=AskResponse)
def ask_endpoint(request: AskRequest) -> AskResponse:
    """同步 JSON 问答接口（需在 Step 09 接入懒加载单例 RAGService）。"""
    raise NotImplementedError("请使用 docs/deepseek_prompts/step_09_fastapi_and_web.md 指导 DeepSeek 完善")
