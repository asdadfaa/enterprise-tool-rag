"""Step 09：FastAPI 服务入口（提供 /health、/api/docs、/api/ask、/api/ask/stream 与静态首页）。

对应编码任务卡：docs/deepseek_prompts/step_09_fastapi_and_web.md
"""

from __future__ import annotations

import hmac
import json
import os
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Iterator
from math import ceil

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.config import PROJECT_ROOT, settings
from src.generation.rag_service import RAGService
from src.schemas import AskRequest, AskResponse

app = FastAPI(
    title="企业多源知识库 AI 助手 API",
    version="0.1.0",
    description="支持保表混合检索、Cross-Encoder 重排、确定性页码引用溯源与 Function Calling 安全计算",
)

static_dir = PROJECT_ROOT / "static"
if static_dir.is_dir():
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

_rag_service: RAGService | None = None
_service_lock = threading.Lock()
_rate_lock = threading.Lock()
_request_times: OrderedDict[str, deque[float]] = OrderedDict()


def require_access_token(request: Request) -> None:
    token = os.getenv("API_ACCESS_TOKEN", "").strip()
    if not token:
        return
    expected = token.encode("utf-8")
    scheme, _, bearer = request.headers.get("Authorization", "").partition(" ")
    api_key = request.headers.get("X-API-Key", "")
    if (scheme.lower() == "bearer" and hmac.compare_digest(bearer.encode("utf-8"), expected)) or (
        hmac.compare_digest(api_key.encode("utf-8"), expected)
    ):
        return
    raise HTTPException(status_code=401, detail="访问口令缺失或无效。", headers={"WWW-Authenticate": "Bearer"})


def enforce_rate_limit(request: Request, _: None = Depends(require_access_token)) -> None:
    try:
        limit = int(os.getenv("API_RATE_LIMIT_PER_MIN", "30"))
    except ValueError:
        limit = 30
    if limit <= 0:
        return
    ip = request.client.host if request.client else ""
    with _rate_lock:
        now = time.monotonic()
        cutoff = now - 60
        # 按最近一次放行时间排列，清理整条窗口均已过期的客户端。
        while _request_times and next(iter(_request_times.values()))[-1] <= cutoff:
            _request_times.popitem(last=False)
        timestamps = _request_times.setdefault(ip, deque())
        while timestamps and timestamps[0] <= cutoff:
            timestamps.popleft()
        if len(timestamps) >= limit:
            retry_after = ceil(timestamps[len(timestamps) - limit] + 60 - now)
            raise HTTPException(
                status_code=429, detail="请求过于频繁，请稍后重试。", headers={"Retry-After": str(retry_after)}
            )
        timestamps.append(now)
        _request_times.move_to_end(ip)


def reset_api_guards() -> None:
    """清除限流窗口，便于测试隔离。"""
    with _rate_lock:
        _request_times.clear()


def get_rag_service() -> RAGService:
    """在首次问答请求时初始化服务，后续请求复用实例。"""
    global _rag_service

    service = _rag_service
    if service is not None:
        return service

    with _service_lock:
        if _rag_service is None:
            try:
                _rag_service = RAGService()
            except FileNotFoundError:
                raise HTTPException(
                    status_code=503,
                    detail="知识库索引尚未构建或本地模型缺失，请先运行 scripts/download_models.py 与 scripts/build_index.py",
                ) from None
            except ValueError:
                raise HTTPException(
                    status_code=503,
                    detail="服务尚未完成初始化配置，请检查 .env 中的 DEEPSEEK_API_KEY 或重建知识库索引。",
                ) from None
        return _rag_service


def reset_rag_service() -> None:
    """清除缓存的服务实例，便于测试隔离。"""
    global _rag_service

    with _service_lock:
        _rag_service = None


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
    index_path = PROJECT_ROOT / "static" / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="首页文件不存在。")
    return FileResponse(index_path, media_type="text/html; charset=utf-8")


@app.get("/api/docs")
def list_knowledge_docs() -> dict[str, list[str]]:
    """列出当前 data/raw_docs 下已放入的 PDF 文档清单。"""
    settings.ensure_dirs()
    docs = sorted(p.name for p in settings.raw_docs_dir.glob("*.pdf"))
    return {"documents": docs}


@app.post("/api/ask", response_model=AskResponse, dependencies=[Depends(enforce_rate_limit)])
def ask_endpoint(request: AskRequest, service: RAGService = Depends(get_rag_service)) -> AskResponse:
    """返回完整的 JSON 问答结果。"""
    try:
        return service.ask(request)
    except Exception:
        raise HTTPException(status_code=500, detail="问答处理失败，请稍后重试。") from None


def _safe_sse_stream(service: RAGService, request: AskRequest) -> Iterator[str]:
    try:
        yield from service.ask_stream(request)
    except Exception:
        error = {"type": "error", "message": "流式生成中断，请稍后重试。"}
        yield f"data: {json.dumps(error, ensure_ascii=False)}\n\n"


@app.post("/api/ask/stream", dependencies=[Depends(enforce_rate_limit)])
def ask_stream_endpoint(
    request: AskRequest, service: RAGService = Depends(get_rag_service)
) -> StreamingResponse:
    """逐帧返回 SSE 事件。"""
    return StreamingResponse(
        _safe_sse_stream(service, request),
        media_type="text/event-stream; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
