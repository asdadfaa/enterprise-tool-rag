import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from time import sleep
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic_settings import DotEnvSettingsSource

# src.config builds its settings at import time. Keep the real .env unread.
with patch.object(DotEnvSettingsSource, "_read_env_files", return_value={}):
    from src.api import main
    from src.config import Settings

from src.schemas import AskRequest, AskResponse


QUESTION = "差旅报销标准是什么？"
OVERRIDE = {"use_hybrid": False, "use_rerank": False, "use_tools": True, "top_k": 3}
PRIVATE_MARKER = "synthetic-private-error-marker"


@pytest.fixture(autouse=True)
def service_factory(monkeypatch):
    monkeypatch.delenv("API_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("API_RATE_LIMIT_PER_MIN", raising=False)
    factory = Mock(side_effect=AssertionError("Unexpected RAG service construction"))
    monkeypatch.setattr(main, "RAGService", factory)
    main.reset_rag_service()
    main.reset_api_guards()
    yield factory
    main.reset_rag_service()
    main.reset_api_guards()


@pytest.fixture
def client():
    with TestClient(main.app) as test_client:
        yield test_client


@pytest.fixture
def local_settings(tmp_path, monkeypatch):
    config = Settings(
        _env_file=None,
        device="cpu",
        raw_docs_dir=tmp_path / "raw_docs",
        index_dir=tmp_path / "index",
        eval_dir=tmp_path / "eval",
        embedding_model_dir=tmp_path / "models" / "embedding",
    )
    monkeypatch.setattr(main, "settings", config)
    return config


@pytest.fixture
def fake_service(service_factory):
    service = Mock(spec=["ask", "ask_stream"])
    service.ask.return_value = AskResponse(question=QUESTION, answer="住宿上限为 500 元。")
    service.ask_stream.side_effect = lambda request: iter(['data: {"type": "done"}\n\n'])
    service_factory.side_effect = None
    service_factory.return_value = service
    return service


@pytest.mark.parametrize("index_ready", [False, True])
def test_health_reports_index_readiness_without_initializing_service(
    client, local_settings, service_factory, index_ready
):
    if index_ready:
        local_settings.index_dir.mkdir()
        (local_settings.index_dir / "faiss.index").touch()

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "device": "cpu", "index_ready": index_ready}
    service_factory.assert_not_called()


def test_docs_creates_directories_and_returns_sorted_pdfs(client, local_settings):
    assert not local_settings.raw_docs_dir.exists()
    empty = client.get("/api/docs")
    assert empty.status_code == 200
    assert empty.json() == {"documents": []}
    for filename in ("2024年报.pdf", "README.txt", "2023年报.pdf"):
        (local_settings.raw_docs_dir / filename).touch()

    response = client.get("/api/docs")

    assert response.status_code == 200
    assert response.json() == {"documents": ["2023年报.pdf", "2024年报.pdf"]}


def test_homepage_and_static_mount(client):
    homepage = client.get("/")
    static_page = client.get("/static/index.html")

    assert homepage.status_code == static_page.status_code == 200
    assert homepage.headers["content-type"] == "text/html; charset=utf-8"
    assert b"<html" in homepage.content.lower()
    assert static_page.content == homepage.content


def test_missing_homepage_returns_404(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "PROJECT_ROOT", tmp_path)

    with TestClient(main.app, raise_server_exceptions=False) as client:
        response = client.get("/")

    assert response.status_code == 404


def test_concurrent_first_calls_share_one_service_instance(service_factory):
    workers = 8
    start = Barrier(workers, timeout=5)

    def construct_service():
        sleep(0.05)  # Let other callers reach initialization before this one finishes.
        return object()

    def get_service(_):
        start.wait()
        return main.get_rag_service()

    service_factory.side_effect = construct_service
    service_factory.assert_not_called()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        services = list(executor.map(get_service, range(workers)))

    service_factory.assert_called_once_with()
    assert all(service is services[0] for service in services)


@pytest.mark.parametrize("path", ["/api/ask", "/api/ask/stream"], ids=["json", "sse"])
@pytest.mark.parametrize(
    ("error_type", "detail"),
    [
        (
            FileNotFoundError,
            "知识库索引尚未构建或本地模型缺失，请先运行 scripts/download_models.py 与 scripts/build_index.py",
        ),
        (ValueError, "服务尚未完成初始化配置，请检查 .env 中的 DEEPSEEK_API_KEY 或重建知识库索引。"),
    ],
    ids=["missing-files", "invalid-config"],
)
def test_initialization_failure_returns_503_and_next_request_can_retry(
    client, fake_service, service_factory, path, error_type, detail
):
    service_factory.side_effect = error_type(PRIVATE_MARKER)

    response = client.post(path, json={"question": QUESTION})

    assert response.status_code == 503
    assert response.json() == {"detail": detail}
    service_factory.assert_called_once_with()

    service_factory.side_effect = None
    retry = client.post(path, json={"question": QUESTION})

    assert retry.status_code == 200
    assert main.get_rag_service() is fake_service
    assert service_factory.call_count == 2


def test_ask_returns_response_and_passes_override(client, fake_service):
    response = client.post("/api/ask", json={"question": QUESTION, "override": OVERRIDE})

    assert response.status_code == 200
    assert response.json() == fake_service.ask.return_value.model_dump()
    fake_service.ask.assert_called_once_with(AskRequest(question=QUESTION, override=OVERRIDE))


@pytest.mark.parametrize("path", ["/api/ask", "/api/ask/stream"])
def test_ask_is_open_by_default(client, fake_service, path):
    assert client.post(path, json={"question": QUESTION}).status_code == 200


@pytest.mark.parametrize("path", ["/api/ask", "/api/ask/stream"])
@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}, {"X-API-Key": "wrong"}])
def test_requires_access_token_before_initializing_rag(client, service_factory, monkeypatch, path, headers):
    monkeypatch.setenv("API_ACCESS_TOKEN", " test-token ")
    assert client.post(path, json={"question": QUESTION}, headers=headers).status_code == 401
    service_factory.assert_not_called()


@pytest.mark.parametrize("path", ["/api/ask", "/api/ask/stream"])
@pytest.mark.parametrize("headers", [{"Authorization": "Bearer test-token"}, {"X-API-Key": "test-token"}])
def test_accepts_either_access_token_header(client, fake_service, monkeypatch, path, headers):
    monkeypatch.setenv("API_ACCESS_TOKEN", " test-token ")
    assert client.post(path, json={"question": QUESTION}, headers=headers).status_code == 200


def test_rate_limit_shares_window_across_routes_and_keeps_public_routes_open(
    client, fake_service, local_settings, monkeypatch
):
    monkeypatch.setenv("API_RATE_LIMIT_PER_MIN", "2")
    monkeypatch.setenv("API_ACCESS_TOKEN", "test-token")
    clock = Mock(return_value=100.0)
    monkeypatch.setattr(main, "time", SimpleNamespace(monotonic=clock))
    headers = {"X-API-Key": "test-token"}

    assert client.post("/api/ask", json={"question": QUESTION}).status_code == 401
    assert client.post("/api/ask", json={"question": QUESTION}, headers=headers).status_code == 200
    clock.return_value = 120.0
    assert client.post("/api/ask/stream", json={"question": QUESTION}, headers=headers).status_code == 200
    limited = client.post("/api/ask", json={"question": QUESTION}, headers=headers)
    assert limited.status_code == 429
    assert limited.headers["Retry-After"] == "40"
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200
    with TestClient(main.app, client=("another-client", 12345)) as other_client:
        assert other_client.post("/api/ask", json={"question": QUESTION}, headers=headers).status_code == 200
    clock.return_value = 160.0
    assert client.post("/api/ask/stream", json={"question": QUESTION}, headers=headers).status_code == 200


def test_non_positive_rate_limit_disables_guard(client, fake_service, monkeypatch):
    monkeypatch.setenv("API_RATE_LIMIT_PER_MIN", "0")
    for _ in range(31):
        assert client.post("/api/ask", json={"question": QUESTION}).status_code == 200


@pytest.mark.parametrize("question", ["", "问" * 1001], ids=["empty", "too-long"])
def test_ask_rejects_invalid_question(client, fake_service, question):
    response = client.post("/api/ask", json={"question": question})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "question"]
    fake_service.ask.assert_not_called()


def test_ask_returns_generic_500_for_runtime_error(client, fake_service):
    fake_service.ask.side_effect = RuntimeError(PRIVATE_MARKER)

    response = client.post("/api/ask", json={"question": QUESTION})

    assert response.status_code == 500
    assert response.json() == {"detail": "问答处理失败，请稍后重试。"}


def test_ask_stream_preserves_sse_headers_frames_and_override(client, fake_service):
    frames = [
        'data: {"type": "retrieval", "chunks": []}\n\n',
        'data: {"type": "tool", "record": {"result": "500"}}\n\n',
        'data: {"type": "token", "delta": "住宿上限为 500 元。"}\n\n',
        'data: {"type": "done", "response": {"answer": "住宿上限为 500 元。"}}\n\n',
    ]
    fake_service.ask_stream.side_effect = lambda request: iter(frames)

    with client.stream("POST", "/api/ask/stream", json={"question": QUESTION, "override": OVERRIDE}) as response:
        assert response.status_code == 200
        assert response.headers["content-type"] == "text/event-stream; charset=utf-8"
        assert response.headers["cache-control"] == "no-cache"
        assert response.headers["x-accel-buffering"] == "no"
        assert response.read() == "".join(frames).encode("utf-8")

    fake_service.ask_stream.assert_called_once_with(AskRequest(question=QUESTION, override=OVERRIDE))


def test_ask_stream_sends_error_frame_after_partial_response(client, fake_service):
    retrieval_frame = 'data: {"type": "retrieval", "chunks": []}\n\n'

    def interrupted_stream(request):
        yield retrieval_frame
        raise TimeoutError(PRIVATE_MARKER)

    fake_service.ask_stream.side_effect = interrupted_stream

    response = client.post("/api/ask/stream", json={"question": QUESTION})

    assert response.status_code == 200
    assert response.text.startswith(retrieval_frame)
    error_frame = response.text.removeprefix(retrieval_frame)
    assert error_frame.startswith("data: ") and error_frame.endswith("\n\n")
    assert json.loads(error_frame[6:]) == {"type": "error", "message": "流式生成中断，请稍后重试。"}
    assert PRIVATE_MARKER not in response.text
    assert "Traceback" not in response.text
