# 若国内网络拉取 docker.io 较慢，可将下一行替换为：
# FROM m.daocloud.io/docker.io/library/python:3.11-slim
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PYTHONPATH=/app

WORKDIR /app

# 1. 先安装轻量级 CPU 版 PyTorch（避免拉取 2.5GB+ CUDA 依赖包，使镜像保持在 ~1GB 内）
RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -i https://mirrors.aliyun.com/pypi/simple/ \
    "pymupdf>=1.24.10" \
    "pymupdf4llm>=0.0.17" \
    "faiss-cpu>=1.8.0" \
    "rank-bm25>=0.2.2" \
    "jieba>=0.42.1" \
    "sentence-transformers>=3.1.0" \
    "openai>=1.50.0" \
    "fastapi>=0.115.0" \
    "uvicorn[standard]>=0.31.0" \
    "python-multipart>=0.0.12" \
    "pydantic>=2.9.0" \
    "pydantic-settings>=2.5.0" \
    "numpy>=1.26.0,<3.0.0" \
    "tqdm>=4.66.0"

# 2. 拷贝业务源码与静态前端（models 与 data 通过 docker-compose volume 挂载），并切至非 root 运行
RUN useradd --create-home --shell /bin/bash appuser
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser static ./static
COPY --chown=appuser:appuser scripts ./scripts

USER appuser
EXPOSE 8000

# 使用内置 Python 探针做健康检查，无需额外 apt-get 安装 curl
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
