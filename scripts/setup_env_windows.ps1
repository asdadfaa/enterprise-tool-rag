# Windows 11 零基础环境一键初始化脚本（国内网络优化版）
# 用法：在 PowerShell 中打开 d:\Antigravity1 目录，执行：
#   powershell -ExecutionPolicy Bypass -File .\scripts\setup_env_windows.ps1

$ErrorActionPreference = "Stop"
Write-Host "=== [1/4] 检查并安装 uv 包管理器 ===" -ForegroundColor Cyan

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "未检测到 uv，正在安装 uv..." -ForegroundColor Yellow
    irm https://astral.sh/uv/install.ps1 | iex
    $env:Path = "$HOME\.local\bin;$env:Path"
} else {
    Write-Host "已检测到 uv: $(uv --version)" -ForegroundColor Green
}

Write-Host "`n=== [2/4] 安装独立 Python 3.11 并创建虚拟环境 ===" -ForegroundColor Cyan
uv python install 3.11
uv venv --python 3.11 --allow-existing

Write-Host "`n=== [3/4] 通过阿里云镜像同步项目依赖 ===" -ForegroundColor Cyan
$env:UV_INDEX_URL = "https://mirrors.aliyun.com/pypi/simple/"
uv sync

# 检测本机是否有 NVIDIA GPU（如你的 RTX 4060 Laptop），若有则提示安装 CUDA 版 PyTorch 加速本地建库与重排
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    Write-Host "`n=== [可选加速] 检测到 NVIDIA 显卡，正在安装 CUDA 12.1 版 PyTorch ===" -ForegroundColor Cyan
    uv pip install torch --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu121
}

Write-Host "`n=== [4/4] 初始化数据目录与 .env 配置文件 ===" -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path "data\raw_docs", "data\index", "data\eval", "models" | Out-Null
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "已自动从 .env.example 生成 .env，请打开 .env 填入你的 DEEPSEEK_API_KEY！" -ForegroundColor Yellow
}

Write-Host "`n环境初始化完成！下一步请运行：uv run python scripts/download_models.py" -ForegroundColor Green
