# 企业多源知识库 AI 助手（Enterprise Agentic RAG）

面向企业规章制度、产品手册与财务报告场景构建的检索增强生成（RAG）问答系统。核心聚焦 **PDF 保表解析、双路混合检索与重排、确定性页码引用溯源、Function Calling 安全数值核算、100 题四维消融评测** 与 **Docker 一键交付**。

## 核心架构与亮点

1. **数据层（保表与章节感知切块）**：基于 `pymupdf4llm` 提取 PDF 结构化 Markdown，自动清洗跨页重复页眉页脚；保护财务/制度表格完整性（超长表自动复制表头行）并向每个切片注入章节层级面包屑。
2. **检索层（双路 RRF 召回 + 交叉编码重排）**：结合 `BAAI/bge-base-zh-v1.5`（FAISS 稠密检索）与 `jieba + BM25`（稀疏精确词项匹配），经倒数秩融合（RRF）后由 `BAAI/bge-reranker-base` 交叉编码精排，并基于 Sigmoid 置信度阈值拦截无依据提问。
3. **生成与工具层（防幻觉溯源 + AST 安全计算）**：采用 `<source id>` 编号锚定协议，由后端确定性回填真实文档名与页码；针对同比增幅、占比、差旅报销汇总等数值问题，通过 `DeepSeek Function Calling` 调度基于 `AST` 语法树白名单的安全计算工具，杜绝心算失真。
4. **服务层（FastAPI + 单页流式 Web）**：提供 `/api/ask`（同步 JSON）与 `/api/ask/stream`（SSE 流式输出），单文件前端支持流式渲染、点击角标展开原文页码卡片及检索/工具耗时与成本可视化。
5. **评测层（100 题黄金测试集 + 3 轮消融报告）**：涵盖单跳事实、财务计算、跨段综合与诱导拒答四大题型，量化跟踪 `Recall@5`、答案正确率、引用准确率、幻觉率、`P95` 延迟与单次问答成本。

## 目录结构

```text
├── data/
│   ├── raw_docs/               # 原始企业 PDF 文档（财报/制度/手册）
│   ├── index/                  # 构建生成的 FAISS 索引、BM25 与 chunks.jsonl
│   └── eval/                   # 100 题黄金评测集与评测输出明细
├── models/                     # ModelScope 下载的本地向量与 Reranker 模型
├── src/
│   ├── config.py               # 全局配置中心（支持 .env 覆盖）
│   ├── schemas.py              # 全链路冻结 Pydantic 数据契约
│   ├── ingestion/              # PDF 解析清洗、保表切块、索引构建
│   ├── retrieval/              # 双路 RRF 召回、Cross-Encoder 重排
│   ├── tools/                  # AST 安全算术与财务指标计算工具
│   ├── generation/             # 编号引用解析器、RAG + Tool 编排服务
│   ├── api/                    # FastAPI 接口与静态页面托管
│   └── eval/                   # 六维指标评测与消融实验引擎
├── static/
│   └── index.html              # 零构建依赖的流式问答与溯源调试单页应用
├── scripts/
│   ├── setup_env_windows.ps1   # Windows 零基础一键安装 uv 与初始化脚本
│   ├── download_models.py      # 国内魔搭社区（ModelScope）模型满速下载脚本
│   ├── build_index.py          # 离线解析切块与建库 CLI 入口
│   └── cli_ask.py              # 命令行快速问答调试入口
├── docs/
│   ├── corpus_guide.md         # 推荐公开语料清单与首日环境操作指南
│   ├── eval_report_template.md # 三轮消融评测报告模板
│   └── deepseek_prompts/       # Step 01 ~ Step 10 模块化 DeepSeek 编码任务卡
└── tests/
    └── smoke_check.py          # 工程骨架与契约连通性冒烟检查
```

## 快速上手（Windows 11 + 国内网络）

```powershell
# 1. 一键安装 uv 并创建 Python 3.11 虚拟环境（首次运行）
powershell -ExecutionPolicy Bypass -File .\scripts\setup_env_windows.ps1

# 2. 复制环境变量模板并填入你的 DeepSeek API Key
Copy-Item .env.example .env

# 3. 通过阿里魔搭社区（ModelScope）满速下载本地向量与重排模型
uv run python scripts/download_models.py

# 4. 将 PDF 文档放入 data/raw_docs/ 后构建混合索引
uv run python scripts/build_index.py

# 5. 启动本地 Web 服务（访问 http://localhost:8000 或 http://localhost:8000/docs）
uv run uvicorn src.api.main:app --reload --port 8000
```

## Docker 一键部署

```powershell
# 宿主机完成模型下载与索引构建后，一键拉起轻量化容器
docker compose up --build -d
```
