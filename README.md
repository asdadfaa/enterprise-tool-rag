# 企业多源知识库 AI 助手（Enterprise Agentic RAG）

面向企业规章制度与上市公司财报摘要场景构建的检索增强生成（RAG）问答系统。核心聚焦 **PDF 保表解析、原子清单索引、双路混合检索与交叉编码重排、确定性页码引用溯源、Function Calling AST 安全数值核算、带限流/鉴权的 SSE 流式工作台** 与 **40 题四阶段独立归因消融评测**。

## 四阶段消融实验核心数据（Golden-40 实测 · V1.1）

基于本机真实入库的 3 份企业 PDF（海康威视 2023/2024 年报摘要 + 2025 版差旅报销制度，共 17 页、77 个结构化切片）与 `deepseek-chat` 实测，四组实验共用同一份带 SHA-256 清单校验的 77 切片索引，完整分析见 [docs/eval_report.md](docs/eval_report.md)：

| 实验组 | 配置说明 | Recall@5 ↑ | 整体正确率 ↑ | 数值题正确率 ↑ | 引用准确率 ↑ | 幻觉率 ↓ | Judge未判定 | P95 延迟 | 单次均价 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v0.1_baseline_dense`** | 纯 FAISS 向量检索 Top-5 | 97.66% | 92.50% | 90.00% | 90.00% | 0.00% | 0 | 1.37s | ¥0.003533 |
| **`v0.15_hybrid_no_rerank`** | **BM25+FAISS RRF**（独立验证混合召回） | 97.66% | 95.00% | 90.00% | 93.75% | 0.00% | 0 | **1.15s** | **¥0.003004** |
| **`v0.2_hybrid_rerank`** | BM25+FAISS RRF + **Reranker（阈值 0.25）** | **99.22%** | 92.50% | 90.00% | 89.84% | 0.00% | 0 | 3.40s | ¥0.003084 |
| **`v0.3_full_agentic_rag`** | 同 v0.2 + **AST 安全计算器** | **99.22%** | **96.25%** | **100.00%** | **95.83%** | 0.00% | 0 | 4.10s | ¥0.004827 |

> 核心收益：拆出 `v0.15` 独立验证了 BM25+RRF 的低延迟增益（`+2.50 pp` 正确率、P95 仅 `1.15s`）与 Reranker 的 `Recall@5` 跃升（`99.22%`）及 4/4 域外题零成本拦截；挂载 AST 安全计算器并加固分项明细约束后，数值题正确率达 **`100.00%`**、整体正确率 **`96.25%`**（38/40 满分）、引用准确率 **`95.83%`**、幻觉率 **`0.00%`**；全链路 **293 项**离线单测通过。

## 核心架构与亮点

1. **数据层（保表与章节感知切块）**：基于 `pymupdf4llm` 提取 PDF 结构化 Markdown，自动清洗跨页重复页眉页脚；保护财务/制度表格完整性（超长表自动复制表头行）并向每个切片注入章节层级面包屑。
2. **检索层（原子清单索引 + 双路 RRF 召回 + 交叉编码重排）**：`IndexBuilder` 通过临时文件 `os.replace` 原子发布并写入 `index_manifest.json`（三文件 SHA-256 摘要校验，防重建中断静默错版）；结合 `BAAI/bge-base-zh-v1.5`（FAISS 稠密检索）与 `jieba + BM25`（稀疏精确词项匹配），经倒数秩融合（RRF）后由 `BAAI/bge-reranker-base` 交叉编码精排，并基于 Sigmoid 置信度阈值拦截无依据提问。
3. **生成与工具层（防幻觉溯源 + AST 安全计算）**：采用 `<source id>` 编号锚定协议（提示词中仅给每个证据切片分配整数编号，要求模型只输出 `[[1]]` 这类角标，再由后端确定性回填真实文档名与页码，杜绝编造出处）；针对同比增幅、占比、差旅报销汇总等数值问题，通过 `DeepSeek Function Calling` 调度基于 `AST` 语法树白名单与 `Decimal` 精度的安全计算工具，杜绝心算失真。
4. **服务层（FastAPI + 轻量安全护栏 + 零构建流式 Web UI）**：提供 `/api/ask`（同步 JSON）与 `/api/ask/stream`（SSE 流式输出），内置按 IP 内存滑动窗口限流（`API_RATE_LIMIT_PER_MIN`，默认 30 次/分）与可选访问口令鉴权（`API_ACCESS_TOKEN`，支持 `Bearer` / `X-API-Key`）；前端支持 `V1/V2/V3` 实时消融切换、点击角标渲染完整财务 Markdown 原文表格与耗时/成本可视化。
5. **评测层（40 题黄金测试集 + 四阶段消融引擎）**：涵盖单跳事实、财务/报销计算、跨年综合与诱导拒答四大题型，断点续跑绑定 `数据集 + 索引切片 + 实验配置` SHA-256 指纹（防改题/换索引静默复用旧分，支持 `--no-resume`），量化跟踪 `Recall@5`、整体正确率、数值题正确率、引用准确率、幻觉率（`Judge未判定` 独立列账不稀释分母）、`P95` 延迟与单次成本。

## 目录结构

```text
├── data/
│   ├── raw_docs/               # 内置 3 份评测用 PDF（海康 2023/2024 年报摘要 + 合成差旅制度）
│   ├── index/                  # 构建生成的 FAISS 索引、BM25 与 chunks.jsonl
│   └── eval/                   # 40 题黄金评测集（golden_v1.jsonl）与消融输出明细
├── models/                     # ModelScope 下载的本地向量与 Reranker 模型
├── src/
│   ├── config.py               # 全局配置中心（支持 .env 覆盖）
│   ├── schemas.py              # 全链路统一 Pydantic 数据契约（各层接口协议）
│   ├── ingestion/              # PDF 解析清洗、保表切块、索引构建
│   ├── retrieval/              # 双路 RRF 召回、Cross-Encoder 重排
│   ├── tools/                  # AST 安全算术与财务指标计算工具
│   ├── generation/             # 编号引用解析器、RAG + Tool 编排服务
│   ├── api/                    # FastAPI 接口与静态页面托管
│   └── eval/                   # 六维指标评测与消融实验引擎
├── static/
│   ├── index.html              # 零构建依赖的流式问答与溯源调试单页应用
│   ├── app.css                 # 页面布局与财务证据表样式
│   ├── tokens.css              # 设计变量（色板/字号/间距）
│   └── base.css                # 基础排版与重置样式
├── scripts/
│   ├── setup_env_windows.ps1   # Windows 零基础一键安装 uv 与初始化脚本
│   ├── download_models.py      # 国内魔搭社区（ModelScope）模型满速下载脚本
│   ├── build_index.py          # 离线解析切块与建库 CLI 入口
│   ├── cli_ask.py              # 命令行快速问答调试入口
│   └── draft_eval_questions.py # 基于 chunks.jsonl 抽样起草评测题初稿脚本
├── docs/
│   ├── corpus_guide.md         # 推荐公开语料清单与首日环境操作指南
│   ├── eval_report.md          # 40 题真实三轮消融评测报告与 Bad Case 归因
│   ├── eval_report_template.md # 评测报告通用模板
│   └── deepseek_prompts/       # Step 01 ~ Step 10 模块化编码任务卡
└── tests/
    ├── smoke_check.py          # 工程骨架与契约连通性冒烟检查
    └── test_*.py               # 覆盖全链路的 293 项离线单元与 API 测试
```

## 快速上手（Windows 11 + 国内网络）

> 仓库已在 `data/raw_docs/` 内置 3 份总计约 1.1 MB 的基准 PDF（含公开年报摘要与合成差旅制度），克隆后即可直接复现建库与 Golden-40 评测；如需替换为自有文档，请参考 [docs/corpus_guide.md](docs/corpus_guide.md)。macOS / Linux 用户安装 `uv` 后直接运行 `uv sync` 替代第 1 步即可。

```powershell
# 1. 一键安装 uv 并创建 Python 3.11 虚拟环境（首次运行后若提示找不到 uv，请重开终端刷新 PATH）
powershell -ExecutionPolicy Bypass -File .\scripts\setup_env_windows.ps1

# 2. 复制环境变量模板并填入 DEEPSEEK_API_KEY（仅第 5/7 步在线问答与消融需要，第 3/4/6 步纯离线零费用）
Copy-Item .env.example .env

# 3. [离线] 通过魔搭社区（ModelScope）下载本地向量与重排模型（两个 BGE 模型合计约 1.5 GB）
uv run python scripts/download_models.py

# 4. [离线] 解析 data/raw_docs/ 中的 PDF 并构建 FAISS + BM25 混合索引
uv run python scripts/build_index.py

# 5. [在线] 启动本地 Web 服务（访问 http://localhost:8000 或 http://localhost:8000/docs）
uv run uvicorn src.api.main:app --reload --port 8000

# 6. [离线] 运行全量单元测试（293 项，零 API 费用、零本地模型加载）
uv run pytest -v

# 7. [在线] 全新复现 40 题四阶段消融实验（输出至独立目录避免命中仓库历史断点，也可加 --no-resume 强制重跑；160 次问答成本约 ¥0.58）
uv run python -m src.eval.evaluator --dataset data/eval/golden_v1.jsonl --output-dir data/eval/repro
```
