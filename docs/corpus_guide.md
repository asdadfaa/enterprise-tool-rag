# 公开知识库语料准备与国内 Windows 环境防坑指南

## 一、推荐 8 份无版权风险的“杭州大厂特色”企业知识库语料清单

为充分体现项目的 **保表解析、双路检索（区分年份/编号）、Function Calling 财务核算** 与 **防幻觉拒答** 四大亮点，建议在 `data/raw_docs/` 下放入以下 8 份公开 PDF（总计约 150~220 页，建库耗时仅需约 30 秒）：

### 1. 财报类（2~3 份，重点选取**杭州知名上市科技企业**，面试官极有亲切感）
前往 **巨潮资讯网（http://www.cninfo.com.cn）** 免费下载 **“半年度报告摘要”或“年度报告摘要”**（摘要版通常 12~25 页，浓缩了全部核心财务报表、研发投入与主营业务数据，不会像 300 页完整年报那样充满冗余审计附注）：
1. `海康威视_2024年半年度报告摘要.pdf`（含营收、归母净利润、研发费用及同比表）
2. `海康威视_2023年半年度报告摘要.pdf`（故意同时放入 2023 与 2024 两份，专门验证你的 BM25+Rerank 能否精准区分年份不串台！）
3. `同花顺_2024年年度报告摘要.pdf`（杭州金融 AI 标杆企业，含各项业务毛利率与现金流表格）

### 2. 企业内部规章制度类（3 份，含补贴标准表格与多级条款）
可用 Word/Markdown 编写或基于高校/上市公司公开管理制度导出为标准多页 PDF：
4. `员工考勤与休假管理制度_2025版.pdf`（规定年假阶梯天数、病假扣薪比例、加班调休有效期限）
5. `员工差旅费报销管理办法_2025版.pdf`（**必含一张 Markdown/PDF 表格**：按“一线城市/省会城市/其他城市 × 普通员工/经理级/总监级”列出住宿每晚限额、市内交通包干补贴、伙食补助，极适合出多步计算题！）
6. `研发信息安全与大模型合规使用规范.pdf`（规定数据分级 S1~S4、禁止上传外网的代码红线、违规处罚等级）

### 3. 产品与技术手册类（2 份）
7. `企业智能办公平台用户操作手册.pdf`（含常见报错码如 `ERR-4012`、`AUTH-105` 排障表，专门凸显 BM25 对精确编号的召回优势）
8. `开放平台API接入白皮书.pdf`（含限流 QPS 梯度表、计费单价与重试规范）

---

## 二、Windows 11 首日必备软件与 Docker 国内镜像源配置

### 1. 安装 Git for Windows
- 下载地址（阿里镜像满速）：https://registry.npmmirror.com/binary.html?path=git-for-windows/
- 安装一路默认 Next 即可，装完重开 PowerShell 输入 `git --version` 验证。

### 2. 一键初始化 Python 3.11 + CUDA 环境
在本项目根目录打开 PowerShell 执行：
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup_env_windows.ps1
```
随后打开 `.env` 文件，填入在 https://platform.deepseek.com 申请的 `DEEPSEEK_API_KEY`。

### 3. 第四周安装 Docker Desktop（配合 WSL2 与国内镜像源）
1. 管理员 PowerShell 执行 `wsl --install`（若尚未开启 WSL2，按提示重启一次电脑）。
2. 安装 Docker Desktop for Windows，打开右上角齿轮 `Settings -> Docker Engine`，在 JSON 中加入国内镜像源加速并点击 `Apply & restart`：
```json
{
  "registry-mirrors": [
    "https://docker.m.daocloud.io",
    "https://dockerproxy.net"
  ]
}
```
3. 若拉取基础镜像偶发缓慢，可直接将根目录 `Dockerfile` 第一行改为：
   `FROM m.daocloud.io/docker.io/library/python:3.11-slim`
