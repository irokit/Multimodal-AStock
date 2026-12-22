# StockPulse

StockPulse 是一个前后端分离的股票与全球市场看板。前端使用 React、TypeScript、Vite 和 TradingView Lightweight Charts，采用主图与右侧自选栏布局，并提供浅色、暗色主题切换。FastAPI 后端提供股票搜索、报价和历史 K 线接口，A 股行情通过新浪财经接口获取，AkShare 用于历史行情解析。

## 功能

- 顶栏胶囊搜索支持代码/名称联想和 `Ctrl+K` / `⌘K` 快捷键。
- 主区展示市场价格、涨跌幅、面积图或 K 线、OHLC、成交量和阶段选择。
- 右栏展示指数/自选标的及大宗商品行。
- 下方三栏展示市场资金流、全球指数微图、债券收益率和摘要。
- 浅色为默认主题。主题切换后页面和 Lightweight Charts 画布同步更新，并保存在浏览器 `localStorage`。首次访问遵循系统主题偏好。
- 响应式布局支持桌面和手机屏幕。
- FastAPI 自动提供 OpenAPI 页面，行情接口需要访问外部数据源。

## 技术栈

| 部分 | 技术 |
|---|---|
| 前端 | React 19、TypeScript、Vite、Lightweight Charts 5 |
| 后端 | Python 3.10+、FastAPI、Pydantic 2、Uvicorn |
| 行情数据 | 新浪财经，AkShare 历史 K 线接口 |
| 部署 | 可部署至自有服务器 |

## 目录结构

```text
.
├── frontend/
│   ├── src/App.tsx                      # 看板、搜索和行情交互
│   ├── src/components/MainChart.tsx     # 主题联动主图与 OHLCV 读数
│   ├── src/components/Sparkline.tsx     # 底部指标微图
│   ├── src/context/ThemeContext.tsx     # 主题与 localStorage
│   └── src/styles/tokens.css            # Light / Dark 设计令牌
├── backend/
│   ├── app/main.py                      # FastAPI、CORS 与路由
│   ├── app/models.py                    # Pydantic 响应模型
│   ├── app/market_data.py               # A 股行情适配器
│   ├── app/stock_intel.py               # 场外信息主流程：清洗、去重与入库
│   ├── app/search_api.py                # 博查 Web Search 适配器
│   └── app/scheduler.py                 # 定时抓取调度
├── kit_control/                         # Report 5：KiT 市场上下文内生控制（本项目自有代码）
│   ├── paths.py                         # 统一的目录解析（可用环境变量覆盖）
│   ├── model/context_adapter.py         # 上下文适配器（位置 A：AdaLN）
│   ├── model/control_signal.py          # 五通道控制表 U[Lh,5] 与 CFG 权重
│   ├── model/event_control.py           # 位置 B 逐 K 线事件嵌入 / 位置 C 引导速度
│   ├── context_sampler.py               # 带 ODE 引导的采样器
│   ├── context_sources/                 # macro / industry / policy / sentiment 取数与 PIT 查询
│   ├── train_context_adapter.py         # 适配器训练入口
│   ├── backtest_context.py              # 样本外配对回测
│   └── tests/                           # 单元测试（21 项）
├── third_party/KiT/                     # KiT 源码（git submodule，固定提交）
├── kit_runtime/                         # 权重/行情/上下文/结果（不入库，可一键重建）
├── scripts/fetch_kit_assets.sh           # 从 HuggingFace 下载权重与 demo 行情
├── Docs/api-contract.md                 # API 契约
└── README.md
```

## 环境要求

- Python 3.10 或更新版本
- Node.js 20 或更新版本和 npm

## 本地启动

在项目根目录打开两个终端，分别运行后端和前端。

### 后端

Linux / macOS / WSL：

```bash
cd Multimodal-AStock/backend
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Windows PowerShell：

```powershell
cd Multimodal-AStock\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

后端地址为 `http://localhost:8000`。Swagger 文档位于 `http://localhost:8000/docs`，健康检查为 `http://localhost:8000/api/v1/health`。

### 前端

Linux / macOS / WSL：

```bash
cd Multimodal-AStock/frontend
npm install
cp .env.example .env
npm run dev
```

Windows PowerShell：

```powershell
cd Multimodal-AStock\frontend
npm install
Copy-Item .env.example .env
npm run dev
```


打开 `http://localhost:5173`。Vite 开发代理会将 `/api` 请求转发至 `http://localhost:8000`。

## 配置

后端配置文件为 `backend/.env`，可从 `backend/.env.example` 复制。

| 变量 | 默认值 | 说明 |
|---|---|---|
| `CORS_ORIGINS` | 本地 Vite 来源 | 逗号分隔的前端允许来源 |
| `PORT` | `8000` | 服务监听端口 |
| `BOCHA_API_KEY` | 空 | 博查 AI 开放平台的 Web Search 密钥，启用「全网搜索热点」资讯源时必填 |

前端可在 `frontend/.env` 设置 `VITE_API_BASE_URL`。本地开发留空即可使用 Vite 代理。前后端分开部署时，设置为后端根地址，末尾不要加 `/`。

## 行情数据

在搜索框输入 A 股六位代码。看板支持日线与 5 分钟行情。行情不可用时接口返回 HTTP 503，页面使用破折号表示缺失数值。快照不可用时，报价区显示最近日线报价。

## 场外信息与搜索适配器

场外信息模块把三类非交易所数据统一成同一套 `RawIntelItem` 结构，共用清洗、去重和 SQLite 存储流程（`backend/app/stock_intel.py`）：

| 数据源 | `source` 取值 | 适配器 | 说明 |
|---|---|---|---|
| 上市公司公告 | `announcement` | `stock_intel.py` | 东方财富公告接口，下载 PDF 后解析正文 |
| 股吧热帖 | `hot_post` | `stock_intel.py` | 东方财富股吧帖子，按阅读与评论数计算热度 |
| 全网搜索 | `search` | `search_api.py` | 博查 Web Search API，覆盖研报、机构观点与突发消息 |

各适配器实现同一个 `fetch(code, limit)` 方法，返回 `RawIntelItem` 列表，由 `fetch_and_store` 统一清洗、去重并写入 SQLite。去重键按数据源特性分别设计：公告用「代码 + 标题 + 日期」，搜索用稳定链接。

搜索适配器的检索词由股票名称与代码拼接而成（例如「贵州茅台 600519 最新 研报 催化」），返回的网页标题、摘要、链接和发布时间被转换为 `RawIntelItem`。股票名称优先取自内置标的表，其次从已入库的公告标题解析。

启用搜索源需在 `backend/.env` 中填写密钥：

```dotenv
BOCHA_API_KEY=sk-xxxxxxxx
```

密钥可在 [博查 AI 开放平台](https://open.bochaai.com) 的「API KEY 管理」中创建。未配置时该数据源返回 503 提示，其余两个数据源不受影响。`.env` 文件请保存为无 BOM 的 UTF-8 编码，否则首个配置项会带上不可见字符。

### 定时抓取

`backend/app/scheduler.py` 用 APScheduler 按固定间隔轮询关注列表，把结果写入同一张表。服务启动时自动开始，可用环境变量调整：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `INTEL_SCHEDULER_ENABLED` | `1` | 设为 `0` 可关闭定时任务 |
| `INTEL_WATCHLIST` | `600519,300750,000001,002594` | 逗号分隔的关注股票 |
| `INTEL_SOURCES` | `announcement,hot_post,search` | 逗号分隔的数据源 |
| `INTEL_INTERVAL_MINUTES` | `30` | 轮询间隔（分钟） |

调度状态可通过 `GET /api/v1/intel/scheduler` 查询。

## Report 5 多模态个股研判

后端目录新增 `multimodal_stock_step3/` 分析模块和一键入口。运行前安装后端依赖，在 `backend` 目录执行：

```powershell
python run_analysis.py --code 300750.SZ --timescale 1d --anchor "2026-12-15 15:00"
```

默认读取 `backend/data/stock_intel.db`，只按新闻原始 `published_at` 对齐决策时点，不使用抓取时间。产物写入 `backend/multimodal_stock_step3/outputs/`，包括 `analysis.md`、`aligned_evidence.json`、`kit_stats.json`、`metrics.json` 和 `event_graph.html`。传入 `--kit-npz` 可计算真实 KiT 推理输出统计，NPZ 必须包含二维数组 `log_rets` 与 `cum_close_paths`。传入 `--labeled-csv` 可对有监督标签的时间序列样本做固定时间切分评估，标签列为 `target`。

当前文本提取器是低置信度弱词典基线，不等同于微调 BERT。缺少 KiT 推理产物或标注集时，报告会将相应统计标记为不可用，不生成伪预测值。CSI 是未校准情绪指数，不是上涨概率。时间边界自测可单独运行 `python -c "from multimodal_stock_step3.aligner import alignment_self_test; print(alignment_self_test())"`。

### KiT 市场上下文内生控制（`kit_control/`）

KiT 源码以 git submodule 固定在 `third_party/KiT`，本项目自己的适配器、控制通道与取数代码在 `kit_control/`，权重与行情数据在 `kit_runtime/`（不入库）。首次复现：

```bash
git clone --recurse-submodules https://github.com/irokit/Multimodal-AStock.git
cd Multimodal-AStock
pip install -r kit_control/requirements.txt          # torch 2.1、akshare、transformers 等
bash scripts/fetch_kit_assets.sh                     # 从 hf-mirror 下载 KiT 权重与 demo 行情
python -m pytest kit_control/tests -q                # 21 项单元测试
python kit_control/control_smoke.py --paths 4 --steps 8   # 真权重回退等价性检查
```

所有目录都可用环境变量覆盖，默认值集中在 `kit_control/paths.py`：

| 变量 | 默认值 | 内容 |
|---|---|---|
| `KIT_SRC` | `third_party/KiT` | KiT 源码（`import kit_v1` 的来源） |
| `KIT_RUNTIME` | `kit_runtime` | 运行时根目录 |
| `KIT_CKPT` | `$KIT_RUNTIME/ckpt` | KiT 权重 |
| `KIT_DATA` | `$KIT_RUNTIME/data` | 行情与上下文数据 |
| `KIT_CONTEXT` | `$KIT_DATA/context` | 四组上下文长表 |
| `KIT_RESULTS` | `$KIT_RUNTIME/results` | 回测与冒烟产物 |
| `FINBERT_DIR` | `$KIT_RUNTIME/models/finbert-tone-chinese` | 情绪打分模型 |

常用入口：`python -m kit_control.train_context_adapter`（训练适配器）、`python -m kit_control.backtest_context`（样本外配对回测）、`python -m kit_control.context_sources.pit_context`（PIT 查询自检）。

## API 接口

API 前缀为 `/api/v1`。完整 JSON 示例见 [Docs/api-contract.md](Docs/api-contract.md)。

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/v1/health` | 返回 `status`、`data_mode` 和时间戳 |
| `GET` | `/api/v1/stocks/search?q=002910` | 搜索内置代码或名称，空查询返回全部标的 |
| `GET` | `/api/v1/stocks/{symbol}/quote` | 报价、涨跌和 OHLCV 摘要 |
| `GET` | `/api/v1/stocks/{symbol}/history?range=3M` | 升序 OHLCV 历史点，周期为 `1M`、`3M` 或 `1Y` |
| `GET` | `/api/v1/intel?query=600519&source=search&sort=time` | 已存的场外信息，`source` 为 `all`、`announcement`、`hot_post` 或 `search` |
| `POST` | `/api/v1/intel/fetch` | 抓取并入库，`body` 为 `{ query, source, limit }` |
| `GET` | `/api/v1/intel/scheduler` | 定时抓取任务的状态与最近一轮结果 |

```bash
curl http://localhost:8000/api/v1/health
curl 'http://localhost:8000/api/v1/stocks/search?q=002910'
curl http://localhost:8000/api/v1/stocks/000001/quote
curl 'http://localhost:8000/api/v1/stocks/000001/history?range=3M'
```

## 生产构建与检查

```bash
cd frontend
npm install
npm run build
```

## 主题设计令牌

设计变量集中在 `frontend/src/styles/tokens.css`。浅色主题使用白色画布和 `#F8F9FD` 表面色。暗色主题使用 `#131722` 画布和 `#1E222D` 表面色。两套主题共享 `#2962FF` 交互蓝、`#089981` 上涨色与 `#F23645` 下跌色。界面以 1px 分隔线和留白组织内容，不使用投影卡片。
