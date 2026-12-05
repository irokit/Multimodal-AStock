# StockPulse

StockPulse 是一个前后端分离的股票与全球市场看板。前端使用 React、TypeScript、Vite 和 TradingView Lightweight Charts，采用主图与右侧自选栏布局，并提供浅色、暗色主题切换。FastAPI 后端提供股票搜索、报价和历史 K 线接口，全部行情由本地确定性 Mock 数据生成，不依赖任何外部行情服务。

## 功能

- 顶栏胶囊搜索支持代码/名称联想和 `Ctrl+K` / `⌘K` 快捷键。
- 主区展示市场价格、涨跌幅、面积图或 K 线、OHLC、成交量和阶段选择。
- 右栏展示指数/自选标的及大宗商品行。
- 下方三栏展示市场资金流、全球指数微图、债券收益率和摘要。
- 浅色为默认主题。主题切换后页面和 Lightweight Charts 画布同步更新，并保存在浏览器 `localStorage`。首次访问遵循系统主题偏好。
- 响应式布局支持桌面和手机屏幕。
- FastAPI 自动提供 OpenAPI 页面，默认 Mock 数据不依赖外部行情服务。

## 技术栈

| 部分 | 技术 |
|---|---|
| 前端 | React 19、TypeScript、Vite、Lightweight Charts 5 |
| 后端 | Python 3.10+、FastAPI、Pydantic 2、Uvicorn |
| 行情数据 | 确定性 Mock 适配器，本地生成，无需外部依赖 |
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
│   ├── app/market_data.py               # 确定性 Mock 行情适配器
│   ├── app/stock_intel.py               # 场外信息主流程：清洗、去重与入库
│   ├── app/search_api.py                # 博查 Web Search 适配器
│   └── app/scheduler.py                 # 定时抓取调度
├── Docs/api-contract.md                 # API 契约
└── README.md
```

## 环境要求

- Python 3.10 或更新版本
- Node.js 20 或更新版本和 npm

## 本地启动

在项目根目录打开两个终端，分别运行后端和前端。

### 后端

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

```bash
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

## 行情与模拟数据

内置 `000001` 上证指数、`399001` 深证成指、`000300` 沪深 300、`N225` 日经 225、`002910`、`AAPL`、`NVDA` 和 `TSLA`。Mock 报价和历史数据由标的代码稳定生成，同一代码每次得到完全相同的走势，便于重复调试。未内置代码也可在搜索框提交，后端会为其生成演示行情。所有数据在本地生成，服务不访问任何外部行情服务，因此在无外网的环境下也能正常运行。

响应中的 `is_mock` 字段用于标记当前是否为模拟数据，当前实现恒为 `true`。搜索列表为内置标的目录。

资金流、国际指数微图、商品和债券栏目前使用前端演示数据。当前 API 契约覆盖健康检查、股票搜索、报价和历史数据。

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
