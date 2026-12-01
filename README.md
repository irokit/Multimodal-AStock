# StockPulse

StockPulse 是一个前后端分离的股票与全球市场看板。前端使用 React、TypeScript、Vite 和 TradingView Lightweight Charts，采用主图与右侧自选栏布局，并提供浅色、暗色主题切换。FastAPI 后端提供股票搜索、报价和历史 K 线接口，默认使用确定性 Mock 数据，配置 AKShare 后可读取 A 股行情，外部数据请求失败会回退至 Mock。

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
| 可选行情源 | AKShare，外部请求结果缓存 60 秒，失败时退回 Mock |
| 部署 | Vercel 前端、Render 后端 |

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
│   ├── app/market_data.py               # Mock 与 AKShare 适配器
│   └── render.yaml                      # Render Blueprint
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
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

后端地址为 `http://localhost:8000`。Swagger 文档位于 `http://localhost:8000/docs`，健康检查为 `http://localhost:8000/api/v1/health`。

### 前端

```bash
cd frontend
npm install
Copy-Item .env.example .env
npm run dev
```

打开 `http://localhost:5173`。Vite 开发代理会将 `/api` 请求转发至 `http://localhost:8000`。

## 配置

后端配置文件为 `backend/.env`，可从 `backend/.env.example` 复制。

| 变量 | 默认值 | 说明 |
|---|---|---|
| `DATA_SOURCE` | `mock` | `mock` 或 `akshare` |
| `CORS_ORIGINS` | 本地 Vite 来源 | 逗号分隔的前端允许来源 |
| `PORT` | `8000` | 本地服务端口，Render 会设置该变量 |

前端可在 `frontend/.env` 设置 `VITE_API_BASE_URL`。本地开发留空即可使用 Vite 代理。线上填入后端根地址，例如 `https://stockpulse-api.onrender.com`，末尾不要加 `/`。

## 行情与模拟数据

默认 `DATA_SOURCE=mock`，内置 `000001` 上证指数、`399001` 深证成指、`000300` 沪深 300、`N225` 日经 225、`002910`、`AAPL`、`NVDA` 和 `TSLA`。Mock 报价和历史数据由标的代码稳定生成，便于重复调试。未内置代码也可在搜索框提交，后端会为其生成演示行情。

启用 AKShare 时，在后端环境中执行 `pip install akshare`，将 `DATA_SOURCE` 改为 `akshare` 并重启服务。AKShare 适配器当前为 A 股股票及上证、深证、沪深 300 指数读取实时快照和日线历史。其他指数、美股、网络异常或上游不可用时，接口回退到 Mock。外部请求超过 12 秒会超时回退，成功结果缓存 60 秒，响应中的 `is_mock` 会标记当前是否为模拟数据。搜索列表为内置标的目录。

资金流、国际指数微图、商品和债券栏目前使用前端演示数据。当前 API 契约覆盖健康检查、股票搜索、报价和历史数据。

## API 接口

API 前缀为 `/api/v1`。完整 JSON 示例见 [Docs/api-contract.md](Docs/api-contract.md)。

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/v1/health` | 返回 `status`、`data_mode` 和时间戳 |
| `GET` | `/api/v1/stocks/search?q=002910` | 搜索内置代码或名称，空查询返回全部标的 |
| `GET` | `/api/v1/stocks/{symbol}/quote` | 报价、涨跌和 OHLCV 摘要 |
| `GET` | `/api/v1/stocks/{symbol}/history?range=3M` | 升序 OHLCV 历史点，周期为 `1M`、`3M` 或 `1Y` |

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

部署前端时将 `VITE_API_BASE_URL` 指向后端服务，后端的 `CORS_ORIGINS` 则配置为前端域名。

## 部署

### Render 后端

仓库提供 `backend/render.yaml`。在 Render 创建 Blueprint 并导入仓库，后端服务根目录设为 `backend`。也可以手动创建 Web Service，设置 Root Directory 为 `backend`，构建命令为 `pip install -r requirements.txt`，启动命令为 `uvicorn app.main:app --host 0.0.0.0 --port $PORT`，健康检查路径为 `/api/v1/health`。

设置 `CORS_ORIGINS` 为 Vercel 前端完整来源。Render 服务部署后可通过 `/docs` 查看接口。免费服务休眠后首次访问可能需要等待服务启动。

### Vercel 前端

导入仓库并将 Root Directory 设为 `frontend`，Framework Preset 选择 Vite。添加 `VITE_API_BASE_URL`，值为 Render 后端根地址，然后部署。将生成的 Vercel 域名添加到后端 `CORS_ORIGINS` 后重新部署后端。

验证线上页面时，切换浅色/暗色主题，搜索 `002910` 或 `AAPL`，点击右侧标的并检查主图周期切换和 K 线模式。发布后交付 Git 仓库与 Vercel 页面链接，可附 Render `/docs` 地址。

## 主题设计令牌

设计变量集中在 `frontend/src/styles/tokens.css`。浅色主题使用白色画布和 `#F8F9FD` 表面色。暗色主题使用 `#131722` 画布和 `#1E222D` 表面色。两套主题共享 `#2962FF` 交互蓝、`#089981` 上涨色与 `#F23645` 下跌色。界面以 1px 分隔线和留白组织内容，不使用投影卡片。
