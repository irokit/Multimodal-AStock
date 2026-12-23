# Multimodal-AStock / StockPulse

面向 A 股的「场外文本情报 + 场内行情 + KiT 生成式轨迹控制」一体化项目。前端是 React + TypeScript + Vite 股票看板（StockPulse），后端是 FastAPI 行情/情报/数据日历服务；`kit_control/` 实现从东方财富多源文本到 KiT 284M 流匹配扩散 Transformer 的严格 PIT 双锚点对齐、情感量化、指数记忆与多模态内生控制，并产出可复核的概率轨迹与个股综合研判。

---

## 核心实现（当前代码）

### 1. 场外文本情报与严格 PIT 对齐

- 语料来源（`kit_control/context_sources/text_sources.py`、`scripts/fetch_announcement_comments.py`）：
  东方财富公告正文、公告评论区（需用户自有浏览器导出的 `cookies.txt`，脚本不存密码/验证码）、股吧帖子、东财财经新闻、研究报告，共 513,345 条入库文本。
- 情绪打分（`kit_control/context_sources/sentiment.py`）：`yiyanghkust/finbert-tone-chinese`，
  单条极性 $s_k=P(\text{pos})_k-P(\text{neg})_k$（按 `id2label` 映射，非字母序）。
- 双锚点 PIT 映射：`published_at \le 11{:}30` → 当日 11:30，`(11{:}30, 15{:}00]` → 当日 15:00，`>15{:}00` → 次日 11:30；全量 513,345 条满足 $p_k\le\text{anchor}$，零未来信息泄漏。
- 矫正与聚合：公告正文 $|s_k|<0.05$ 弱信息过滤、评论少于 5 字短评过滤、同一公告事件按「正文 30% + 评论区 70%」合成、扩展窗口 PIT 来源去偏、每锚点 100 只股票横截面秩标准化，输出 $S$（极性）、$A$（关注度）、$D$（分歧）、$I$（关注意外）。
- 指数记忆核（`kit_control/exponential_memory.py`）：$\tau=7$d（半衰期 $4.85$d ≈ 10 个双锚点，
  $w\ge0.1$ 持续 16.1d ≈ 32 锚点）替代阶跃式最新记录；默认产物 `sentiment_per_stock_mem7d.parquet`。
  另提供自适应强度记忆（`--tau-weak` / `--tau-strong`）。

### 2. KiT 内生控制：Stage 0 非对称分位数校准（`kit_control/`）

旧版 A/B/C/CFG/scale 五路外挂控制已整体弃用（干净口径下均无法稳定超过纯 KiT，
各向同性 `scale_gate` 更被证伪显著恶化）。当前架构收敛为**单一控制器、单一注入点**：

- **失效模式诊断**：纯 KiT 三折测试块的 90% 区间低尾漏损率 `0.237/0.378/0.320`，
  高尾仅 `0.076/0.014/0.080`，中位数偏差 $q_{50}-y=+0.024/+0.047/+0.029$
  （$t=+3.00/+6.66/+2.35$）——主要误差是**系统性看多的非对称位置偏差**，而非单纯欠离散。
- **Stage 0 校准**（`kit_control/stage0_calibrator.py`、`kit_control/model/stage0_calibrator.py`）：
  仅 3 个严格 PIT 参数，在训练折拟合、验证折早停、测试折完全隔离：
  $$q'_{50}=q_{50}+\mu\cdot\frac{q_{95}-q_{05}}{2},\quad
  q'_{05}=q'_{50}-k_{\mathrm{lo}}(q_{50}-q_{05}),\quad
  q'_{95}=q'_{50}+k_{\mathrm{hi}}(q_{95}-q_{50})$$
  通过单调分段线性映射作用于 32 条配对路径；`mu=0, k_lo=k_hi=1` 时逐位等价原版 KiT。
  损失为经验 CRPS + 覆盖率惩罚（`coverage_floor=0.85`），坐标搜索确定性拟合。
  `HeadCalibration` / `Stage0Calibrator` 提供 KiT `head_mod` 上的可微注入接口，供 Stage 1 复用。
- **三折样本外结果**（每折 150 锚点 / 75 交易日 / 32 配对路径 / 12 步 Euler，
  见 `kit_runtime/results/stage0_v2_expanded_summary.json`）：三折拟合参数一致为
  `mu_shift=-0.50, k_lo=1.10, k_hi=1.00`，测试折 $\Delta\mathrm{CRPS}$ 为
  $-0.010535$（CI `[-0.016029,-0.005221]`，胜率 `0.633`）、
  $-0.017982$（CI `[-0.024999,-0.011015]`，胜率 `0.687`）、
  $-0.010689$（CI `[-0.018310,-0.002832]`，胜率 `0.600`）；
  覆盖率 `0.593→0.813`、`0.553→0.840`、`0.600→0.813`，区间宽度仅微增约 3–4%，
  RMSE 反而下降。**三折全部通过部署门槛，已作为默认启用**。
- **评估协议**（`kit_control/eval_protocol.py`）：统一 $\Delta\mathrm{CRPS}=\mathrm{CRPS}_{\mathrm{ctl}}-\mathrm{CRPS}_{\mathrm{base}}$
  （负值 = 改进）、配对噪声、以交易日为块的 bootstrap 95% CI；
  单折通过要求 CI 上界 $<0$、胜率 $>50\%$、覆盖率 $\ge0.80$、RMSE 退化 $\le0.005$，
  至少 2 个独立折通过才建议启用。
- **P0 可复现文本管线**：`kit_control/build_text_features.py` 从打分语料一键重建
  短评过滤（5 字）、30/70 公告-评论事件聚合、扩展窗口来源去偏、交易日历双锚点映射与横截面标准化，
  并通过 `test_pit_future_invariance` 保证纯 PIT；情绪表保留为 Stage 1 条件化输入。

### 3. 看板、数据日历与一键研判

- 看板（StockPulse）：主图/面积图/K 线、OHLCV 读数、市场资金流、全球指数微图、债券收益率、自选栏、
  浅/暗主题切换与 `Ctrl+K` / `⌘K` 搜索。
- 场外信息：公告 / 股吧热帖 / 博查全网搜索统一为 `RawIntelItem`，清洗、去重后写入 SQLite。
- 控制数据日历（新增）：后端 `backend/app/control_calendar.py` 与前端 `ControlCalendarCard.tsx`，
  按 A/B/C 三阶段展示上下文可用日期、当日明细与单股文本情绪溯源。
- 综合研判：以 `kit_control/` 的 PIT 文本特征与 KiT 受控生成为准，完整案例见
  `Docs/Report_5/个股场内外综合分析说明_601888.SH_2023-05-05.{md,tex,pdf}`。

---

## 目录结构

```text
.
├── frontend/
│   ├── src/App.tsx                         # 看板、搜索与行情交互
│   ├── src/components/MainChart.tsx        # 主题联动主图与 OHLCV 读数
│   ├── src/components/Sparkline.tsx        # 底部指标微图
│   ├── src/components/StockIntelPanel.tsx  # 场外信息面板
│   ├── src/components/ControlCalendarCard.tsx  # A/B/C 数据可用日历
│   ├── src/context/ThemeContext.tsx        # 主题与 localStorage
│   └── src/styles/tokens.css               # Light / Dark 设计令牌
├── backend/
│   ├── app/main.py                         # FastAPI 路由
│   ├── app/market_data.py                  # 新浪 / AkShare 行情适配器
│   ├── app/stock_intel.py                  # 场外信息清洗、去重与入库
│   ├── app/search_api.py                   # 博查 Web Search 适配器
│   ├── app/scheduler.py                    # 定时抓取调度
│   └── app/control_calendar.py             # A/B/C 控制数据日历与文本溯源
├── kit_control/                            # PIT 对齐 + KiT 内生控制（核心研究代码）
│   ├── context_sources/                    # 四组上下文取数 + FinBERT / 双锚点映射
│   ├── model/stage0_calibrator.py          # 单一可微控制器（head_mod 注入）
│   ├── stage0_calibrator.py                # Stage 0 PIT 校准拟合与三折评估入口
│   ├── eval_protocol.py                    # 滚动折 / bootstrap CI / 部署门槛
│   ├── backtest_context.py                 # PIT 窗口构造与终端收益
│   ├── exponential_memory.py               # PIT 指数记忆核（τ=7d 默认）
│   └── tests/                              # 9 项单元测试
├── third_party/KiT/                        # KiT 源码（git submodule，固定提交）
├── scripts/
│   ├── fetch_kit_assets.sh                 # 下载 KiT 权重与 demo 行情
│   └── fetch_announcement_comments.py      # 用自有 cookies.txt 采集公告评论区
├── Docs/
│   ├── Report_1/ ... Report_5/             # 五次实验 LaTeX 与 PDF
│   └── Report_5/
│       ├── 实验5_文本情报与盘面数据的时序对齐及多模态个股研判报告.{tex,pdf}
│       ├── 个股场内外综合分析说明_601888.SH_2023-05-05.{md,tex,pdf}
│       ├── fig1_pipeline.png / fig2_memory_kernel.png / fig3_delta_crps.png
│       └── make_figs.py
├── kit_runtime/                            # 权重/数据/结果（不入库，可重建）
└── README.md
```

---

## 环境要求

- Python 3.10+（KiT 权重需 `torch==2.1.1`、`numpy<2`）
- Node.js 20+ 和 npm
- 可选：XeLaTeX（`texlive-xetex`、`texlive-lang-chinese`）用于重新编译实验报告

---

## 快速开始

### 1. 看板前后端

后端（Linux / macOS / WSL）：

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

前端：

```bash
cd Multimodal-AStock/frontend
npm install
cp .env.example .env
npm run dev
```

打开 `http://localhost:5173`（Vite 代理 `/api` 至 `http://localhost:8000`）；Swagger 在 `http://localhost:8000/docs`。

### 2. 复现 KiT 控制链路

```bash
git clone --recurse-submodules https://github.com/irokit/Multimodal-AStock.git
cd Multimodal-AStock
pip install -r kit_control/requirements.txt
bash scripts/fetch_kit_assets.sh             # 从 hf-mirror 下载 KiT 权重与 demo 行情到 kit_runtime/
python -m pytest kit_control/tests -q        # 9 项单元测试
```

常用入口（真实参数见各脚本 `--help`）：

```bash
# 从打分语料重建 PIT 清洗双锚点表与 τ=7d 指数记忆特征
python -m kit_control.build_text_features --memory-out kit_runtime/data/context/sentiment_per_stock_mem7d.parquet
python -m kit_control.build_text_features --self-test   # PIT 未来不变性断言

# Stage 0 PIT 非对称分位数校准（Fold 0 示例；ΔCRPS < 0 表示改进）
python -m kit_control.stage0_calibrator --fold 0 --max-train-days 120 \
    --max-days 75 --codes-per-day 2 --paths 32 --steps-sample 12
```

`kit_control/paths.py` 集中定义所有可覆盖路径：

| 环境变量 | 默认值 | 内容 |
|---|---|---|
| `KIT_SRC` | `third_party/KiT` | KiT 源码（`import kit_v1` 来源） |
| `KIT_RUNTIME` | `kit_runtime` | 运行时根目录 |
| `KIT_CKPT` | `$KIT_RUNTIME/ckpt` | KiT 权重 |
| `KIT_DATA` | `$KIT_RUNTIME/data` | 行情与上下文数据 |
| `KIT_CONTEXT` | `$KIT_DATA/context` | 四组上下文长表 |
| `KIT_RESULTS` | `$KIT_RUNTIME/results` | 回测与消融产物 |
| `FINBERT_DIR` | `$KIT_RUNTIME/models/finbert-tone-chinese` | 情绪打分模型 |

`kit_runtime/`（权重、行情 parquet、情绪表、实验结果、登录 cookie）均在 `.gitignore` 中，不会入库。
公告评论区采集脚本 `scripts/fetch_announcement_comments.py` 需用户提供自行导出、仅含 `.eastmoney.com` 的
Netscape `cookies.txt`；不存储账号密码或短信/验证码。

### 3. 综合研判案例

完整个案（含场内指标、场外 FinBERT 与 $\tau=7$d 记忆特征、通道 B 控制表、KiT 路径分位数与多角色证据对辩）
见 `Docs/Report_5/个股场内外综合分析说明_601888.SH_2023-05-05.{md,tex,pdf}`；
复现命令见上文 `kit_control.exponential_memory` 与 `kit_control.stage0_calibrator`。

---

## 配置

后端 `backend/.env`（由 `.env.example` 复制）：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `CORS_ORIGINS` | 本地 Vite 来源 | 逗号分隔前端允许来源 |
| `PORT` | `8000` | 服务监听端口 |
| `BOCHA_API_KEY` | 空 | 博查 Web Search 密钥；未配置时搜索源返回 503 |
| `INTEL_SCHEDULER_ENABLED` | `1` | `0` 关闭定时抓取 |
| `INTEL_WATCHLIST` | `600519,300750,000001,002594` | 逗号分隔关注股票 |
| `INTEL_SOURCES` | `announcement,hot_post,search` | 逗号分隔数据源 |
| `INTEL_INTERVAL_MINUTES` | `30` | 轮询间隔（分钟） |

前端 `frontend/.env` 可设 `VITE_API_BASE_URL`（本地留空使用 Vite 代理，分开部署时填后端根地址，末尾不带 `/`）。
`.env` 请保存为无 BOM 的 UTF-8。

---

## 行情数据与场外源

在搜索框输入 A 股六位代码。看板支持日线与 5 分钟行情；行情不可用时返回 HTTP 503，页面以 `—` 表示缺失。

| 数据源 | `source` 取值 | 适配器 | 说明 |
|---|---|---|---|
| 上市公司公告 | `announcement` | `stock_intel.py` | 东财公告接口，下载 PDF 解析正文 |
| 股吧热帖 | `hot_post` | `stock_intel.py` | 东财股吧帖子，按阅读/评论数计算热度 |
| 全网搜索 | `search` | `search_api.py` | 博查 Web Search API，覆盖研报/机构观点/突发消息 |

---

## API 接口

API 前缀 `/api/v1`，完整 JSON 示例见 [Docs/api-contract.md](Docs/api-contract.md)。

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/v1/health` | `status`、`data_mode` 与时间戳 |
| `GET` | `/api/v1/stocks/search?q=002910` | 搜索内置代码/名称，空查询返回全部标的 |
| `GET` | `/api/v1/stocks/{symbol}/quote` | 报价、涨跌与 OHLCV 摘要 |
| `GET` | `/api/v1/stocks/{symbol}/history?range=3M` | 升序 OHLCV（`1M`/`3M`/`1Y`） |
| `GET` | `/api/v1/stocks/{symbol}/flow` | 资金流向估算 |
| `GET` | `/api/v1/market/comparison` | 大盘指数/行业板块比较 |
| `GET` | `/api/v1/control-calendar` | A/B/C 三阶段控制数据日历与统计 |
| `GET` | `/api/v1/control-calendar/{day}` | 指定日期的阶段明细（`?stage=A|B|C`） |
| `GET` | `/api/v1/control-calendar/{day}/text-trace` | 单股单锚点文本情绪溯源（`?stock_code=...&anchor=...`） |
| `GET` | `/api/v1/intel?query=600519&source=search&sort=time` | 已存场外信息 |
| `POST` | `/api/v1/intel/fetch` | 抓取并入库，`body` 为 `{ query, source, limit }` |
| `GET` | `/api/v1/intel/scheduler` | 定时抓取状态与最近一轮结果 |

---

## 生产构建与主题令牌

```bash
cd frontend && npm install && npm run build
```

设计变量集中在 `frontend/src/styles/tokens.css`。浅色画布 `#ffffff` / 表面 `#f8f9fd`，暗色画布 `#131722` / 表面 `#1e222d`，共享 `#2962ff` 交互蓝、`#089981` 上涨色、`#f23645` 下跌色；界面以 1px 分隔线和留白组织，不使用投影卡片。
