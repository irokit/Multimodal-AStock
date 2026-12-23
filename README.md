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

### 2. KiT 内生控制与样本外评估（`kit_control/`）

- 场内输入：250 根 1d OHLCV → 5 通道（`r_gap`, `r_body`, `r_up`, `r_dn`, `v`），
  配日历/板块/个股条件与成交量 EMA（半衰期 5 天）。
- **通道 A**：`ContextAdapter` 将 5 组 PIT 上下文（macro / industry / policy / sentiment /
  research_industry，20 维 + mask/age/quality）映射到目标 token 的 AdaLN 条件残差，末层零初始化。
- **通道 B**：`build_risk_control_signal` 把个股文本状态转为 $U\in\mathbb{R}^{20\times5}$ 逐 K 线控制表；
  由 IC 诊断（极性对 20 日收益 IC $-0.0137$；关注度/新闻量/分歧对波动与实体长度 IC $+0.038\sim+0.054$）
  决定**方向分量阻尼、无方向影线/成交量主导**；事件原型（shock / trend / disagreement / routine）
  决定半衰期（4 / 12 / 8 / 10 根）。`PerBarEventEmbedding` 以 $e(U)=\text{proj}(U)-\text{proj}(0)$ 注入，
  保证 $U=0$ 时与原版 KiT 逐位一致。
- **CFG / ODE**：$w_{\text{hist}}$ 在顺趋势共识与逆趋势冲击间调节历史条件权重；
  ODE 引导变体为 $v_{\text{guided}}=v_\theta-\lambda\,2t\,U$（默认 B 臂未启用）。
- **符号约定与评估门槛**：统一 $\Delta\mathrm{CRPS}=\mathrm{CRPS}_{\mathrm{arm}}-\mathrm{CRPS}_{\mathrm{base}}$
  （**负值 = 改进**），与 `rolling_eval.py` 的 `delta_crps = CRPS_ctl - CRPS_base` 一致；
  单折通过要求 bootstrap 95% CI 上界 $<0$、胜率 $>50\%$、90% 覆盖率不低太多且 RMSE 不恶化，
  至少 2 个独立折通过才建议启用。
- **P0 可复现文本管线**：`kit_control/build_text_features.py` 从打分语料一键重建
  短评过滤（5 字）、30/70 公告-评论事件聚合、扩展窗口来源去偏、交易日历双锚点映射与横截面标准化，
  并通过 `test_pit_future_invariance` 保证纯 PIT。
- **P2 方向×尺度解耦**：`build_factorized_control_signal` 将小幅度趋势共识方向门 $g_\mathrm{dir}$
  与条件离散度门 $g_\mathrm{scale}$ 分离；`guided_euler_sample(scale_gate=...)` 围绕集合均值放大/收缩
  路径离散度而不移动均值，用于修正 KiT 90% 覆盖率仅约 $0.75$ 的欠离散问题。
- 评估结论（按统一符号重算）：完整 Fold 0（866 配对锚点 / 232 交易日）统一 $\tau=7$d 取得
  $\Delta\mathrm{CRPS}=+0.000194$（95% CI `[+0.000034, +0.000392]`），即 B 臂反而更差、
  胜率仅 $42.4\%$（虽然 90% 覆盖率 `0.747 → 0.762`）；该结果不应作为有效增益，
  早期四折 A/B 与全局校准亦未通过，已在实验 5 报告中如实修订。
- **跨折最小可行性评估**（32 配对路径，统一符号，见 `kit_runtime/results/P0_P2_evaluation_report.json`）：
  v2 在 fold0/fold1 的 $\Delta\mathrm{CRPS}$ 分别为 $-0.000060$（CI `[-0.000101,-0.000020]`）
  与 $-0.000013$（CI `[-0.000083,+0.000097]`）；v2+scale 为 $-0.000055$（CI `[-0.000097,-0.000015]`）
  与 $-0.000046$（CI `[-0.000109,+0.000040]`）。两个版本都只有 fold0 显著、fold1 不显著，
  按「$\ge2$ 独立折通过」门槛均 **KEEP BASELINE**；不过 v2+scale 的胜率在两折均超过 $0.68$，
  且 fold0 的 90% 覆盖率 `0.864 → 0.886` 明显高于 v2 的 `0.727`，是当前最值得继续扩样验证的方向。
- **一致性修复与干净口径重评**（见 `kit_runtime/results/P2_CLEAN_expanded_summary.json`）：
  修复了 4 处会改变结论的缺陷——`ablation_single_fold.py` 的 baseline 误共享 `scale_gate`、
  `rolling_eval.py` 的 `delta_crps` 与 `fold_pass` 符号相反、旧 16 维 `context_adapter.pt` 与
  5 组 `ContextSpec` 不兼容、以及三处入口默认情绪表不一致（统一为 `sentiment_per_stock_mem7d.parquet`）。
  修复后 v2+scale 的三折 $\Delta\mathrm{CRPS}$ 从「看似微幅改进」翻转为显著恶化：
  $+0.008242$（CI `[+0.005306,+0.011434]`，胜率 $0.191$）、$+0.010939$（CI `[+0.008236,+0.013890]`，
  胜率 $0.149$）、$+0.010611$（CI `[+0.004035,+0.017442]`，胜率 $0.187$）；覆盖率虽从
  $0.687/0.608/0.600$ 提升到 $0.817/0.703/0.753$，但代价是 90% 区间宽度近乎翻倍
  （$0.202\to0.366$ 等），CRPS 的 pairwise 距离惩罚远超覆盖收益。纯 v2 结果不变：
  $-0.000040/-0.000019/-0.000066$，fold0 与 fold2 显著但覆盖率全部低于 $0.80$。
  **结论：v2+scale 被证伪并弃用，v2 未达标，KEEP BASELINE**；早期 `P2_HYBRID_expanded_summary.json`
  已因 baseline 污染作废，仅保留作审计记录。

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
│   ├── model/                              # ContextAdapter / EventControl / 控制表与 CFG
│   ├── exponential_memory.py               # PIT 指数记忆核（τ=7d 默认）
│   ├── ablation_single_fold.py             # 配对样本外消融（baseline/A/B/CFG/ODE/...）
│   ├── rolling_eval.py                     # 滚动折评估
│   ├── calibrate_context.py                # 全局校准实验
│   ├── pit_snapshot.py / backtest_context.py
│   └── tests/                              # 41 项单元测试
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
python -m pytest kit_control/tests -q        # 46 项单元测试
```

常用入口（真实参数见各脚本 `--help`）：

```bash
# 从打分语料重建 PIT 清洗双锚点表与 τ=7d 指数记忆特征
python -m kit_control.build_text_features --memory-out kit_runtime/data/context/sentiment_per_stock_mem7d.parquet
python -m kit_control.build_text_features --self-test   # PIT 未来不变性断言

# Fold 0 配对消融（默认 32 条配对路径；ΔCRPS < 0 表示改进）
python -m kit_control.ablation_single_fold --fold 0 --only-arms baseline,B \
    --sentiment-per-stock kit_runtime/data/context/sentiment_per_stock_mem7d.parquet
# 方向×尺度解耦 / v2 + 条件离散度混合臂
python -m kit_control.ablation_single_fold --fold 0 --only-arms baseline,B --factorized \
    --sentiment-per-stock kit_runtime/data/context/sentiment_per_stock_mem7d.parquet

# 训练通道 A 适配器 / 全局校准诊断 / PIT 快照自检
python -m kit_control.train_context_adapter
python -m kit_control.calibrate_context
python -m kit_control.pit_snapshot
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
复现命令见上文 `kit_control.exponential_memory` 与 `ablation_single_fold`。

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
