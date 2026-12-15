# StockPulse 路径 C 完整实现计划：KiT × 文本 × 盘面特征的可评估融合预测系统

> 版本：v1.0｜日期：2026-12-15
>
> 目标：在现有 StockPulse / Report 5 代码基础上，实现“KiT 路径统计 + 场外文本量化 + 盘面结构化特征”的动态门控融合预测，并提供时序评估、回测、API 与前端展示。
>
> 本计划替代零散设想，作为后续实现的单一执行依据。核心原则：**PIT 不泄露、消融可验证、结果可复现、失败可降级**。

---

## 0. 项目现状判断

### 0.1 已具备的模块

当前项目已完成：

| 模块 | 现有文件 | 状态 |
|---|---|---|
| 前后端看板 | `frontend/src/App.tsx`、`backend/app/main.py` | 行情展示、搜索、场外信息接口可用 |
| 行情数据 | `backend/app/market_data.py` | 新浪/AkShare 行情接入，日线与 5 分钟 |
| 场外信息库 | `backend/data/stock_intel.db` | 公告、股吧、搜索文本已入库 |
| 时间对齐 | `backend/multimodal_stock_step3/aligner.py` | 按 `published_at`/决策时点过滤，含边界自测 |
| 文本弱量化 | `backend/multimodal_stock_step3/text_quant.py` | 弱词典情绪、事件类型、时间衰减 |
| KiT 统计读取 | `backend/multimodal_stock_step3/kit_engine.py` | 读取 NPZ，计算 `mu_ret`、`sigma_vol`、`p_up_kit`、分位数 |
| CSI 与一致性 | `backend/multimodal_stock_step3/csi.py` | 可手算融合指数，明确“不是上涨概率” |
| 事件关联图 | `backend/multimodal_stock_step3/event_graph.py` | 时间关联证据表 + JSON 数据 |
| 评估框架 | `backend/multimodal_stock_step3/fusion.py` | Ridge 时序 70/30 切分，RankIC/AUC/Brier |
| 一键报告 | `backend/run_analysis.py` | 输出 `analysis.md`、`metrics.json` 等产物 |

### 0.2 路径 C 还缺什么

路径 C 要求的“融合预测”不是现有 CSI 或 Ridge 评估框架本身，而是：

1. **真实 KiT 推理产物**：当前 `kit_stats.json` 明确为 unavailable，没有 NPZ；
2. **PIT 面板数据集**：把 K 线、文本、KiT 路径、标签按 `(symbol, anchor, scale)` 对齐成可训练样本；
3. **TextEncoder v2**：弱词典只能做基线，需要 BERT/RoBERTa 或受控 LLM 结构化抽取；
4. **动态门控模型**：当前 `fusion.py` 只是固定特征拼接 + Ridge，没有门控；
5. **滚动验证**：当前只有一次 70/30 切分，不满足时间序列评估；
6. **A 股规则回测**：涨跌停不可成交、T+1、停牌、成本；
7. **预测 API 与前端展示**：当前没有 `/api/v1/predict` 或预测卡片。

### 0.3 最终交付定义

完成以下闭环才算路径 C 完成：

```text
行情/文本/KiT 原始产物
  → PIT 对齐面板
  → 特征与标签
  → F0/F1/F2/F3 + Gate 模型训练
  → 滚动评估 RankIC / AUC / Brier / 回测
  → 模型与预测落盘
  → FastAPI 预测接口
  → 前端预测卡片与证据回查
```

任何一环缺失，都不能称为“实现了多模态股价预测”。

---

## 1. 总体架构

### 1.1 数学定义

沿用项目形式化文档：

\[
\hat y_t = D_\phi\big(F_\phi(E_x(x_t), E_c(c_t), E_k(k_t))\big)
\]

其中：

- \(x_t\)：个股盘面特征（OHLCV 衍生、跳空、实体、量比、波动率）；
- \(c_t\)：上下文文本特征（情绪、事件、置信度、分歧度、时间衰减）；
- \(k_t\)：KiT 路径统计（均值收益、波动、上涨概率、分位数）；
- \(F_\phi\)：门控融合层；
- \(D_\phi\)：预测头，输出方向概率和收益估计。

### 1.2 两种落地形态

| 形态 | 适用场景 | 实现优先级 |
|---|---|---|
| **C-lite（表格门控）** | 本地 CPU、课程项目、快速消融 | P0–P5 必做 |
| **C-full（深度多模态）** | 有 GPU、样本充足、追求研究完整度 | P6 选做 |

本计划以 **C-lite 为主线**，因为当前硬件是 4GB 显存，且已有代码最接近表格融合。C-full 作为增强方向，不阻塞主线。

---

## 2. 目录与代码改造清单

在 `backend/` 下新增或改造：

```text
backend/
├── multimodal_stock_step3/
│   ├── data/
│   │   ├── build_panel.py          # 新增：构造 PIT 面板
│   │   ├── labels.py               # 新增：A 股标签构造
│   │   ├── kit_export.py           # 新增：从官方 KiT 输出导出标准 NPZ/JSON
│   │   └── schema.py               # 新增：字段契约与校验
│   ├── text_quant_v2.py            # 新增：BERT/LLM 结构化抽取
│   ├── fusion_core.py              # 新增：C-lite 特征、门控、训练与预测
│   ├── evaluate.py                 # 新增：滚动验证、指标、消融
│   ├── backtest.py                 # 新增：A 股规则回测
│   ├── predict.py                  # 新增：单样本推理封装
│   ├── aligner.py                  # 已有，扩展 30m 场景与严格 PIT
│   ├── kit_engine.py               # 已有，扩展校验与路径图
│   ├── csi.py                      # 已有，保留为可解释基线
│   ├── fusion.py                   # 已有，保留或由 fusion_core 取代
│   └── run_analysis.py             # 已有，接入新预测结果
├── app/
│   ├── prediction_routes.py        # 新增：FastAPI 预测接口
│   └── main.py                     # 改造：include_router
└── models/                         # 新增：训练产物
    ├── c_lite_gate.joblib
    ├── feature_schema.json
    └── training_report.json
```

前端新增：

```text
frontend/src/
├── api.ts                          # 增加 predict 类型与请求
├── components/PredictionPanel.tsx  # 新增：预测卡片
└── App.tsx                         # 接入 PredictionPanel
```

---

## 3. 阶段 P0：环境与可复现基线

### 3.1 任务

1. 固定 Python 依赖版本，新增：
   ```text
   lightgbm
   joblib
   scipy
   shap
   hmmlearn
   transformers
   torch（CPU 版即可用于文本编码）
   ```
2. 增加 `configs/c_lite.yaml`，记录：
   - `seed: 42`
   - `horizon: 5`（日线先做 5 日）
   - `lookback_days: 10`
   - `lambda_per_hour: 0.01`
   - `train/val/test` 时间切分
   - KiT 路径数、采样步数
3. 所有随机种子落盘：NumPy、scikit-learn、PyTorch、LightGBM。
4. 数据快照版本号写入 `data_version.txt`。

### 3.2 验收

- 同一配置、同一 seed 两次训练结果一致；
- `config.yaml`、`metrics.json`、`preds.parquet`、`data_version.txt` 齐全；
- 现有 `python run_analysis.py --code 300750.SZ --timescale 1d --anchor "..."` 仍能运行。

---

## 4. 阶段 P1：PIT 面板数据集

这是路径 C 的地基。先有正确数据，再谈模型。

### 4.1 样本定义

一条样本为：

\[
(symbol, scale, anchor, horizon)
\]

主方案：

- `scale = 1d`
- `anchor = 交易日 15:00`
- `horizon = 5` 个交易日
- universe：先 7 只，再扩到 100 只 demo 股票

### 4.2 输入数据源

| 数据 | 来源 | 字段 | 对齐规则 |
|---|---|---|---|
| 行情 | `market_data.history` / AkShare | OHLCV、amount、adj_close | 只用 `time <= anchor` 的已收盘 K 线 |
| 文本 | `stock_intel.db` | `published_at`、标题、正文、来源 | `published_at <= anchor`，15:00 后归下一决策点 |
| KiT | 官方推理 NPZ | `log_rets`、`cum_close_paths` | anchor 对应的模型输出，不得使用未来真实价格 |
| 日历 | AkShare | trade_date | 用于生成 anchor 列表 |

### 4.3 标签构造

```python
# 后复权价，未来 H 日对数收益
y_ret = log(adj_close[t+H] / adj_close[t])
y_dir = 1 if y_ret > dead_zone else (-1 if y_ret < -dead_zone else 0)
y_up = (y_ret > 0).astype(int)
```

必须处理：

- T+1：信号在 T 日收盘产生，最早 T+1 买入；
- 涨跌停：anchor 日涨停不可买，终点日跌停不可卖；
- 停牌：不可交易样本剔除或单独标记；
- ST/创业板/科创板涨跌幅差异；
- 新股上市前 5 日剔除。

### 4.4 特征清单

#### KiT 特征 \(k_t\)

- `mu_ret`：路径终点对数收益均值
- `sigma_vol`：路径内对数收益标准差均值
- `p_up_kit`：上涨路径比例
- `q05/q25/q75/q95`：终点收盘价分位数
- `q95_q05_width`：不确定性宽度
- `kit_skew`：路径收益偏度

#### 文本特征 \(c_t\)

- `s_ext`：加权情绪分数
- `disagreement`：分歧度
- `confidence_ext`：加权置信度
- `news_count`
- `event_cnt_earnings/policy/order/capital/risk`
- `age_weight_mean`
- v2 增加：`bert_sentiment_mean`、`bert_event_multilabel`

#### 盘面特征 \(x_t\)

- `gap = log(open / prev_close)`
- `body = log(close / open)`
- `upper_shadow`、`lower_shadow`
- `volume_ratio = volume / EMA(volume)`
- `ret_1d/5d/10d`
- `vol_5d/20d`
- `atr_14`
- `rsi_14`
- `turnover_rate`（若有）

### 4.5 面板格式

输出 `data/pit/panel.parquet`，每行至少包含：

```text
symbol, scale, anchor, y_ret, y_dir, y_up, tradable,
k_* 特征, c_* 特征, x_* 特征, text_json, kit_npz_path
```

### 4.6 泄露自检

实现 `leakage_test.py`：

1. 把 `y_ret` 直接作为特征 `LEAK`，模型 RankIC 必须 > 0.5；
2. 正常模型 RankIC 必须在 0.02–0.15；
3. 标准化只能用训练窗口统计量；
4. 文本按 `published_at`，不得按 `fetched_at`；
5. KiT NPZ 文件生成时间必须早于 anchor，不得包含未来真实路径。

### 4.7 验收

- 抽查 20 条样本：文本发布时间、K 线截止、标签终点均正确；
- 边界样例通过：`anchor=11:30` 时 12:00 新闻排除；`anchor=15:00` 时 16:00 新闻排除；只有日期无时分排除；
- 泄露自检通过；
- `panel.parquet` 字段契约通过 `schema.py`。

---

## 5. 阶段 P2：KiT 推理与导出管线

### 5.1 资产准备

在云 GPU（推荐 T4/16GB）上：

```bash
git clone https://github.com/Luciferbobo/KiT.git
pip install torch --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
huggingface-cli download Lucifer744/KiT_model --local-dir ckpt/
huggingface-cli download Lucifer744/KiT_data_demo --local-dir data/ --repo-type dataset
```

### 5.2 推理

先跑官方样例：

```bash
python eval/infer_for_pred.py --case 601899.SH,5m,2026-03-04 --per-case-seed --paths 64
```

再跑本项目主案例：

```bash
python eval/infer_for_pred.py --case 300750.SZ,1d,"2026-xx-xx 15:00" --per-case-seed --paths 64
```

若日线不支持或数据不足，退回 30m，并在报告中说明。

### 5.3 标准化导出

新增 `kit_export.py`，把任意官方输出转换为本项目标准 NPZ：

```python
np.savez_compressed(
    out,
    log_rets=log_rets,              # [K, H]
    cum_close_paths=cum_close_paths,# [K, H+1]
    symbol=symbol,
    scale=scale,
    anchor=anchor,
    seed=seed,
)
```

`kit_engine.py` 扩展校验：

- 形状一致；
- 路径数 ≥ 2；
- `cum_close_paths[:, 0]` 与 anchor close 一致；
- 分位数与路径图一致；
- 不读取任何真实未来 K 线作为生成输入。

### 5.4 KiT 产物落盘

```text
backend/data/kit_outputs/
  300750.SZ_1d_2026-xx-xxT15-00.npz
  manifest.json
```

`manifest.json` 记录 seed、模型版本、推理时间、GPU 型号。

### 5.5 验收

- `run_analysis.py --kit-npz ...` 后 `kit_stats.json` 的 `available=true`；
- 报告中的 `mu_ret`、`p_up_kit`、分位数与 NPZ 手算一致；
- 路径图显示历史灰、真实未来红绿、预测蓝紫与分位带。

---

## 6. 阶段 P3：文本量化 v2

### 6.1 降级策略

| 级别 | 方法 | 用途 |
|---|---|---|
| v0（已有） | 弱词典 | 基线和可解释对照 |
| v1（推荐） | `bert-base-chinese` / `hfl/chinese-roberta-wwm-ext` 句向量 + 线性头 | CPU/GPU 都可跑 |
| v2（增强） | 微调 BERT 三头：情感、事件、多标签强度 | 有 300+ 人工样本后做 |
| 可选 | LLM 固定 JSON schema、`temperature=0` | 有 API Key 时增强，Key 不入库 |

### 6.2 输出契约

每条文本仍输出：

```json
{
  "event_type": "...",
  "direction": "BULLISH|BEARISH|NEUTRAL",
  "sentiment_score": -1~1,
  "impact_weight": 0~1,
  "confidence": 0~1,
  "horizon": "short|short_to_mid|mid",
  "evidence_span": "原文可回查片段",
  "model": "weak_lexicon|bert_v1|bert_v2|llm_json"
}
```

### 6.3 合成公式

沿用现有 CSI 文档：

\[
w_i = impact_i \times confidence_i \times \exp(-\lambda \Delta t_i)
\]

\[
S_{ext} = \frac{\sum_i w_i s_i}{\sum_i w_i}
\]

### 6.4 标注集

- 先人工标注 300 条；
- 字段：情感三分类、事件类型、影响强度；
- 指标：macro-F1、micro-F1、`evidence_span` 可回查率；
- 弱词典作为对照，不能冒充最终抽取器。

### 6.5 验收

- 字段完整率 100%；
- `evidence_span` 在 `clean_content` 中可回查率 ≥ 95%；
- BERT v1 的情绪 macro-F1 高于弱词典基线；若无提升，如实记录并保留 v0。

---

## 7. 阶段 P4：C-lite 融合模型

### 7.1 实验矩阵

| 实验 | 特征 | 模型 | 目的 |
|---|---|---|---|
| E0 | 历史收益/量价 | Ridge | 纯盘面基线 |
| F0 | KiT 统计 | Ridge/LightGBM | KiT 单模态 |
| F1 | 文本统计 | Ridge/LightGBM | 文本单模态 |
| F2 | KiT + 文本 | Ridge/LightGBM | 固定拼接融合 |
| F3 | F2 + 盘面 | LightGBM | 加入 `x` |
| G1 | F3 + 门控 | Gated MLP / LightGBM + 门控权重 | **路径 C 主模型** |

### 7.2 门控结构

\[
g = \sigma(W_g [s_{ext}, confidence, disagreement, news\_count])
\]

\[
h = [x_{price}, k_{kit}, g \odot z_{text}]
\]

\[
\hat y = D_\phi(h)
\]

实现方式：

- C-lite-v1：用 LightGBM 对 `g*z_text` 的显式交互特征训练；
- C-lite-v2：PyTorch MLP，输入门控后的向量，输出收益回归 + 方向分类；
- 文本置信度低或新闻少时，门控自动降低文本权重。

### 7.3 损失函数

主损失：

\[
\mathcal L = \lambda_1 MSE(\hat r, y_{ret}) + \lambda_2 CE(\hat d, y_{dir}) + \lambda_3(1 - IC(\hat r, y_{ret}))
\]

起步权重：

```yaml
lambda_ret: 1.0
lambda_cls: 0.5
lambda_ic: 0.2
```

### 7.4 训练协议

- 时间序列滚动切分，不允许随机 shuffle；
- 主切分：训练 70% / 验证 15% / 测试 15%；
- 扩展切分：至少 3 个 walk-forward 窗口；
-早停按验证集 RankIC，而不是 loss；
- 标准化用训练窗口 fit，验证/测试 transform；
- 类别不平衡用 class weight 或 focal loss。

### 7.5 指标

每个实验都报告：

| 层级 | 指标 |
|---|---|
| 信号层 | RankIC、IC、ICIR |
| 分类层 | 方向准确率、AUC、Brier、F1 |
| 组合层 | 年化收益、Sharpe、最大回撤、换手率 |
| 校准 | ECE、温度缩放前后 |
| 解释 | SHAP / 特征重要性，KiT 与文本贡献度 |

### 7.6 红线

- RankIC > 0.15 先查泄露；
- 方向准确率 > 65% 先查泄露；
- 文本/KiT 数据时间戳晚于 anchor 一律剔除；
- 不使用未来复权因子。

### 7.7 验收

- F2 相对 F0/F1 有增量，或明确记录“无增量”；
- G1 相对 F3 有增量或门控权重符合直觉；
- 消融表完整；
- 所有预测逐样本落盘 `preds.parquet`。

---

## 8. 阶段 P5：回测与报告

### 8.1 回测规则

按官方 KiT 与项目文档的 A 股规则：

- 信号：按模型预测收益排序；
- 组合：Top-N 等权，持有到 horizon 终点；
- 成本：买入 12.5bp，卖出 22.5bp（佣金、印花税、滑点）；
- 涨停不可买：anchor 收盘涨停次日无法买入；
- 跌停不可卖：终点跌停持仓顺延；
- T+1、停牌、ST 按规则处理；
- 基准：等权 universe、CSI 300、CSI 500。

### 8.2 输出

```text
backend/multimodal_stock_step3/outputs/
  predictions.parquet
  backtest_daily.csv
  backtest_summary.json
  ablation_table.md
  shap_importance.png
  gated_weight_analysis.md
```

### 8.3 自动报告扩展

修改 `run_analysis.py`，在 `analysis.md` 中新增：

```markdown
## 路径 C 融合预测
- 模型：G1-gated
- 预测收益：...
- 上涨概率：...
- 文本门控权重：...
- KiT 贡献：...
- 文本贡献：...
- 滚动 RankIC：...
- AUC / Brier / 方向准确率：...
- 回测年化 / Sharpe / 最大回撤：...
```

必须保留现有限制说明：CSI 不是概率、事件图不是因果、KiT 未接入则不可用。

---

## 9. 阶段 P6：FastAPI 与前端

### 9.1 后端接口

新增 `backend/app/prediction_routes.py`：

```text
GET  /api/v1/predict?code=300750.SZ&scale=1d&anchor=...
```

返回：

```json
{
  "symbol": "300750.SZ",
  "scale": "1d",
  "anchor": "...",
  "model": "G1-gated",
  "pred_ret": 0.0123,
  "prob_up": 0.57,
  "gate_text": 0.42,
  "kit": {"mu_ret": ..., "p_up_kit": ..., "q05": ..., "q95": ...},
  "text": {"s_ext": ..., "confidence_ext": ..., "news_count": ...},
  "evidence": [...],
  "available": true,
  "reason": null
}
```

无模型或无 KiT 时返回 `available=false`，不得伪造数值。

### 9.2 前端

新增 `PredictionPanel.tsx`，展示：

- 预测方向标签（偏多/偏空/中性）
- 预测收益与上涨概率
- 文本门控权重条
- KiT 分位区间
- 文本证据摘要
- 模型与数据版本
- “研究用途，不构成投资建议”

在 `App.tsx` 主图下方或右栏加入卡片。

### 9.3 验收

- 前端输入股票代码后能看到预测结果；
- 不可用时明确显示原因，不显示虚构数字；
- 预测结果与 `analysis.md`、`metrics.json` 一致。

---

## 10. 阶段 P7：C-full 可选增强

仅在 P0–P6 完成后进行。

### 10.1 深度编码器

- `E_x`：GRU/Transformer 处理 OHLCV 序列；
- `E_t`：BERT/RoBERTa 句向量；
- `E_k`：KiT 统计 MLP；
- `F_phi`：对比两类门控：
  - concat
  - FiLM
  - 门控交叉注意力（MSGCA 风格）

### 10.2 实验对照

| 实验 | 融合方式 |
|---|---|
| D1 | concat |
| D2 | FiLM |
| D3 | gated cross-attention |
| D4 | FiLM + gated |

### 10.3 要求

- 分时段 IC（2015、2018、2020、2023+）；
- 模态缺失鲁棒性；
- 跨股票、跨时段泛化；
- 与 C-lite 结果对比，不为了“深度”而深度。

---

## 11. 风险与降级方案

| 风险 | 应对 |
|---|---|
| 云 GPU 跑不动 KiT | 用 5m 或 1d 短窗口、paths=16、steps 减少；仍不行则使用官方 live predictions 记录为外部证据 |
| KiT 输出格式不兼容 | `kit_export.py` 统一转换为标准 NPZ |
| 文本量少 | 先做弱词典基线；v2 用 300 条人工标注，LLM 仅作增强 |
| 融合无增量 | 如实记录 F2/G1 不优于 F0，保留可解释报告；不伪造提升 |
| 指标异常高 | 立即跑泄露自检；检查标签、复权、标准化、文本时间 |
| 本地没有 GPU | C-lite 全 CPU；BERT v1 可 CPU 推理；深度模型放云端 |
| API Key 泄露 | Key 只放环境变量，`.env` 不入库 |
| 前端显示误导 | 明确标注“研究用途，不构成投资建议”，CSI≠概率 |

---

## 12. 里程碑与时间线

按单人业余开发估算，共 8–10 周。

| 周次 | 阶段 | 交付物 | 验收 |
|---|---|---|---|
| W1 | P0/P1 | 配置、schema、`panel.parquet` | 泄露自检通过 |
| W2 | P2 | KiT NPZ 与路径图 | `kit_stats.available=true` |
| W3–W4 | P3 | 文本 v2、300 条标注、指标 | F1 高于弱词典 |
| W5 | P4 | E0/F0/F1/F2/F3/G1 | 消融表与滚动指标 |
| W6 | P5 | 回测、SHAP、报告 | 全成本回测与解释 |
| W7 | P6 | `/predict` API、前端卡片 | 端到端可用 |
| W8–W10 | P7 | C-full 对照实验 | 可选深度模型对照 |

---

## 13. 提交前自检清单

- [ ] 所有 `published_at <= anchor`，无未来文本；
- [ ] 所有 K 线截至 anchor 已收盘；
- [ ] KiT NPZ 有 manifest，seed/模型版本可回查；
- [ ] 标签用后复权价，处理涨跌停、停牌、T+1；
- [ ] 标准化只用训练窗口统计量；
- [ ] 泄露模型 IC > 0.5，正常模型 IC 在合理区间；
- [ ] F0–G1 消融完整；
- [ ] 指标含 RankIC/AUC/Brier/回测；
- [ ] SHAP 或门控权重解释 KiT 与文本贡献；
- [ ] `/predict` 与前端展示不可用时不造假；
- [ ] API Key 未入库；
- [ ] `analysis.md`、`metrics.json`、`preds.parquet` 可复现。

---

## 14. 一句话总结

路径 C 不是“把新闻和 KiT 拼在一起”，而是：

> 在严格的 PIT 对齐下，把 KiT 生成路径压缩为收益/波动/分位统计，把文本压缩为带时间衰减的情绪/事件/置信度特征，把盘面压缩为 OHLCV 衍生特征，再通过可解释的门控融合模型预测收益方向与幅度，并用滚动 RankIC/AUC/Brier 和 A 股全成本回测证明每个模态的增量价值。
