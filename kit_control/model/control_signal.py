#!/usr/bin/env python
"""Turn market context into a per-bar control table (Step-4 思路二, position B).

Given a window-level context vector (16 features from ``PitContext``) and the
horizon ``Lh``, produce::

    U[Lh, 5]   control values for (r_gap, r_body, r_up, r_dn, v)
    decay[Lh]  exp(-step / half_life_bars)
    S_ext      window polarity   [-1, 1]
    I_ext      impact intensity  [0, 1]
    D_ext      disagreement      [0, 1]

Design notes
------------
* With no context (all groups masked) every control value is exactly 0, so the
  generated path is bit-identical to the original KiT.
* Values are scaled to a fraction of the historical feature scale and squashed
  with ``tanh``, so a single strong news day cannot blow up the trajectory.
* The shape follows the Step-4 table: a fresh shock hits the first bar's gap
  and volume hardest, a persistent trend mostly moves the body, and high
  disagreement widens the shadows and volume.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

FEATURE_NAMES = ("r_gap", "r_body", "r_up", "r_dn", "v")

# PPT Step-4 p.16 的四类事件原型：每类对 5 个字段的权重不同。
# gap/body 是带方向的，影线和成交量是非负的，所以分开存。
EVENT_TEMPLATES: Dict[str, Dict[str, np.ndarray]] = {
    # 隔夜/盘前突发：首根跳空 + 成交量最明显，随后快速衰减
    "shock": {"signed": np.array([1.00, 0.35]), "unsigned": np.array([0.30, 0.30, 1.00])},
    # 持续趋势：主要作用于实体，衰减较慢
    "trend": {"signed": np.array([0.15, 1.00]), "unsigned": np.array([0.20, 0.20, 0.35])},
    # 多空分歧：影线 + 成交量变大，方向性减弱
    "disagreement": {"signed": np.array([0.10, 0.10]), "unsigned": np.array([1.00, 1.00, 0.80])},
    # 常规公告：弱影响，不应主导路径
    "routine": {"signed": np.array([0.20, 0.30]), "unsigned": np.array([0.20, 0.20, 0.30])},
}
_SHOCK_WORDS = ("中标", "合同", "收购", "重组", "业绩预", "预增", "扭亏", "战略合作",
                "获批", "处罚", "诉讼", "立案", "问询", "减持", "增持", "回购",
                "停牌", "风险警示", "退市", "仲裁", "冻结", "违规", "担保")
_TREND_WORDS = ("报告", "业绩", "经营", "调研", "投资者关系", "增持", "回购", "预增")


def classify_event(title: str) -> str:
    """把公告/新闻标题粗分成 PPT p.16 的四类事件原型。"""
    t = str(title or "")
    # 风险/突发词优先；纯“担保制度”等制度名不算突发
    if any(w in t for w in _SHOCK_WORDS) and "制度" not in t:
        return "shock"
    if any(w in t for w in _TREND_WORDS):
        return "trend"
    return "routine"


def mix_event_templates(event: str, D_ext: float) -> Tuple[np.ndarray, np.ndarray, str]:
    """返回 (signed[2], unsigned[3], event_name)；分歧高时混入 disagreement 原型。"""
    base = EVENT_TEMPLATES.get(event, EVENT_TEMPLATES["routine"])
    signed = np.array(base["signed"], dtype=np.float64)
    unsigned = np.array(base["unsigned"], dtype=np.float64)
    if D_ext > 0.1:
        dis = EVENT_TEMPLATES["disagreement"]
        w = float(np.clip(D_ext, 0.0, 1.0))
        signed = (1 - w) * signed + w * np.array(dis["signed"], dtype=np.float64)
        unsigned = (1 - w) * unsigned + w * np.array(dis["unsigned"], dtype=np.float64)
    return signed, unsigned, event

# maximum control magnitude as a fraction of one historical std of each feature
MAX_FRACTION: Dict[str, float] = {
    "r_gap": 0.8, "r_body": 0.8, "r_up": 0.5, "r_dn": 0.5, "v": 0.8,
}


@dataclass
class ControlSignal:
    U: np.ndarray          # [Lh, 5]
    decay: np.ndarray      # [Lh]
    S_ext: float
    I_ext: float
    D_ext: float
    half_life_bars: float
    groups: Dict[str, bool]

    def is_empty(self) -> bool:
        return bool(np.allclose(self.U, 0.0))


def window_scores(features: np.ndarray, mask: np.ndarray, quality: Optional[np.ndarray] = None,
                  slices: Optional[Dict[str, slice]] = None) -> Tuple[float, float, float]:
    """Extract (S_ext, I_ext, D_ext) from the 16-dim context vector.

    * S_ext: market tone, from sentiment mean (signed) plus policy/macro direction.
    * I_ext: impact intensity, from the magnitude of available signals.
    * D_ext: disagreement, from sentiment dispersion and the spread across groups.
    """
    if slices is None:
        slices = {"macro": slice(0, 4), "industry": slice(4, 8),
                  "policy": slice(8, 13), "sentiment": slice(13, 16)}
    q = np.ones_like(mask, dtype=np.float64) if quality is None else np.asarray(quality, dtype=np.float64)
    m = (np.asarray(mask) > 0.5).astype(np.float64) * np.clip(q, 0, 1)
    if m.sum() == 0:
        return 0.0, 0.0, 0.0

    sent = np.asarray(features[slices["sentiment"]], dtype=np.float64)
    pol = np.asarray(features[slices["policy"]], dtype=np.float64)
    mac = np.asarray(features[slices["macro"]], dtype=np.float64)

    s_mean = sent[0] if m[3] > 0 else 0.0
    s_std = sent[1] if m[3] > 0 else 0.0
    s_ext = math.tanh(1.5 * s_mean)
    policy_dir = math.tanh(0.3 * (pol.sum() - pol[4]) / max(1.0, pol.sum() + 1.0)) if m[2] > 0 else 0.0
    macro_dir = math.tanh(0.3 * float(mac[:3].mean())) if m[0] > 0 else 0.0
    S_ext = float(np.clip(0.7 * s_ext + 0.2 * policy_dir + 0.1 * macro_dir, -1, 1))

    # intensity: how much evidence is available and how strong it is
    I_ext = float(np.clip(np.average(np.abs([s_ext, policy_dir, macro_dir]),
                                    weights=[0.6, 0.25, 0.15]) * (m.mean() + 0.5), 0, 1))
    # disagreement: cross-sectional sentiment std + how much groups disagree in sign
    signs = [v for v, w in ((s_ext, m[3]), (policy_dir, m[2]), (macro_dir, m[0])) if w > 0]
    spread = float(np.std(signs)) if len(signs) > 1 else 0.0
    D_ext = float(np.clip(0.6 * math.tanh(abs(s_std)) + 0.4 * spread, 0, 1))
    return S_ext, I_ext, D_ext


def build_control_signal(features: np.ndarray, mask: np.ndarray, Lh: int,
                         quality: Optional[np.ndarray] = None,
                         feat_std: Optional[np.ndarray] = None,
                         half_life_bars: float = 8.0,
                         max_fraction: Optional[Dict[str, float]] = None,
                         slices: Optional[Dict[str, slice]] = None) -> ControlSignal:
    """Build the [Lh, 5] control table for one anchor."""
    max_fraction = max_fraction or MAX_FRACTION
    # 第 1 步：把 16 维窗口上下文压成三个整体数 (S_ext, I_ext, D_ext)
    S_ext, I_ext, D_ext = window_scores(features, mask, quality, slices)
    # 第 2 步：时间衰减权重，第 0 根为 1，之后按半衰期指数下降
    decay = np.exp(-np.arange(Lh, dtype=np.float64) / max(half_life_bars, 1e-6))
    # 第 3 步：展开为 [Lh,5] 的原始控制表
    U = _control_table(S_ext, I_ext, D_ext, Lh, decay, max_fraction)
    if feat_std is not None:
        # 可选：按每个特征的历史标准差缩放，使控制量处于“一个标准差”的量级
        U = U * np.asarray(feat_std, dtype=np.float64)[None, :]
    U = np.tanh(U)                                  # squash, never exceed one scale
    # 记录每个上下文组在锚点是否可用，便于日志与诊断
    m = {"macro": bool(mask[0] > 0.5), "industry": bool(mask[1] > 0.5),
         "policy": bool(mask[2] > 0.5), "sentiment": bool(mask[3] > 0.5)}
    return ControlSignal(U.astype(np.float32), decay, S_ext, I_ext, D_ext,
                         half_life_bars, m)


def _control_table(S_ext: float, I_ext: float, D_ext: float, Lh: int,
                   decay: np.ndarray, max_fraction: Dict[str, float]) -> np.ndarray:
    """Expand the window scores into the [Lh,5] raw control table."""
    # 5 列依次为 r_gap / r_body / r_up / r_dn / v
    U = np.zeros((Lh, len(FEATURE_NAMES)), dtype=np.float64)
    # 强度 = 证据大小，再被多空分歧打折：分歧越大，方向性推动越弱
    strength = I_ext * (1.0 - 0.5 * D_ext)        # disagreement damps the directional push
    direction = S_ext
    # 跳空：模拟隔夜/盘前冲击，集中在首根，且衰减最快（decay 的平方）
    U[:, 0] = max_fraction["r_gap"] * direction * strength * (decay ** 2)
    # 实体：代表持续趋势，衰减较慢（一次方）
    U[:, 1] = max_fraction["r_body"] * direction * strength * decay
    # 上影线：方向偏多时加宽上影；分歧也会同时加宽两侧
    U[:, 2] = max_fraction["r_up"] * (0.5 * max(direction, 0.0) + 0.5 * D_ext) * strength * decay
    # 下影线：方向偏空时加宽下影；分歧同样加宽
    U[:, 3] = max_fraction["r_dn"] * (0.5 * max(-direction, 0.0) + 0.5 * D_ext) * strength * decay
    # 成交量：方向强度与分歧共同放大
    U[:, 4] = max_fraction["v"] * (0.6 * abs(direction) + 0.4 * D_ext) * strength * decay
    return U


# ------------------------------------------------------- per-stock sentiment (position B)
def stock_sentiment_key(instrument_code: str) -> str:
    """'000042.SZ' -> '000042' (the sentiment tables store bare codes)."""
    # 情绪表用的是不带交易所后缀的 6 位代码，这里统一去掉后缀
    return str(instrument_code).split(".")[0]


class StockSentiment:
    """PIT lookup of per-stock news sentiment (S, n_news, disagreement).

    Reads ``sentiment_per_stock.parquet`` written by
    :mod:`kit_control.context_sources.sentiment`.  Only records whose anchor
    (15:00 close of the publication day) is ``<= T`` are used.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        # 每只股票一个元组：(锚点纳秒, S, n_news, disagreement, hist_n_med, hist_s_med)
        self.by_code: Dict[str, Tuple[np.ndarray, ...]] = {}
        if not self.path.exists():
            return
        df = pd.read_parquet(self.path)
        for code, sub in df.groupby("stock_code"):
            sub = sub.sort_values("anchor").reset_index(drop=True)
            ts = pd.to_datetime(sub["anchor"]).to_numpy(dtype="datetime64[ns]").astype("int64")
            S = sub["S"].to_numpy(dtype=np.float64)
            n = sub["n_news"].to_numpy(dtype=np.float64)
            dis = sub["disagreement"].fillna(0.0).to_numpy(dtype=np.float64)
            # 只用锚点之前的历史计算基线（expanding median），避免未来信息泄漏。
            # 取当前锚点之前最多 20 条记录，作为该股文本频率/情绪的“常态”。
            hist_n = np.empty(len(sub), dtype=np.float64)
            hist_s = np.empty(len(sub), dtype=np.float64)
            for i in range(len(sub)):
                lo = max(0, i - 20)
                hist_n[i] = np.median(n[lo:i]) if i > 0 else 1.0
                hist_s[i] = np.median(S[lo:i]) if i > 0 else 0.0
            self.by_code[str(code)] = (ts, S, n, dis, hist_n, hist_s,
                                       sub["title"].astype(str).to_numpy()
                                       if "title" in sub.columns else np.array([""] * len(sub)))

    def query(self, instrument_code: str, anchor: pd.Timestamp) -> Optional[Dict[str, float]]:
        # 代码格式统一：instrument 是 000042.SZ，情绪表里是 000042
        rec = self.by_code.get(stock_sentiment_key(instrument_code))
        if rec is None:
            return None
        ts, S, n, dis, hist_n, hist_s, titles = rec
        # PIT 核心：二分查找 <= anchor 的最后一条，绝不会读到未来
        pos = int(np.searchsorted(ts, int(pd.Timestamp(anchor).value), side="right")) - 1
        if pos < 0:
            return None
        return {"S": float(S[pos]), "n_news": float(n[pos]),
                "disagreement": float(dis[pos]),
                # 距该条记录已过多少天，用于时效衰减
                "age_days": float((int(pd.Timestamp(anchor).value) - int(ts[pos])) / (86_400 * 10**9)),
                # 该股自身的历史基线：用于相对强度和 ΔS（都是 PIT 的）
                "hist_n": float(hist_n[pos]), "hist_S": float(hist_s[pos]),
                "title": str(titles[pos])}


def build_signal_from_stock_sentiment(q: Optional[Dict[str, float]], Lh: int,
                                     half_life_bars: float = 8.0,
                                     max_fraction: Optional[Dict[str, float]] = None,
                                     max_age_days: float = 30.0) -> ControlSignal:
    """Per-stock sentiment -> [Lh,5] control table for position B/C.

    * direction  = 0.6*S + 0.4*(S - hist_S)，未做 tanh 饱和
    * intensity  = 相对历史文本密度的偏离 * 时效衰减
    * disagreement D_ext = clip(disagreement, 0, 1)
    """
    max_fraction = max_fraction or MAX_FRACTION
    decay = np.exp(-np.arange(Lh, dtype=np.float64) / max(half_life_bars, 1e-6))
    if q is None:
        # 没有新闻：全零控制表，B/C 通道退化为恒等变换（与原版 KiT 完全一致）
        return ControlSignal(np.zeros((Lh, len(FEATURE_NAMES)), dtype=np.float32), decay,
                             0.0, 0.0, 0.0, half_life_bars, {"sentiment": False})
    # ---- PIT 个股情绪 -> PPT p.16 的事件表 -------------------------------
    # FinBERT 的 S 在历史上约 83% 落在 ±0.01 内（研报/公告标题多为中性），
    # 所以用一个温和的软阈值把“接近零”和“有方向”分开，而不是 tanh 放大噪声。
    raw_S = float(q["S"])
    if abs(raw_S) < 0.01:
        direction = 0.0
    else:
        direction = float(np.clip(raw_S, -1.0, 1.0))
    I_ext = float(np.clip(0.20 + 0.25 * math.log1p(max(q["n_news"], 0.0)), 0.0, 1.0)
                  * math.exp(-q["age_days"] / max(max_age_days, 1e-6)))
    D_ext = float(np.clip(q["disagreement"], 0.0, 1.0))

    # 事件类型来自文本标题（如果有），默认按 routine 处理；分歧高时混入影线原型
    event = classify_event(q.get("title", ""))
    signed_w, unsigned_w, event = mix_event_templates(event, D_ext)

    # 按半衰期展开：shock 快衰减，trend 慢衰减，由事件类型决定而非固定模板
    half_life = {"shock": 4.0, "trend": 12.0, "disagreement": 8.0,
                 "routine": 6.0}.get(event, half_life_bars)
    decay = np.exp(-np.arange(Lh, dtype=np.float64) / max(half_life, 1e-6))

    U = np.zeros((Lh, len(FEATURE_NAMES)), dtype=np.float64)
    strength = I_ext * (1.0 - 0.5 * D_ext)
    U[:, 0] = signed_w[0] * direction * strength * (decay ** 2)
    U[:, 1] = signed_w[1] * direction * strength * decay
    U[:, 2] = unsigned_w[0] * (0.5 * max(direction, 0.0) + 0.5 * D_ext) * strength * decay
    U[:, 3] = unsigned_w[1] * (0.5 * max(-direction, 0.0) + 0.5 * D_ext) * strength * decay
    U[:, 4] = unsigned_w[2] * (0.5 * abs(direction) + 0.5 * D_ext) * strength * decay
    U = np.tanh(U)
    return ControlSignal(U.astype(np.float32), decay, direction, I_ext, D_ext,
                         half_life, {"sentiment": True, "event": event})


# ---------------------------------------------------------------------------
# v2: PIT attention / disagreement driven risk control table
#
# 离线 IC 诊断（2022-2026，纯新闻+研报）得到：
#   attention_surprise / n_eff / disagreement 对 20 日收益的 IC 分别为
#   -0.081 / -0.102 / -0.075，且月度 block bootstrap CI 不跨 0；
#   但方向性 S 的 IC 只有 -0.055，且逐年符号不稳定。
# 因此 v2 不再让 S 主导路径，而是把“关注度冲击 + 分歧”作为强度项、
# 把情绪方向降为调节项：高关注/高分歧意味着未来不确定性和波动更大，
# 方向只决定少量非对称，避免继续用公告中性情绪强行推涨跌。
# ---------------------------------------------------------------------------

def build_risk_control_signal(
        q: Optional[Dict[str, float]], Lh: int,
        half_life_bars: float = 8.0,
        s_weight: float = 0.35,
        risk_weight: float = 1.0,
        direction_weight: float = 1.0) -> ControlSignal:
    """Risk-oriented [Lh,5] table for B/C from PIT per-stock text features.

    Expected ``q`` keys from ``StockSentiment.query``:
    ``S, n_news, disagreement, age_days, hist_n``.
    All features are PIT by construction; no future text is read.
    """
    decay = np.exp(-np.arange(Lh, dtype=np.float64) / max(half_life_bars, 1e-6))
    if q is None:
        return ControlSignal(np.zeros((Lh, len(FEATURE_NAMES)), dtype=np.float32),
                             decay, 0.0, 0.0, 0.0, half_life_bars,
                             {"sentiment": False, "event": "none", "signal_version": "v2"})

    S = float(np.clip(q.get("S", 0.0), -1.0, 1.0))
    # Direction is deliberately damped: raw research sentiment is heavily
    # positive-saturated and announcement titles are mostly neutral.
    direction = s_weight * S if abs(S) >= 0.01 else 0.0

    n_news = max(float(q.get("n_news", 1.0)), 0.0)
    n_eff = n_news / (1.0 + abs(float(q.get("disagreement", 0.0))))
    attention = math.log1p(n_news)
    hist_n = max(float(q.get("hist_n", 1.0)), 0.0)
    attention_surprise = attention - math.log1p(hist_n)
    disagreement = float(np.clip(q.get("disagreement", 0.0), 0.0, 1.0))
    age = max(float(q.get("age_days", 0.0)), 0.0)
    freshness = math.exp(-age / 30.0)

    # Positive IC would imply high attention predicts higher returns; the observed
    # sign is negative, so we map elevated attention to *defensive* differences:
    # wider shadows / volume and a small negative drift when surprise is high.
    risk = risk_weight * float(np.clip(
        0.35 * max(attention_surprise, 0.0) +
        0.25 * math.log1p(n_eff) / 2.0 +
        0.40 * disagreement, 0.0, 1.0)) * freshness
    risk = max(risk, 0.05)  # a stale but present article still carries weak risk

    event = "disagreement" if disagreement > 0.25 else (
        "shock" if attention_surprise > 0.5 else "routine")
    signed_w, unsigned_w, event = mix_event_templates(event, disagreement)

    # Event template decay: shock decays quickly, disagreement/routine persist.
    half_life = {"shock": 4.0, "disagreement": 8.0,
                 "routine": 10.0}.get(event, half_life_bars)
    decay = np.exp(-np.arange(Lh, dtype=np.float64) / max(half_life, 1e-6))

    U = np.zeros((Lh, len(FEATURE_NAMES)), dtype=np.float64)
    drift = direction_weight * np.clip(direction - 0.5 * max(attention_surprise, 0.0), -1.0, 1.0)
    U[:, 0] = signed_w[0] * drift * risk * decay ** 2 if direction_weight else 0.0
    U[:, 1] = signed_w[1] * drift * risk * decay if direction_weight else 0.0
    # Shadows and volume are unsigned; this is where the text signal actually
    # has stable predictive power.
    U[:, 2] = unsigned_w[0] * risk * decay
    U[:, 3] = unsigned_w[1] * risk * decay
    U[:, 4] = unsigned_w[2] * risk * decay
    U = np.tanh(U)
    return ControlSignal(U.astype(np.float32), decay, direction, risk, disagreement,
                         half_life,
                         {"sentiment": True, "event": event,
                          "signal_version": "v2",
                          "attention_surprise": attention_surprise,
                          "n_eff": n_eff})


def build_factorized_control_signal(
        q: Optional[Dict[str, float]], Lh: int,
        half_life_bars: float = 8.0,
        dir_gain: float = 0.10, scale_gain: float = 1.00,
        floor_scale: float = 0.20) -> ControlSignal:
    """Decompose text conditioning into a *direction gate* and a *scale gate*.

    Motivation
    ----------
    The v2 ``build_risk_control_signal`` adds the same unsigned shadow/volume
    displacement to every sampled path.  A constant shift in ``r_up/r_dn/v``
    moves the *mean* of the distribution but does not widen its ensemble; at
    the same time KiT's 90% interval coverage is only ~0.75 (under-dispersed),
    so text control must modulate **uncertainty scale**, not just drift.

    This builder returns an ``ControlSignal`` whose ``U[:, :2]`` carries a
    small, agreement-gated directional displacement and whose ``decay`` field
    is replaced by a *per-anchor scale multiplier* encoded in
    ``groups["scale_gate"]``.  The two gates are strictly PIT functions of the
    anchor's own text features:

    * ``g_dir``  = agreement between text polarity ``S`` and the 5-day trend
      (supplied via ``q["trend_5d"]``), attenuated by ``1 - disagreement``;
      it is near zero when text and price trend disagree.
    * ``g_scale`` = elevated attention surprise + disagreement + |S|, which
      are the text signals with stable negative IC on 20-day returns and are
      proxies for predictive uncertainty.

    The caller applies ``scale_gate`` to the *path ensemble spread* (via a
    variance/velocity multiplier), while ``U`` injects only the small
    directional component.  No future information is used.
    """
    decay = np.exp(-np.arange(Lh, dtype=np.float64) / max(half_life_bars, 1e-6))
    if q is None:
        return ControlSignal(np.zeros((Lh, len(FEATURE_NAMES)), dtype=np.float32),
                             decay, 0.0, 0.0, 0.0, half_life_bars,
                             {"sentiment": False, "event": "none",
                              "signal_version": "factorized_v1",
                              "g_dir": 0.0, "g_scale": 0.0})

    S = float(np.clip(q.get("S", 0.0), -1.0, 1.0))
    dis = float(np.clip(q.get("disagreement", 0.0), 0.0, 1.0))
    n_news = max(float(q.get("n_news", 1.0)), 0.0)
    hist_n = max(float(q.get("hist_n", 1.0)), 0.0)
    surprise = max(math.log1p(n_news) - math.log1p(hist_n), 0.0)
    age = max(float(q.get("age_days", 0.0)), 0.0)
    freshness = math.exp(-age / 30.0)
    trend_5d = float(np.clip(q.get("trend_5d", 0.0), -1.0, 1.0))
    # Directional gate: only agree with the recent price trend, and only when
    # the text is not internally divisive.
    agree = 1.0 if trend_5d == 0 else float(np.sign(S) == np.sign(trend_5d))
    g_dir = float(np.clip(dir_gain * abs(S) * agree * (1.0 - dis) * freshness,
                          0.0, dir_gain))
    # Base widening corrects KiT's under-dispersion (90% coverage ~0.75);
    # text features modulate the *additional* conditional spread.
    g_scale = float(np.clip(floor_scale + scale_gain * (0.45 * min(surprise, 1.5) / 1.5
                                                        + 0.35 * dis
                                                        + 0.20 * abs(S)) * freshness,
                            0.0, floor_scale + scale_gain))

    U = np.zeros((Lh, len(FEATURE_NAMES)), dtype=np.float64)
    direction = np.sign(S) * g_dir * decay
    U[:, 0] = 0.30 * direction * decay
    U[:, 1] = 0.70 * direction
    U = np.tanh(U)
    return ControlSignal(U.astype(np.float32), decay, g_dir, g_scale, dis,
                         half_life_bars,
                         {"sentiment": True, "event": "factorized",
                          "signal_version": "factorized_v1",
                          "g_dir": g_dir, "g_scale": g_scale,
                          "attention_surprise": surprise})


def load_v3_norm(path: str | Path) -> Dict:
    """Load statistics written by ``kit_control.fit_v3_norm``."""
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if "quantiles" not in payload:
        raise ValueError(f"invalid v3 norm file: {path}")
    return payload


def _v3_rank(value: float, stats: Dict[str, float]) -> float:
    """Piecewise transform to a centred [-1,1] score using fixed quantiles.

    The quantiles are estimated on the training block only and are reused
    unchanged at validation/test time, so the transform is PIT safe.
    """
    v = float(value)
    lo, mid, hi = float(stats["p01"]), float(stats["p50"]), float(stats["p99"])
    if hi <= lo:
        return 0.0
    if v <= lo:
        return -1.0
    if v >= hi:
        return 1.0
    if v < mid:
        return -0.5 * (mid - v) / max(mid - lo, 1e-12)
    return 0.5 * (v - mid) / max(hi - mid, 1e-12)


def build_v3_signal(q: Optional[Dict[str, float]], Lh: int, norm: Dict,
                    max_age_days: Optional[float] = None) -> ControlSignal:
    """PIT-normalised v3 control table; does not change the embedding module."""
    max_age_days = float(norm.get("max_age_days", 90.0) if max_age_days is None else max_age_days)
    decay = np.exp(-np.arange(Lh, dtype=np.float64) / 8.0)
    if q is None or float(q.get("age_days", np.inf)) > max_age_days:
        return ControlSignal(np.zeros((Lh, len(FEATURE_NAMES)), dtype=np.float32),
                             decay, 0.0, 0.0, 0.0, 8.0,
                             {"sentiment": False, "event": "none",
                              "signal_version": "v3", "reason": "no_fresh_text"})

    qs = norm["quantiles"]
    s_n = _v3_rank(q.get("S", 0.0), qs["S"])
    n_n = _v3_rank(q.get("n_news", 1.0), qs["n_news"])
    d_n = _v3_rank(q.get("disagreement", 0.0), qs["disagreement"])

    # Keep the signed risk direction but remove the v2 low-risk floor and the
    # stale-text tail.  Direction is intentionally small; unsigned shape is the
    # reliable part of the offline IC.
    direction = float(np.clip(0.35 * s_n - 0.10 * n_n, -1.0, 1.0))
    # Control magnitude is gated by freshness, but the base risk is meaningful
    # even for a single fresh article: a fresh news item is an event, not a
    # no-op.  Quantile ranks only decide *relative* strength among fresh items.
    risk = float(np.clip(0.35 + 0.40 * max(n_n, 0.0) + 0.25 * max(d_n, 0.0), 0.0, 1.0))
    event = "disagreement" if d_n > 0.25 else (
        "shock" if n_n > 0.5 else "routine")
    signed_w, unsigned_w, event = mix_event_templates(event, max(0.0, d_n))
    half_life = {"shock": 4.0, "disagreement": 8.0, "routine": 10.0}[event]
    decay = np.exp(-np.arange(Lh, dtype=np.float64) / half_life)

    U = np.zeros((Lh, len(FEATURE_NAMES)), dtype=np.float64)
    scale = float(norm.get("feature_scale", 0.5))
    U[:, 0] = scale * signed_w[0] * direction * risk * decay ** 2
    U[:, 1] = scale * signed_w[1] * direction * risk * decay
    U[:, 2] = scale * unsigned_w[0] * risk * decay
    U[:, 3] = scale * unsigned_w[1] * risk * decay
    U[:, 4] = scale * unsigned_w[2] * risk * decay
    # Optional per-feature mask (norm["feature_mask"]): lets an experiment keep
    # only the directional features (r_gap, r_body) and zero the unsigned
    # uncertainty ones (r_up, r_dn, v), which are suspected of shrinking the
    # predictive interval.
    mask = norm.get("feature_mask")
    if mask is not None:
        U *= np.asarray(mask, dtype=np.float64).reshape(1, -1)
    U = np.tanh(U)
    return ControlSignal(U.astype(np.float32), decay, direction, risk, max(0.0, d_n),
                         half_life,
                         {"sentiment": True, "event": event,
                          "signal_version": "v3", "S_rank": s_n,
                          "n_rank": n_n, "D_rank": d_n})


def cf_weights(S_ext: float, I_ext: float, D_ext: float, hist_ret: float,
               w_min: float = 1.0, w_max: float = 3.5) -> Tuple[float, float]:
    """CFG weights from the Step-4 formula (w_id fixed at 1 for attribution).

    trend_align > 0 (news agrees with the recent trend, low disagreement) raises
    the history weight so paths concentrate; a big opposing shock pulls both
    weights back to 1 to keep the future possibilities open.
    """
    trend_align = math.copysign(1.0, hist_ret) * S_ext if hist_ret != 0 else 0.0
    w_hist = 1 + 1.5 * max(0.0, trend_align) * (1 - D_ext) - 0.8 * I_ext * (trend_align < 0)
    return 1.0, float(np.clip(w_hist, w_min, w_max))
