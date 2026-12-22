#!/usr/bin/env python
"""Reproducible, strictly PIT text-feature pipeline for KiT control.

Rebuilds ``sentiment_per_stock_clean_dual.parquet`` (and optionally the
exponential-memory table) from the scored dual-anchor text corpus, restoring
the cleaning / weighting / debiasing steps that were previously only applied
by ad-hoc scripts:

1. **Short-text filter**: drop comment/guba/news rows with < ``--min-chars``
   Chinese/alphanumeric characters (default 5); keep announcement body rows
   (they are short by nature) because they enter the 30% event component.
2. **Event grouping**: one announcement + all of its comments becomes a single
   event with ``s_event = 0.3 * mean(s_ann) + 0.7 * mean(s_comments)``;
   when either side is missing the available side carries the full weight.
3. **Expanding-window source debiasing**: for each source, subtract its
   cumulative mean ``mu_source(t)`` computed on strictly earlier anchors
   (never including the current anchor or any future one), then divide by the
   cumulative std (floored at ``--min-std``).  This removes the strong positive
   baseline of research (+0.956), news (+0.151) and guba (+0.098) without
   leaking future information.
4. **Dual-anchor trading-day grid**: text published <= 11:30 joins the morning
   anchor, (11:30, 15:00] joins the afternoon anchor, later text rolls forward
   to the next trading day at 11:30 (``kit_v1.data.calendar.load_trading_days``).
5. **Per-stock per-anchor aggregation**: weighted mean of debiased ``s_k``,
   count, disagreement (std), and most recent title.

PIT guarantee: ``build_features(texts, anchor_grid)`` is a pure function of
``texts`` and the trading calendar.  Perturbing or deleting any text at anchor
``T`` can only change outputs at anchors ``>= T``; ``test_pit_future_invariance``
asserts this explicitly.

Run::

  python -m kit_control.build_text_features \
      --texts kit_runtime/data/context/sentiment_texts_scored_dual.parquet \
      --out kit_runtime/data/context/sentiment_per_stock_clean_dual.parquet \
      --memory-out kit_runtime/data/context/sentiment_per_stock_mem7d.parquet
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kit_control.paths import CONTEXT_DIR, DATA_DIR, ensure_kit_importable  # noqa: E402

ensure_kit_importable()
from kit_v1.data.calendar import load_trading_days  # noqa: E402

AM = pd.Timedelta("11:30:00")
PM = pd.Timedelta("15:00:00")
ANNOUNCEMENT = "eastmoney_announcement"
COMMENT = "eastmoney_announcement_comment"
COMMENT_SOURCES = (COMMENT, "eastmoney_guba")
MIN_STD = 0.05
ANNOUNCEMENT_WEIGHT = 0.30
COMMENT_WEIGHT = 0.70


def dual_anchor_grid(calendar: Iterable[str | pd.Timestamp]) -> pd.DatetimeIndex:
    """11:30 and 15:00 anchors for each trading day in ``calendar``."""
    days = pd.DatetimeIndex(pd.to_datetime(list(calendar)))
    return pd.DatetimeIndex(np.sort((days.to_numpy(dtype="datetime64[ns]")[:, None]
                                     + np.array([AM.to_timedelta64(), PM.to_timedelta64()])).reshape(-1)))


def snap_to_dual_anchors(published: pd.Series, calendar: Iterable[str | pd.Timestamp]) -> pd.DataFrame:
    """Forward-only snap to the next 11:30 / 15:00 trading-day anchor.

    ``published <= 11:30`` on trading day d joins d@11:30;
    ``11:30 < published <= 15:00`` joins d@15:00;
    later publication rolls to the next trading day's 11:30 anchor.
    Weekend/holiday publication rolls to the next trading day's 11:30.
    Publication with no future anchor in ``calendar`` is dropped (never backfilled).
    """
    grid = dual_anchor_grid(calendar)
    ts = pd.to_datetime(published, errors="coerce").to_numpy(dtype="datetime64[ns]")
    g = grid.to_numpy(dtype="datetime64[ns]")
    idx = np.searchsorted(g, ts, side="left")
    valid = (idx < len(g)) & ~pd.isna(ts)
    anchor = np.full(len(ts), np.datetime64("NaT"), dtype="datetime64[ns]")
    anchor[valid] = g[idx[valid]]
    slot = np.full(len(ts), None, dtype="object")
    is_pm = (anchor[valid] - anchor[valid].astype("datetime64[D]").astype("datetime64[ns]")) == PM.to_timedelta64()
    s = np.full(int(valid.sum()), "am", dtype="object")
    s[is_pm] = "pm"
    slot[valid] = s
    return pd.DataFrame({"anchor": pd.to_datetime(anchor), "anchor_slot": slot}, index=published.index)


def filter_short_texts(texts: pd.DataFrame, min_chars: int = 5) -> pd.DataFrame:
    """Drop short comments/guba/news; announcement bodies are exempt."""
    s = texts["text"].astype(str).str.strip()
    char_len = s.str.count(r"[\u4e00-\u9fffA-Za-z0-9]")
    keep = (texts["source"] == ANNOUNCEMENT) | (char_len >= min_chars)
    return texts.loc[keep].copy()


def _event_key(df: pd.DataFrame) -> pd.Series:
    """Announcement + its comments share one event key (url or stock+day fallback)."""
    ann = df["source"] == ANNOUNCEMENT
    key = pd.Series("", index=df.index, dtype="object")
    if "url" in df.columns:
        u = df.loc[ann, "url"].astype(str).str.strip()
        key.loc[ann] = np.where(u.isin(("", "nan", "None")), "", u)
    pub = pd.to_datetime(df["published_at"], errors="coerce")
    base = df["stock_code"].astype(str) + "|" + pub.dt.strftime("%Y-%m-%d") + "|"
    return (base + key).reset_index(drop=True)


def group_events(texts: pd.DataFrame, score_col: str = "s_k") -> pd.DataFrame:
    """Collapse each announcement + its comment thread into one 30/70 event.

    Fully vectorised over (stock_code, anchor, event_key) groups; 30/70
    announcement/comment weighting applies when both sides exist, otherwise
    the available side carries full weight.
    """
    ann = texts[texts["source"] == ANNOUNCEMENT]
    com = texts[texts["source"].isin(COMMENT_SOURCES)]
    other = texts[~texts["source"].isin((ANNOUNCEMENT,) + COMMENT_SOURCES)]

    blocks = []
    if len(ann) or len(com):
        ev = pd.concat([ann, com], ignore_index=True)
        ev["event_key"] = _event_key(ev)
        ev["pub_at"] = pd.to_datetime(ev["published_at"], errors="coerce")
        ev["is_ann"] = (ev["source"] == ANNOUNCEMENT).astype(np.float64)
        ev["is_com"] = ev["source"].isin(COMMENT_SOURCES).astype(np.float64)
        sc = pd.to_numeric(ev[score_col], errors="coerce").fillna(0.0)
        ev["s_ann"] = np.where(ev["is_ann"] > 0, sc, 0.0)
        ev["s_com"] = np.where(ev["is_com"] > 0, sc, 0.0)
        ev["sq_com"] = ev["s_com"] ** 2
        ev["title_ann"] = np.where(ev["is_ann"] > 0, ev["title"].astype(str), "")
        ev["title_com"] = np.where(ev["is_com"] > 0, ev["title"].astype(str), "")
        ev["pub_ann"] = np.where(ev["is_ann"] > 0, ev["pub_at"], pd.NaT)
        g = ev.groupby(["stock_code", "anchor", "event_key"], as_index=False, sort=False).agg(
            n_ann=("is_ann", "sum"), n_com=("is_com", "sum"),
            mean_ann=("s_ann", "mean"), mean_com=("s_com", "mean"),
            sq_com=("sq_com", "sum"),
            title_ann=("title_ann", "last"), title_com=("title_com", "last"),
            pub_ann=("pub_ann", "max"), published_at=("pub_at", "min"))
        both = (g["n_ann"] > 0) & (g["n_com"] > 0)
        g[score_col] = np.nan_to_num(np.where(
            both, ANNOUNCEMENT_WEIGHT * g["mean_ann"] + COMMENT_WEIGHT * g["mean_com"],
            np.where(g["n_com"] > 0, g["mean_com"], g["mean_ann"])), nan=0.0)
        g["n_raw"] = (g["n_ann"] + g["n_com"]).astype(int)
        mu_com = np.divide(g["sq_com"], g["n_com"], out=np.zeros(len(g)), where=g["n_com"] > 1)
        var_com = np.where(g["n_com"] > 1, np.maximum(mu_com - g["mean_com"] ** 2, 0.0), 0.0)
        # Correct sample variance for n>1: ddof=1 scaling
        g["disagreement"] = np.where(g["n_com"] > 1,
                                     np.sqrt(var_com * g["n_com"] / (g["n_com"] - 1)), 0.0)
        g["title"] = np.where(g["n_ann"] > 0, g["title_ann"], g["title_com"])
        g["source"] = "event_30_70"
        blocks.append(g[["stock_code", "anchor", "source", score_col, "n_raw",
                         "disagreement", "title", "published_at"]])
    if len(other):
        o = other.copy().reset_index(drop=True)
        o[score_col] = pd.to_numeric(o[score_col], errors="coerce").fillna(0.0).astype(float)
        o["n_raw"] = 1
        o["disagreement"] = 0.0
        blocks.append(o[["stock_code", "anchor", "source", score_col, "n_raw",
                         "disagreement", "title", "published_at"]])
    return pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame(
        columns=["stock_code", "anchor", "source", score_col, "n_raw",
                 "disagreement", "title", "published_at"])


def expand_debias(texts: pd.DataFrame, min_std: float = MIN_STD) -> pd.DataFrame:
    """Expanding-window per-source standardisation using strictly prior anchors.

    Every row at anchor T is normalised using the running mean/std of the same
    source over rows with ``anchor < T`` (minimum 30 prior rows).  Implemented
    with prefix sums over contiguous (source, anchor) blocks: O(n log n), no
    look-ahead and no Python loop over rows.
    """
    out = texts.copy()
    out["anchor"] = pd.to_datetime(out["anchor"])
    s = pd.to_numeric(out["s_k"], errors="coerce").fillna(0.0).astype(np.float64)
    out["s_k"] = s
    order = np.lexsort((out["anchor"].to_numpy(dtype="datetime64[ns]"),
                        out["source"].to_numpy(dtype="object")))
    src = out["source"].to_numpy(dtype="object")[order]
    anc = out["anchor"].to_numpy(dtype="datetime64[ns]")[order]
    x = s.to_numpy(dtype=np.float64)[order]
    # Block id for each (source, anchor) run
    start = np.empty(len(order), dtype=bool)
    start[0] = True
    start[1:] = (src[1:] != src[:-1]) | (anc[1:] != anc[:-1])
    blk = np.cumsum(start) - 1
    n_blk = int(blk[-1]) + 1
    cnt = np.bincount(blk, minlength=n_blk).astype(np.float64)
    sx = np.bincount(blk, weights=x, minlength=n_blk)
    sx2 = np.bincount(blk, weights=x * x, minlength=n_blk)
    cum_n = np.concatenate([[0.0], np.cumsum(cnt)])[:-1]     # prior rows in same source
    cum_x = np.concatenate([[0.0], np.cumsum(sx)])[:-1]
    cum_x2 = np.concatenate([[0.0], np.cumsum(sx2)])[:-1]
    src_change = np.empty(n_blk, dtype=bool)
    src_change[0] = True
    src_change[1:] = src[np.flatnonzero(start)[1:]] != src[np.flatnonzero(start)[:-1]]
    # Reset cumulative stats whenever source changes
    reset = np.cumsum(src_change) - 1
    first_of_src = np.flatnonzero(src_change)
    base_n = np.where(src_change[cum_n.astype(int)] if False else False, 0.0, 0.0)
    # Compute prior stats per block by subtracting prefix of previous block within same source
    prev = np.arange(n_blk) - 1
    prior_n = np.zeros(n_blk, dtype=np.float64)
    prior_x = np.zeros(n_blk, dtype=np.float64)
    prior_x2 = np.zeros(n_blk, dtype=np.float64)
    keep = (~src_change) & (prev >= 0)
    prior_n[keep] = cum_n[prev[keep]] - cum_n[reset[prev[keep]]] + cnt[reset[prev[keep]]]
    prior_x[keep] = cum_x[prev[keep]] - cum_x[reset[prev[keep]]] + sx[reset[prev[keep]]]
    prior_x2[keep] = cum_x2[prev[keep]] - cum_x2[reset[prev[keep]]] + sx2[reset[prev[keep]]]
    mu = np.divide(prior_x[blk], prior_n[blk], out=np.zeros(len(order)), where=prior_n[blk] > 0)
    var = np.maximum(np.divide(prior_x2[blk], prior_n[blk], out=np.zeros(len(order)),
                               where=prior_n[blk] > 0) - mu * mu, 0.0)
    sd = np.maximum(np.sqrt(var), min_std)
    deb = np.where(prior_n[blk] >= 30, np.clip((x - mu) / sd, -3.0, 3.0), x)
    out["s_debiased"] = np.empty(len(out), dtype=np.float64)
    out["s_debiased"].to_numpy()[order] = deb
    return out


def build_features(texts: pd.DataFrame, calendar: Iterable[str | pd.Timestamp],
                   min_chars: int = 5, source_debias: bool = True,
                   min_std: float = MIN_STD) -> pd.DataFrame:
    """Full deterministic PIT pipeline from raw scored texts to per-stock features."""
    df = texts.copy()
    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce")
    df["s_k"] = pd.to_numeric(df["s_k"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["published_at", "stock_code"])
    df = filter_short_texts(df, min_chars=min_chars)
    snapped = snap_to_dual_anchors(df["published_at"], calendar)
    if "anchor" in df.columns:
        df = df.drop(columns=["anchor", "anchor_slot"], errors="ignore")
    df = pd.concat([df.reset_index(drop=True), snapped.reset_index(drop=True)], axis=1)
    df = df.dropna(subset=["anchor"])
    if source_debias:
        df = expand_debias(df, min_std=min_std)
        score_col = "s_debiased"
    else:
        score_col = "s_k"
    events = group_events(df, score_col=score_col)
    # Final per-stock per-anchor aggregation over event-level debiased scores,
    # weighted by log1p(n_raw) but neutral events (|s| < 1e-9) do not dominate.
    events["w"] = np.log1p(pd.to_numeric(events["n_raw"], errors="coerce").fillna(1.0).astype(float))
    events["ws"] = pd.to_numeric(events[score_col], errors="coerce").fillna(0.0) * events["w"]
    events["disagreement"] = pd.to_numeric(events["disagreement"], errors="coerce").fillna(0.0)
    events["title"] = events["title"].astype(str)
    agg = (events.groupby(["stock_code", "anchor"], as_index=False)
           .agg(ws=("ws", "sum"), w=("w", "sum"),
                n_news=("n_raw", "sum"), disagreement=("disagreement", "mean"),
                title=("title", "last")))
    agg["S"] = np.divide(agg["ws"], agg["w"], out=np.zeros(len(agg)), where=agg["w"] > 0)
    agg = agg[["stock_code", "anchor", "S", "n_news", "disagreement", "title"]]
    # Cross-sectional rank normalisation -> S in (-1, 1) comparable across anchors
    rank = agg.groupby("anchor")["S"].rank(pct=True, method="average")
    agg["S"] = np.where(agg["S"].abs() < 1e-9, 0.0, 2.0 * (rank - 0.5)).astype(float)
    return agg.sort_values(["stock_code", "anchor"]).reset_index(drop=True)


def test_pit_future_invariance() -> None:
    """Perturbing texts at T must not alter features at anchors < T."""
    cal = pd.bdate_range("2025-01-01", periods=20).strftime("%Y-%m-%d")
    texts = pd.DataFrame({
        "stock_code": ["000001"] * 4,
        "published_at": ["2025-01-02 09:00", "2025-01-05 10:00",
                         "2025-01-10 13:00", "2025-01-15 16:00"],
        "title": ["t1", "t2", "t3", "t4"],
        "text": ["公司发布利好公告业绩大幅增长", "公司发布利好公告业绩大幅增长",
                 "公司发布利空公告业绩大幅下滑", "公司发布利空公告业绩大幅下滑"],
        "source": ["eastmoney_guba", "eastmoney_announcement",
                   "eastmoney_announcement_comment", "eastmoney_news"],
        "url": ["", "u1", "u1", ""],
        "s_k": [0.5, 0.2, -0.8, -0.4],
    })
    # A neutral second stock makes the cross-sectional rank informative.
    neutral = pd.DataFrame({
        "stock_code": ["000002"] * 4,
        "published_at": ["2025-01-02 09:00", "2025-01-05 10:00",
                         "2025-01-10 13:00", "2025-01-15 16:00"],
        "title": ["n1", "n2", "n3", "n4"],
        "text": ["公司发布例行公告业绩大幅增长"] * 4,
        "source": ["eastmoney_guba"] * 4,
        "url": [""] * 4,
        "s_k": [0.0] * 4,
    })
    texts = pd.concat([texts, neutral], ignore_index=True)
    base = build_features(texts, cal)
    cut = pd.Timestamp("2025-01-10 15:00")
    changed = texts.copy()
    changed.loc[changed["published_at"] == "2025-01-10 13:00", "s_k"] = +0.9
    changed = pd.concat([changed, pd.DataFrame({
        "stock_code": ["000001"], "published_at": ["2025-01-15 09:00"],
        "title": ["future"], "text": ["未来新增利空消息冲击股价"],
        "source": ["eastmoney_news"], "url": [""], "s_k": [-1.0],
    })], ignore_index=True)
    new = build_features(changed, cal)
    before_b = base[base["anchor"] < cut].reset_index(drop=True)
    before_n = new[new["anchor"] < cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(before_b, before_n)
    # The perturbed anchor itself must change
    b1 = base.loc[(base["anchor"] == cut) & (base["stock_code"] == "000001"), "S"].to_numpy()
    n1 = new.loc[(new["anchor"] == cut) & (new["stock_code"] == "000001"), "S"].to_numpy()
    assert not np.allclose(b1, n1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--texts", type=Path,
                    default=CONTEXT_DIR / "sentiment_texts_scored_dual.parquet")
    ap.add_argument("--out", type=Path,
                    default=CONTEXT_DIR / "sentiment_per_stock_clean_dual.parquet")
    ap.add_argument("--memory-out", type=Path, default=None)
    ap.add_argument("--tau-days", type=float, default=7.0)
    ap.add_argument("--min-chars", type=int, default=5)
    ap.add_argument("--no-debias", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        test_pit_future_invariance()
        print("[PIT] future-invariance test passed")
        return
    texts = pd.read_parquet(args.texts)
    cal = load_trading_days(DATA_DIR / "trade_dates.csv")
    feats = build_features(texts, cal, min_chars=args.min_chars,
                           source_debias=not args.no_debias)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(args.out, index=False)
    print(f"[text] {len(texts)} scored rows -> {len(feats)} per-stock anchor rows -> {args.out}")
    if args.memory_out:
        from kit_control.exponential_memory import build_memory_table
        mem = build_memory_table(feats, tau_days=args.tau_days)
        mem.to_parquet(args.memory_out, index=False)
        print(f"[text] memory tau={args.tau_days}d -> {len(mem)} rows -> {args.memory_out}")


if __name__ == "__main__":
    main()
