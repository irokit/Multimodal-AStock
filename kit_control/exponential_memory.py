#!/usr/bin/env python
"""PIT exponential-memory text aggregates for KiT control.

Instead of querying only the most recent per-stock text row (a step function),
every text record k with anchor t_k <= T contributes with weight
``exp(-(T - t_k) / tau_days)``.  This produces smooth, strictly PIT
semi-decaying aggregates across anchors:

    S_eff(T)  = sum w_k S_k / sum w_k
    N_eff(T)  = sum w_k n_k
    D_eff(T)  = sum w_k disagreement_k / sum w_k
    A_eff(T)  = sum w_k log1p(n_k) / sum w_k

Output columns match ``sentiment_per_stock_clean_dual.parquet`` so
StockSentiment, every control signal builder and ablation_single_fold work
unchanged.  The 11:30 / 15:00 dual-anchor grid of the input is preserved;
query timestamps are snapped forward-only to that grid so no text is ever
evaluated before its publication anchor.
"""
from __future__ import annotations

import argparse
from typing import Callable, Optional
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CONTEXT_DIR = Path(__file__).resolve().parents[1] / "kit_runtime" / "data" / "context"
DAY_NS = 86_400 * 10**9
MAX_LOG_LAG = 24.0  # exp(-24) ~ 4e-11; negligible tail is truncated for stability


def build_memory_table(sent: pd.DataFrame, tau_days: float = 7.0,
                       cross_section: bool = True,
                       half_life_days: float | None = None,
                       tau_of: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = None) -> pd.DataFrame:
    """Compute PIT exponential-moving aggregates on the dual-anchor grid.

    ``tau_days`` is the e-folding time: a record's weight halves every
    ``tau_days * ln 2`` days.  ``half_life_days`` is accepted as an alias.
    ``tau_of(S, n, disagreement)`` optionally returns a per-record e-folding
    time in days, enabling strength-dependent memory (strictly PIT because it
    only depends on the record's own content, never on future data).
    """
    if half_life_days is not None:
        tau_days = float(half_life_days) / np.log(2.0)
    tau_days = float(tau_days)
    if tau_days <= 0:
        raise ValueError("tau_days / half_life_days must be positive")
    tau_ns = tau_days * DAY_NS
    cutoff_ns = MAX_LOG_LAG * tau_ns

    df = sent.copy()
    df["anchor"] = pd.to_datetime(df["anchor"])
    for col in ("S", "n_news", "disagreement"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    df = df.sort_values(["stock_code", "anchor"]).reset_index(drop=True)

    # Complete dual-anchor grid (11:30 / 15:00) across the input date range.
    grid_days = pd.DatetimeIndex(pd.to_datetime(df["anchor"]).dt.normalize().unique()).sort_values()
    slots = np.array([pd.Timedelta("11:30:00"), pd.Timedelta("15:00:00")], dtype="timedelta64[ns]")
    grid = np.sort((grid_days.to_numpy(dtype="datetime64[ns]")[:, None] + slots).reshape(-1))
    grid = grid[grid >= df["anchor"].min()]
    day_ns = grid.astype("int64")

    out_rows = []
    for code, sub in df.groupby("stock_code", sort=False):
        ts = pd.to_datetime(sub["anchor"]).to_numpy(dtype="datetime64[ns]").astype("int64")
        S = sub["S"].to_numpy(dtype=np.float64)
        n = sub["n_news"].to_numpy(dtype=np.float64)
        dis = sub["disagreement"].to_numpy(dtype=np.float64)
        att = np.log1p(n)
        tau_row_ns = (tau_of(S, n, dis) * DAY_NS if tau_of is not None
                      else np.full(len(ts), tau_ns, dtype=np.float64))
        cutoff_row_ns = MAX_LOG_LAG * tau_row_ns
        max_cutoff_ns = float(np.max(cutoff_row_ns))
        title_at = sub["title"].astype(str).to_numpy() if "title" in sub.columns else np.array([""] * len(sub))

        pos = np.searchsorted(ts, day_ns, side="right")
        W = np.zeros(len(day_ns), dtype=np.float64)
        S_eff = np.zeros(len(day_ns), dtype=np.float64)
        N_eff = np.zeros(len(day_ns), dtype=np.float64)
        D_eff = np.zeros(len(day_ns), dtype=np.float64)
        A_eff = np.zeros(len(day_ns), dtype=np.float64)

        # Vectorised over grid rows in chunks; per row only records within
        # [T - cutoff_ns, T] contribute, so weights are exp(-lag/tau) <= 1.
        for start in range(0, len(day_ns), 512):
            end = min(start + 512, len(day_ns))
            T = day_ns[start:end]
            p = pos[start:end]
            lo = np.searchsorted(ts, T - max_cutoff_ns, side="left")
            width = int(np.max(p - lo)) if len(p) else 0
            if width <= 0:
                continue
            idx = p[:, None] - 1 - np.arange(width)[None, :]  # [b, width], newest first
            valid = idx >= lo[:, None]
            idx_safe = np.clip(idx, 0, len(ts) - 1)
            lag = np.clip(T[:, None] - ts[idx_safe], 0, None)
            tau_sel = tau_row_ns[idx_safe]
            w = np.where(valid & (lag <= cutoff_row_ns[idx_safe]),
                         np.exp(-lag / tau_sel), 0.0)
            denom = w.sum(axis=1)
            W[start:end] = denom
            S_eff[start:end] = np.divide((w * S[idx_safe]).sum(axis=1), denom,
                                         out=np.zeros(end - start), where=denom > 0)
            N_eff[start:end] = np.divide((w * n[idx_safe]).sum(axis=1), denom,
                                         out=np.zeros(end - start), where=denom > 0)
            D_eff[start:end] = np.divide((w * dis[idx_safe]).sum(axis=1), denom,
                                         out=np.zeros(end - start), where=denom > 0)
            A_eff[start:end] = np.divide((w * att[idx_safe]).sum(axis=1), denom,
                                         out=np.zeros(end - start), where=denom > 0)

        # Age of the most recent text: still PIT, used by hard freshness gates.
        age_days = np.where(pos > 0, (day_ns - ts[np.maximum(pos - 1, 0)]) / DAY_NS, np.nan)
        title = np.where(pos > 0, title_at[np.maximum(pos - 1, 0)], "")

        out_rows.append(pd.DataFrame({
            "stock_code": code,
            "anchor": pd.to_datetime(day_ns),
            "S": S_eff,
            "n_news": N_eff,
            "disagreement": D_eff,
            "title": title,
            "age_days": age_days,
            "attention_eff": A_eff,
            "memory_weight": W,
        }))

    out = pd.concat(out_rows, ignore_index=True)
    out = out.sort_values(["stock_code", "anchor"]).reset_index(drop=True)
    if cross_section:
        # Cross-sectional rank of S at every memory anchor; zeros map to 0.
        rank = out.groupby("anchor")["S"].rank(pct=True, method="average")
        out["S"] = np.where(out["S"].abs() < 1e-9, 0.0, 2.0 * (rank - 0.5)).astype(float)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sent", type=Path,
                    default=CONTEXT_DIR / "sentiment_per_stock_clean_dual.parquet")
    ap.add_argument("--out", type=Path,
                    default=CONTEXT_DIR / "sentiment_per_stock_mem7d.parquet")
    ap.add_argument("--tau-days", type=float, default=7.0)
    ap.add_argument("--half-life-days", type=float, default=None)
    ap.add_argument("--tau-weak", type=float, default=None,
                    help="e-folding days for |S|=0 records (adaptive kernel)")
    ap.add_argument("--tau-strong", type=float, default=None,
                    help="e-folding days for |S|=1 records (adaptive kernel)")
    ap.add_argument("--no-cross-section", action="store_true")
    args = ap.parse_args()
    sent = pd.read_parquet(args.sent)
    tau_of = None
    if args.tau_weak is not None or args.tau_strong is not None:
        tw = float(args.tau_weak if args.tau_weak is not None else args.tau_days)
        ts_ = float(args.tau_strong if args.tau_strong is not None else args.tau_days)
        tau_of = lambda S, n, dis: tw + (ts_ - tw) * np.clip(np.abs(S), 0.0, 1.0)
    mem = build_memory_table(sent, tau_days=args.tau_days,
                             half_life_days=args.half_life_days,
                             tau_of=tau_of,
                             cross_section=not args.no_cross_section)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mem.to_parquet(args.out, index=False)
    hl = args.tau_days * np.log(2) if args.half_life_days is None else args.half_life_days
    tag = (f"adaptive tau(|S|=0)={args.tau_weak or args.tau_days:.1f}d -> "
           f"tau(|S|=1)={args.tau_strong or args.tau_days:.1f}d"
           if tau_of is not None else f"tau={args.tau_days:.2f}d, half_life={hl:.2f}d")
    print(f"[memory] {len(sent)} source rows -> {len(mem)} grid rows, {tag}")
    print(f"[memory] wrote {args.out}")


if __name__ == "__main__":
    main()
