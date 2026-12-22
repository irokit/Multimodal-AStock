"""Bridge official KiT NPZ exports to the Report 5 path-statistics interface.

The upstream ``eval/infer_for_pred.py`` writes ``pred_close`` [K,Lh],
``pred_open/high/low/volume``, ``prev_close`` and ``act_ohlcv``.  The report
engine (``kit_engine.summarize_paths``) expects ``log_rets`` [K,Lh] and
``cum_close_paths`` [K,Lh] (cumulative *price*, not return).  This module

* converts either upstream NPZs or already-converted NPZs into that shape,
* records provenance (anchor, seed, condition source, adapter version/hash), and
* provides paired baseline/controlled summaries on identical anchors.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


def convert_kit_npz(src: str | Path, dst: str | Path,
                    meta: Optional[dict] = None) -> dict:
    """Convert an upstream KiT NPZ to log_rets / cum_close_paths for the report.

    Returns a metadata dict describing the conversion.  Uses the anchor
    ``prev_close`` so cumulative prices are anchored at the last history close,
    and computes per-step log returns from consecutive closes.
    """
    with np.load(src, allow_pickle=False) as data:
        files = set(data.files)
        if {"log_rets", "cum_close_paths"}.issubset(files):
            # already converted; copy through with metadata
            log_rets = np.asarray(data["log_rets"], dtype=np.float64)
            prices = np.asarray(data["cum_close_paths"], dtype=np.float64)
            prev_close = float(data["prev_close"]) if "prev_close" in files else None
        elif "pred_close" in files:
            close = np.asarray(data["pred_close"], dtype=np.float64)
            if close.ndim != 2 or close.shape[1] < 2:
                raise ValueError("pred_close must be [K,Lh] with Lh>=2")
            prev_close = float(data["prev_close"])
            if not np.isfinite(prev_close) or prev_close <= 0:
                raise ValueError("prev_close must be finite and positive")
            prices = np.concatenate(
                [np.full((close.shape[0], 1), prev_close), close], axis=1)
            log_rets = np.diff(np.log(prices), axis=1)
        else:
            raise ValueError(f"{src} has neither pred_close nor log_rets/cum_close_paths")
    # geometric sanity checks
    if not np.all(np.isfinite(prices)) or np.any(prices <= 0):
        raise ValueError("close paths contain non-finite or non-positive prices")
    if not np.all(np.isfinite(log_rets)):
        raise ValueError("log returns contain non-finite values")
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, log_rets=log_rets.astype(np.float32),
                        cum_close_paths=prices.astype(np.float32),
                        prev_close=float(prev_close) if prev_close is not None else np.nan,
                        meta=json.dumps(meta or {}, ensure_ascii=False))
    return {"source": str(src), "destination": str(dst), "path_count": int(len(log_rets)),
            "horizon": int(log_rets.shape[1]), "prev_close": prev_close,
            "converted_at": str(np.datetime64("now")), "meta": meta or {}}


def summarize_pair(base_npz: str | Path, ctl_npz: str | Path) -> dict:
    """Paired comparison of baseline and controlled path distributions.

    Both NPZs must share the same K and Lh and be generated from the same
    anchor / seed / solver.  Reports delta distribution metrics and per-path
    terminal-return differences for paired bootstrap.
    """
    def load(p):
        with np.load(p, allow_pickle=False) as d:
            if not {"log_rets", "cum_close_paths"}.issubset(d.files):
                raise ValueError(f"{p}: missing log_rets/cum_close_paths; run convert_kit_npz first")
            return (np.asarray(d["log_rets"], dtype=np.float64),
                    np.asarray(d["cum_close_paths"], dtype=np.float64))
    lr0, cp0 = load(base_npz)
    lr1, cp1 = load(ctl_npz)
    if lr0.shape != lr1.shape:
        raise ValueError(f"shape mismatch: baseline {lr0.shape} vs controlled {lr1.shape}")
    r0, r1 = lr0.sum(1), lr1.sum(1)
    f0, f1 = cp0[:, -1], cp1[:, -1]
    q = lambda a: [float(x) for x in np.quantile(a, [0.05, 0.25, 0.5, 0.75, 0.95])]
    return {
        "baseline": {"mu_ret": float(r0.mean()), "sigma_vol": float(lr0.std(1, ddof=1).mean()),
                     "p_up": float((r0 > 0).mean()), "final_quantiles": q(f0)},
        "controlled": {"mu_ret": float(r1.mean()), "sigma_vol": float(lr1.std(1, ddof=1).mean()),
                       "p_up": float((r1 > 0).mean()), "final_quantiles": q(f1)},
        "paired": {"delta_mu": float((r1 - r0).mean()),
                   "delta_p_up": float(((r1 > 0).astype(float) - (r0 > 0)).mean()),
                   "path_terminal_diff": (r1 - r0).tolist(),
                   "n_paths": int(len(r0))},
    }
