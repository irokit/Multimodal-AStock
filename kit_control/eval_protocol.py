#!/usr/bin/env python
"""Strict rolling split, paired block bootstrap and distribution metrics.

Protocol
--------
* Splits are made on whole trading days; every instrument on a day goes to the
  same split.
* Each fold is expanding: train on everything before the validation block,
  validate on the next block, test on the block after that.
* An anchor is dropped from a split if its target window crosses into the next
  split, so no realised target ever leaks across splits.
* Inference is paired: baseline and controlled sampling share the same initial
  noise, so per-anchor CRPS differences are meaningful.
* Confidence intervals come from a paired block bootstrap whose blocks are
  trading days (whole days are resampled, preserving same-day dependence).

Sign convention: ``delta_crps = CRPS_ctl - CRPS_base``; negative = improvement.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass
class Fold:
    fold: int
    train: Tuple[str, str]      # inclusive date range
    val: Tuple[str, str]
    test: Tuple[str, str]


def make_rolling_folds(days: Sequence[str], n_folds: int = 3, warmup_frac: float = 0.4,
                       val_frac: float = 0.1, test_frac: float = 0.1) -> List[Fold]:
    """Expanding-window folds over sorted trading days."""
    days = sorted(pd.Timestamp(d).strftime("%Y-%m-%d") for d in days)
    n = len(days)
    n_val, n_test = max(1, int(n * val_frac)), max(1, int(n * test_frac))
    first = max(1, int(n * warmup_frac)) + n_val + n_test
    folds: List[Fold] = []
    start_test = first
    for i in range(n_folds):
        test_end = start_test + n_test
        if test_end > n:
            break
        val_end = start_test
        val_start = val_end - n_val
        train_end = val_start - 1
        folds.append(Fold(i, (days[0], days[train_end]),
                          (days[val_start], days[val_end - 1]),
                          (days[start_test], days[test_end - 1])))
        start_test = test_end
    return folds


def assign_split(anchor: str, horizon_days: int, fold: Fold,
                 calendar: Sequence[str]) -> Optional[str]:
    """Split of one anchor, dropping windows that cross into the next split."""
    cal = list(calendar)
    pos = np.searchsorted(cal, anchor)
    if pos >= len(cal) or cal[pos] != anchor:
        return None
    end_pos = min(pos + horizon_days, len(cal) - 1)
    window_end = cal[end_pos]
    for name, (lo, hi) in (("train", fold.train), ("val", fold.val), ("test", fold.test)):
        if lo <= anchor <= hi:
            return name if window_end <= hi else None
    return None


def block_bootstrap_ci(values: np.ndarray, blocks: np.ndarray, n_boot: int = 2000,
                       seed: int = 0, alpha: float = 0.05) -> Dict[str, float]:
    """Paired bootstrap over *blocks* (trading days) of per-anchor values."""
    rng = np.random.default_rng(seed)
    unique = np.unique(blocks)
    groups = {b: values[blocks == b] for b in unique}
    boot = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.choice(unique, size=len(unique), replace=True)
        boot[i] = np.concatenate([groups[b] for b in pick]).mean()
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(values.mean()), "lo": float(lo), "hi": float(hi),
            "p_improvement": float(np.mean(boot > 0)), "n_blocks": int(len(unique)),
            "n_anchors": int(len(values))}


def crps_sample(samples: np.ndarray, value: float) -> float:
    """Empirical CRPS of a finite sample ensemble against one observation."""
    s = np.sort(np.asarray(samples, dtype=np.float64))
    return float(np.abs(s - value).mean() - 0.5 * np.abs(s[:, None] - s[None, :]).mean())


def distribution_metrics(samples: np.ndarray, realised: float) -> Dict[str, float]:
    """CRPS, 90% interval coverage, width, interval score and quantiles."""
    s = np.sort(np.asarray(samples, dtype=np.float64))
    q05, q50, q95 = np.quantile(s, [0.05, 0.50, 0.95])
    alpha = 0.10
    interval = ((q95 - q05) + 2.0 / alpha * (q05 - realised) * (realised < q05)
                + 2.0 / alpha * (realised - q95) * (realised > q95))
    return {
        "crps": crps_sample(s, realised),
        "coverage": float(q05 <= realised <= q95),
        "width": float(q95 - q05),
        "interval_score": float(interval),
        "q05": float(q05), "q50": float(q50), "q95": float(q95),
        "mae": float(abs(s.mean() - realised)),
        "rmse": float(np.sqrt(np.mean((s - realised) ** 2))),
    }


TOLERANCE = {"nominal_coverage": 0.90, "min_coverage_margin": 0.10,
             "max_rmse_regression": 0.005}


def fold_pass(res: Dict, tol: Dict = TOLERANCE) -> bool:
    """A fold passes only if improvement is significant AND wins on >50% anchors.

    ``delta_crps = CRPS_ctl - CRPS_base`` (negative = better): require the
    block-bootstrap 95% CI upper bound < 0 and win_rate > 0.50.
    """
    d = res["delta_crps"]
    return bool(
        d["hi"] < 0.0
        and res["win_rate"] > 0.50
        and res["coverage_ctl"] >= tol["nominal_coverage"] - tol["min_coverage_margin"]
        and (res["rmse_ctl"] - res["rmse_base"]) <= tol["max_rmse_regression"]
    )
