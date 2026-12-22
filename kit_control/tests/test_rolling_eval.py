"""Unit tests for the rolling splitter and paired block bootstrap."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kit_control.paths import ensure_kit_importable  # noqa: E402

ensure_kit_importable()

from kit_control.rolling_eval import (block_bootstrap_ci, assign_split,  # noqa: E402
                                     fold_pass, make_rolling_folds)


def _days(n: int) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-01", periods=n)]


def test_folds_are_disjoint_and_ordered():
    cal = _days(200)
    folds = make_rolling_folds(cal, n_folds=3, warmup_frac=0.4, val_frac=0.1, test_frac=0.1)
    assert len(folds) == 3
    for f in folds:
        assert f.train[1] < f.val[0] and f.val[1] < f.test[0]
    # expanding training: later folds train longer
    assert folds[0].train[0] == folds[1].train[0] == "2025-01-01"
    assert folds[1].train[1] > folds[0].train[1]
    # test blocks never overlap
    assert all(folds[i].test[1] < folds[i + 1].test[0] for i in range(len(folds) - 1))


def test_assign_split_drops_windows_crossing_boundary():
    cal = _days(200)
    folds = make_rolling_folds(cal, n_folds=1, warmup_frac=0.4, val_frac=0.1, test_frac=0.1)
    f = folds[0]
    last_test = f.test[1]
    # anchor at the last test day: its 20-day window crosses out -> dropped
    assert assign_split(last_test, 20, f, cal) is None
    # an anchor inside the test block is kept when its window fits
    pos = cal.index(f.test[0])
    assert assign_split(cal[pos], 5, f, cal) == "test"
    # a 20-day window starting on the first test day crosses out -> dropped
    assert assign_split(cal[pos], 20, f, cal) is None
    # a training anchor near the val boundary is dropped
    val_start = cal.index(f.val[0])
    assert assign_split(cal[val_start - 5], 20, f, cal) is None
    # ... while a training anchor far from it is kept
    assert assign_split(cal[val_start - 40], 20, f, cal) == "train"


def test_bootstrap_ci_sign_and_bounds():
    rng = np.random.default_rng(0)
    values = rng.normal(0.05, 0.01, size=20)          # clearly positive (5 sigma)
    blocks = np.repeat(np.arange(10), 2)
    ci = block_bootstrap_ci(values, blocks, n_boot=500, seed=0)
    assert ci["lo"] < ci["mean"] < ci["hi"]
    assert ci["lo"] > 0
    assert ci["n_blocks"] == 10 and ci["n_anchors"] == 20
    # a null signal should straddle 0
    null = rng.normal(0.0, 0.02, size=20)
    ci_null = block_bootstrap_ci(null, blocks, n_boot=500, seed=0)
    assert ci_null["lo"] < 0 < ci_null["hi"]


def test_bootstrap_resamples_whole_days():
    # two anchors per day, identical within day: effective n is the number of days
    values = np.array([1.0, 1.0, -1.0, -1.0])
    blocks = np.array([0, 0, 1, 1])
    ci = block_bootstrap_ci(values, blocks, n_boot=2000, seed=0)
    # resampling days gives means in {-1, 0, 1}, never something like ±0.5
    assert ci["mean"] == 0.0
    assert ci["lo"] >= -1.0 and ci["hi"] <= 1.0


def _res(delta_mean, delta_hi, cov, rmse_delta, win_rate=0.60):
    """delta_crps = CRPS_ctl - CRPS_base; negative = better."""
    return {"delta_crps": {"mean": delta_mean, "hi": delta_hi}, "win_rate": win_rate,
            "coverage_ctl": cov, "rmse_base": 0.10, "rmse_ctl": 0.10 + rmse_delta}


TOL = {"nominal_coverage": 0.90, "min_coverage_margin": 0.10, "max_rmse_regression": 0.005}


def test_fold_pass_requires_all_conditions():
    assert fold_pass(_res(-0.002, -0.001, 0.85, 0.0), TOL)
    assert not fold_pass(_res(-0.002, 0.001, 0.85, 0.0), TOL)   # CI includes 0
    assert not fold_pass(_res(0.002, 0.003, 0.85, 0.0), TOL)    # worse on average
    assert not fold_pass(_res(-0.002, -0.001, 0.85, 0.0, 0.45), TOL)  # wins <50% anchors
    assert not fold_pass(_res(-0.002, -0.001, 0.70, 0.0), TOL)  # coverage too low
    assert not fold_pass(_res(-0.002, -0.001, 0.85, 0.02), TOL) # RMSE regression
