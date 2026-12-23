"""Unit tests for the shared rolling evaluation protocol."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kit_control.eval_protocol import (TOLERANCE, block_bootstrap_ci, assign_split,
                                       fold_pass, make_rolling_folds)


def _days(n: int) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-01", periods=n)]


def test_folds_are_disjoint_and_ordered():
    cal = _days(200)
    folds = make_rolling_folds(cal, n_folds=3, warmup_frac=0.4, val_frac=0.1, test_frac=0.1)
    assert len(folds) == 3
    for f in folds:
        assert f.train[1] < f.val[0] and f.val[1] < f.test[0]
    assert folds[1].train[1] > folds[0].train[1]
    assert all(folds[i].test[1] < folds[i + 1].test[0] for i in range(len(folds) - 1))


def test_assign_split_drops_windows_crossing_boundary():
    cal = _days(200)
    f = make_rolling_folds(cal, n_folds=1, warmup_frac=0.4, val_frac=0.1, test_frac=0.1)[0]
    assert assign_split(f.test[1], 20, f, cal) is None
    pos = cal.index(f.test[0])
    assert assign_split(cal[pos], 5, f, cal) == "test"
    assert assign_split(cal[pos], 20, f, cal) is None
    val_start = cal.index(f.val[0])
    assert assign_split(cal[val_start - 5], 20, f, cal) is None
    assert assign_split(cal[val_start - 40], 20, f, cal) == "train"


def test_bootstrap_ci_sign_and_bounds():
    rng = np.random.default_rng(0)
    values = rng.normal(0.05, 0.01, size=20)
    blocks = np.repeat(np.arange(10), 2)
    ci = block_bootstrap_ci(values, blocks, n_boot=500, seed=0)
    assert ci["lo"] < ci["mean"] < ci["hi"] and ci["lo"] > 0
    assert ci["n_blocks"] == 10 and ci["n_anchors"] == 20
    null = rng.normal(0.0, 0.02, size=20)
    assert block_bootstrap_ci(null, blocks, n_boot=500, seed=0)["lo"] < 0


def test_fold_pass_requires_all_conditions():
    def res(delta_mean, delta_hi, cov, rmse_delta, win_rate=0.60):
        return {"delta_crps": {"mean": delta_mean, "hi": delta_hi}, "win_rate": win_rate,
                "coverage_ctl": cov, "rmse_base": 0.10, "rmse_ctl": 0.10 + rmse_delta}

    assert fold_pass(res(-0.002, -0.001, 0.85, 0.0), TOLERANCE)
    assert not fold_pass(res(-0.002, 0.001, 0.85, 0.0), TOLERANCE)
    assert not fold_pass(res(0.002, 0.003, 0.85, 0.0), TOLERANCE)
    assert not fold_pass(res(-0.002, -0.001, 0.85, 0.0, 0.45), TOLERANCE)
    assert not fold_pass(res(-0.002, -0.001, 0.70, 0.0), TOLERANCE)
    assert not fold_pass(res(-0.002, -0.001, 0.85, 0.02), TOLERANCE)
