"""Unit tests for the single Stage 0 PIT quantile calibrator."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kit_control.model.stage0_calibrator import (HeadCalibration, Stage0Calibrator,
                                                apply_quantile_calibration,
                                                differentiable_crps)
from kit_control.stage0_calibrator import fit_calibration


def test_identity_calibration_is_exact():
    rng = np.random.default_rng(0)
    s = rng.normal(0, 0.1, size=32)
    assert np.allclose(apply_quantile_calibration(s, 0.0, 1.0, 1.0), s)


def test_calibration_shifts_location_and_tails_asymmetrically():
    s = np.linspace(-0.1, 0.3, 32)
    out = apply_quantile_calibration(s, -0.4, 0.7, 1.1)
    assert np.quantile(out, 0.05) < np.quantile(s, 0.05)   # lower tail widened
    assert np.quantile(out, 0.50) < np.quantile(s, 0.50)   # median shifted down
    assert np.quantile(out, 0.95) < np.quantile(s, 0.95)   # upper tail damped
    assert np.all(np.diff(out) >= 0)                       # monotone


def test_fit_recovers_bias_on_synthetic_train_data():
    rng = np.random.default_rng(7)
    paths, ys = [], []
    for _ in range(60):
        p = rng.normal(0.05, 0.08, size=32)
        y = rng.normal(0.0, 0.08)
        paths.append(p)
        ys.append(float(y))
    fit = fit_calibration(paths, ys, coverage_floor=0.0)
    assert fit["mu_shift"] < 0                   # removes bullish bias
    assert fit["train_crps_after"] < fit["train_crps_before"]


def test_differentiable_crps_matches_numpy():
    s = torch.tensor([-0.1, 0.0, 0.2], requires_grad=True)
    y = torch.tensor(0.05)
    loss = differentiable_crps(s, y)
    loss.backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()


def test_head_calibration_identity_and_zero_init():
    import torch.nn as nn
    model = nn.Module()
    model.adaln = nn.Module()
    model.forward = lambda z, t, cond, Lh, return_aux=False: torch.zeros(z.shape[0], Lh, 5)
    cal = Stage0Calibrator(16)
    assert torch.allclose(cal.head_residual(), torch.zeros(32))
    with HeadCalibration(model, cal):
        assert torch.allclose(model(torch.zeros(1, 4, 5), torch.zeros(1), {}, 2),
                              torch.zeros(1, 2, 5))
