"""P0/P2 acceptance tests: unified sign convention, PIT invariance, factorized gates."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kit_control.paths import ensure_kit_importable  # noqa: E402

ensure_kit_importable()

from kit_control.build_text_features import build_features, test_pit_future_invariance  # noqa: E402
from kit_control.context_sampler import guided_euler_sample  # noqa: E402
from kit_control.model.control_signal import (  # noqa: E402
    build_factorized_control_signal, build_risk_control_signal)
from kit_control.rolling_eval import fold_pass  # noqa: E402


def test_pit_text_pipeline_future_invariance():
    test_pit_future_invariance()


def test_sign_convention_negative_means_improvement():
    tol = {"nominal_coverage": 0.90, "min_coverage_margin": 0.10, "max_rmse_regression": 0.005}
    good = {"delta_crps": {"mean": -0.0002, "hi": -0.0001}, "win_rate": 0.55,
            "coverage_ctl": 0.85, "rmse_base": 0.1, "rmse_ctl": 0.1}
    bad = {"delta_crps": {"mean": +0.0002, "hi": +0.0003}, "win_rate": 0.42,
           "coverage_ctl": 0.85, "rmse_base": 0.1, "rmse_ctl": 0.1}
    assert fold_pass(good, tol)
    assert not fold_pass(bad, tol)


def test_factorized_gates_are_decoupled_and_pit():
    q = {"S": 0.6, "disagreement": 0.2, "n_news": 10, "hist_n": 2,
         "age_days": 1.0, "trend_5d": 0.5}
    s = build_factorized_control_signal(q, Lh=20)
    assert s.S_ext > 0                      # direction gate active on trend agreement
    assert s.I_ext >= 0.20                  # scale gate carries base dispersion floor
    assert abs(s.U[:, 2:]).max() == 0.0     # no unsigned shadow/volume shift
    q_disagree = dict(q, S=-0.6)
    s_disagree = build_factorized_control_signal(q_disagree, Lh=20)
    assert s_disagree.S_ext == 0.0          # direction gate off on disagreement
    assert abs(s_disagree.U).max() == 0.0
    assert s_disagree.I_ext > 0.20          # scale gate still widens on uncertainty
    empty = build_factorized_control_signal(None, Lh=20)
    assert empty.S_ext == 0.0 and empty.I_ext == 0.0 and np.allclose(empty.U, 0)


def test_scale_gate_widens_ensemble_without_shifting_mean():
    try:
        from kit_control.paths import MAIN_CKPT
        from kit_v1.infer import load_model_and_config
        model, cfg = load_model_and_config(str(MAIN_CKPT), "300m", 42)
    except Exception as exc:  # pragma: no cover - checkpoint not available in CI
        print(f"[skip] checkpoint unavailable: {exc}")
        return
    model.eval()
    Lc, Lh = cfg.data.window_for("1d")
    F = cfg.model.in_features
    x = torch.randn(1, Lc, F)
    cond = {"clock": torch.randn(1, Lc + Lh, 16), "sess": torch.randn(1, Lc + Lh, 2),
            "dow": torch.zeros(1, Lc + Lh, dtype=torch.long),
            "event": torch.zeros(1, Lc + Lh, dtype=torch.long),
            "month": torch.zeros(1, Lc + Lh, dtype=torch.long),
            "yday": torch.randn(1, Lc + Lh, 8),
            "market": torch.zeros(1, dtype=torch.long), "sector": torch.zeros(1, dtype=torch.long),
            "inst": torch.zeros(1, dtype=torch.long), "scale": torch.zeros(1, dtype=torch.long)}
    kw = dict(model=model, x_ctx=x, cond=cond, Lh=Lh, n_paths=8, steps=2, chunk_size=4)
    g = torch.Generator().manual_seed(7)
    p0 = guided_euler_sample(generator=g, scale_gate=0.0, **kw)
    g = torch.Generator().manual_seed(7)
    p1 = guided_euler_sample(generator=g, scale_gate=0.5, **kw)
    assert (p0.mean() - p1.mean()).abs() < 1e-5
    assert p1.std() > p0.std() * 1.3
