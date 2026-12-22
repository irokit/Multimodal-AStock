#!/usr/bin/env python
"""Unit tests for the Step-4 control channels (B: per-bar embedding, C: ODE).

Run::

  /opt/conda/envs/pytorch-2.1.1/bin/python -m pytest kit_v1/tests/test_control_channels.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

if __package__ in (None, ""):  # run as a script: put the repo root on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kit_control.paths import ensure_kit_importable  # noqa: E402

ensure_kit_importable()

from kit_control.model.control_signal import (MAX_FRACTION, build_control_signal,
                                        build_risk_control_signal, cf_weights,
                                        window_scores)  # noqa: E402
from kit_control.model.event_control import (EventControl, PerBarEventEmbedding,
                                       guide_velocity, GuidanceState)  # noqa: E402


# ------------------------------------------------------------ control table
def test_no_context_is_exactly_zero():
    sig = build_control_signal(np.zeros(16), np.zeros(4), Lh=20)
    assert sig.is_empty()
    assert np.all(sig.U == 0.0)
    assert sig.S_ext == 0.0 and sig.I_ext == 0.0


def test_sign_follows_sentiment():
    f = np.zeros(16)
    f[13] = 0.6
    mask = np.array([0, 0, 0, 1])
    bull = build_control_signal(f, mask, Lh=10)
    f2 = f.copy()
    f2[13] = -0.6
    bear = build_control_signal(f2, mask, Lh=10)
    assert bull.S_ext > 0 > bear.S_ext
    assert np.all(bull.U[:, 0] > 0) and np.all(bear.U[:, 0] < 0)
    assert np.allclose(bull.U[:, 0], -bear.U[:, 0], atol=1e-6)


def test_decay_is_monotone_and_bounded():
    f = np.zeros(16)
    f[13] = 0.9
    sig = build_control_signal(f, np.array([0, 0, 0, 1]), Lh=30)
    assert np.all(np.diff(sig.decay) < 0)
    assert np.all(np.abs(sig.U) <= 1.0)          # tanh squash
    assert np.allclose(sig.U[-1, :], 0.0, atol=0.05)   # fades out by the end


def test_max_magnitude_respects_fraction():
    f = np.zeros(16)
    f[13] = 1.0
    sig = build_control_signal(f, np.array([0, 0, 0, 1]), Lh=5)
    for j, name in enumerate(("r_gap", "r_body", "r_up", "r_dn", "v")):
        assert np.max(np.abs(sig.U[:, j])) <= MAX_FRACTION[name] + 1e-9


def test_high_disagreement_widens_shadows():
    f = np.zeros(16)
    f[13] = 0.5
    f[14] = 0.9          # big cross-sectional std
    sig = build_control_signal(f, np.array([0, 0, 0, 1]), Lh=5)
    assert sig.D_ext > 0.3
    assert np.all(sig.U[:, 2] > 0) and np.all(sig.U[:, 3] > 0)


def test_bearish_only_widens_down_shadow():
    f = np.zeros(16)
    f[13] = -0.8
    sig = build_control_signal(f, np.array([0, 0, 0, 1]), Lh=5)
    assert np.all(sig.U[:, 3] > sig.U[:, 2])   # down shadow dominates for bad news


def test_masked_group_does_not_contribute():
    f = np.zeros(16)
    f[13] = 0.8
    no_mask = build_control_signal(f, np.zeros(4), Lh=5)
    assert no_mask.is_empty()          # sentiment value present but group masked


def test_window_scores_slice_consistency():
    f = np.zeros(16)
    f[0] = 0.5                          # macro
    f[13] = 0.5                         # sentiment
    s, i, d = window_scores(f, np.array([1, 0, 0, 1]))
    assert s > 0 and i > 0


# ------------------------------------------------------------------- CFG
def test_cfg_weights_ranges():
    assert cf_weights(0.0, 0.0, 0.0, 0.01) == (1.0, 1.0)
    w_id, w_hist = cf_weights(0.8, 0.2, 0.0, 0.01)
    assert w_id == 1.0 and 1.0 < w_hist <= 3.5
    # opposing shock -> weights back to 1
    assert cf_weights(0.8, 0.9, 0.0, -0.01)[1] == 1.0


# ------------------------------------------------------- event embedding
def test_event_embedding_zero_input_is_identity():
    emb = PerBarEventEmbedding(d_model=32)
    U = torch.zeros(7, 5)
    out = emb(U)
    assert out.shape == (7, 32)
    assert torch.allclose(out, torch.zeros_like(out))


def test_event_embedding_responds_after_perturbation():
    emb = PerBarEventEmbedding(d_model=8)
    with torch.no_grad():
        emb.proj[-1].weight.normal_()
    assert not torch.allclose(emb(torch.zeros(5, 5)), emb(torch.ones(5, 5)))




# --------------------------------------------------------- v2 risk table (B)
def test_risk_signal_no_news_is_zero():
    sig = build_risk_control_signal(None, Lh=10)
    assert sig.is_empty()
    assert sig.groups.get("signal_version") == "v2"


def test_risk_signal_damps_sentiment_direction_and_controls_unsigned_shapes():
    q = {"S": 0.9, "n_news": 8.0, "hist_n": 1.0, "disagreement": 0.6, "age_days": 0.0}
    sig = build_risk_control_signal(q, Lh=20)
    assert abs(sig.S_ext) <= 0.35 * 0.9 + 1e-6
    assert sig.I_ext > 0.1
    assert np.all(sig.U[:, 2] >= 0) and np.all(sig.U[:, 3] >= 0)
    assert sig.U[0, 4] > sig.U[10, 4] > 0
    assert sig.groups["signal_version"] == "v2"


def test_risk_signal_high_attention_increases_unsigned_control():
    low = build_risk_control_signal(
        {"S": 0.0, "n_news": 1.0, "hist_n": 1.0, "disagreement": 0.0, "age_days": 0.0}, Lh=20)
    high = build_risk_control_signal(
        {"S": 0.0, "n_news": 10.0, "hist_n": 1.0, "disagreement": 0.0, "age_days": 0.0}, Lh=20)
    assert high.U[:, 4].mean() > low.U[:, 4].mean()

# -------------------------------------------------- B gate / identity invariants
def test_event_embedding_has_no_bias_at_final_layer():
    emb = PerBarEventEmbedding(d_model=16)
    assert emb.proj[-1].bias is None
    with torch.no_grad():
        emb.proj[-1].weight.normal_()
    assert torch.allclose(emb(torch.zeros(7, 5)), torch.zeros(7, 16), atol=1e-6)


def test_event_control_gate_applies_inside_hook_and_no_news_is_identity():
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj = torch.nn.Linear(4, 8, bias=False)
            with torch.no_grad():
                self.in_proj.weight.normal_()

        def forward(self, z, t, cond, Lh, return_aux=False):
            return self.in_proj(z)

    torch.manual_seed(7)
    model = TinyModel()
    emb = PerBarEventEmbedding(d_model=8, hidden=16)
    with torch.no_grad():
        emb.proj[-1].weight.normal_()
    ctl = EventControl(model, emb).attach()
    z = torch.randn(1, 8, 4)
    output0 = model(z, None, None, 4)
    ctl.set_gate(lambda U: torch.zeros((), dtype=torch.float32))
    ctl.set_control(torch.zeros(4, 5))
    out_news0 = model(z, None, None, 4)
    assert torch.allclose(output0, out_news0)
    ctl.set_gate(lambda U: torch.ones((), dtype=torch.float32))
    ctl.set_control(torch.ones(4, 5))
    out_on = model(z, None, None, 4)
    ctl.set_gate(lambda U: torch.zeros((), dtype=torch.float32))
    ctl.set_control(torch.ones(4, 5))
    out_off = model(z, None, None, 4)
    assert torch.allclose(out_off, output0)
    assert not torch.allclose(out_on, output0)
    ctl.detach()


def test_event_control_propagates_gradient_to_embedding():
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj = torch.nn.Linear(4, 8, bias=False)
            self.out_proj = torch.nn.Linear(8, 2, bias=False)
            with torch.no_grad():
                self.in_proj.weight.normal_()
                self.out_proj.weight.normal_()

        def forward(self, z, t, cond, Lh, return_aux=False):
            return self.out_proj(torch.relu(self.in_proj(z)))[:, -Lh:, :]

    model = TinyModel()
    emb = PerBarEventEmbedding(d_model=8, hidden=16)
    with torch.no_grad():
        emb.proj[-1].weight.normal_()
    ctl = EventControl(model, emb).attach()
    ctl.set_gate(lambda U: torch.tensor(0.1))
    ctl.set_control(torch.ones(4, 5))
    model(torch.randn(1, 8, 4), None, None, 4).sum().backward()
    assert emb.proj[0].weight.grad is not None
    assert torch.isfinite(emb.proj[0].weight.grad).all()
    assert emb.proj[0].weight.grad.norm() > 0
    ctl.detach()

# ---------------------------------------------------------------- ODE sign
def test_guide_velocity_sign():
    v = torch.tensor([[0.0, 0.0]])
    U = torch.tensor([[1.0, 0.0]])
    out = guide_velocity(v, GuidanceState(U, lam=1.0, t=0.5))
    # g(t)=1 -> v - 1*1*U = -1 : positive target displacement needs negative velocity
    assert torch.allclose(out, torch.tensor([[-1.0, 0.0]]))
    assert torch.allclose(guide_velocity(v, None), v)


def test_guide_velocity_zero_lambda_is_identity():
    v = torch.randn(3, 5)
    out = guide_velocity(v, GuidanceState(torch.ones(3, 5), lam=0.0, t=0.3))
    assert torch.allclose(out, v)

# ------------------------------------------------- per-stock sentiment (B)
def test_stock_signal_no_news_is_zero():
    from kit_control.model.control_signal import build_signal_from_stock_sentiment
    sig = build_signal_from_stock_sentiment(None, Lh=10)
    assert sig.is_empty()
    assert not sig.groups["sentiment"]


def test_stock_signal_sign_follows_sentiment():
    from kit_control.model.control_signal import build_signal_from_stock_sentiment
    bull = build_signal_from_stock_sentiment(
        {"S": 0.8, "n_news": 5.0, "disagreement": 0.1, "age_days": 0.0}, Lh=10)
    bear = build_signal_from_stock_sentiment(
        {"S": -0.8, "n_news": 5.0, "disagreement": 0.1, "age_days": 0.0}, Lh=10)
    assert bull.U[:, 0].mean() > 0 and bear.U[:, 0].mean() < 0
    assert bull.U[:, 1].mean() > 0 and bear.U[:, 1].mean() < 0
    # symmetric magnitudes for symmetric sentiment
    assert np.allclose(bull.U[:, 0], -bear.U[:, 0], atol=1e-6)


def test_stock_signal_decays_with_horizon():
    from kit_control.model.control_signal import build_signal_from_stock_sentiment
    sig = build_signal_from_stock_sentiment(
        {"S": 0.7, "n_news": 4.0, "disagreement": 0.0, "age_days": 0.0}, Lh=20)
    assert sig.U[0, 0] > sig.U[1, 0] > sig.U[10, 0] > 0
    assert sig.U[0, 1] > sig.U[10, 1] > 0


def test_stock_signal_stale_news_fades():
    from kit_control.model.control_signal import build_signal_from_stock_sentiment
    fresh = build_signal_from_stock_sentiment(
        {"S": 0.5, "n_news": 3.0, "disagreement": 0.0, "age_days": 0.0}, Lh=10)
    stale = build_signal_from_stock_sentiment(
        {"S": 0.5, "n_news": 3.0, "disagreement": 0.0, "age_days": 60.0}, Lh=10)
    assert abs(stale.U).max() < abs(fresh.U).max()


def test_stock_signal_bounded():
    from kit_control.model.control_signal import build_signal_from_stock_sentiment
    sig = build_signal_from_stock_sentiment(
        {"S": 1.0, "n_news": 100.0, "disagreement": 1.0, "age_days": 0.0}, Lh=20)
    assert np.all(np.abs(sig.U) <= 1.0)
    assert np.all(sig.U[:, 2] >= 0) and np.all(sig.U[:, 3] >= 0)   # shadows never negative


def test_stock_sentiment_pit_lookup(tmp_path=None):
    import pandas as pd
    from kit_control.model.control_signal import StockSentiment
    base = Path(__file__).resolve().parents[2] / "kit_runtime" / "data" / "context" / "sentiment_per_stock.parquet"
    if not base.exists():
        import pytest
        pytest.skip("per-stock sentiment table not built")
    ss = StockSentiment(base)
    anchor = pd.Timestamp("2026-12-15 15:00")
    q = ss.query("000042.SZ", anchor)   # suffix must be stripped internally
    q_bare = ss.query("000042", anchor)
    assert q == q_bare
    if q is not None:
        assert -1.0 <= q["S"] <= 1.0 and q["n_news"] >= 1 and q["age_days"] >= 0
    # before any record -> None (never reads the future)
    assert ss.query("000042.SZ", pd.Timestamp("2000-01-01")) is None


def test_event_templates_change_bar_shape():
    from kit_control.model.control_signal import build_signal_from_stock_sentiment
    q = {"S": 0.8, "n_news": 4.0, "disagreement": 0.0, "age_days": 0.0}
    shock = build_signal_from_stock_sentiment({**q, "title": "重大合同中标"}, Lh=20)
    trend = build_signal_from_stock_sentiment({**q, "title": "2025 年度报告点评"}, Lh=20)
    assert shock.groups["event"] == "shock"
    assert trend.groups["event"] == "trend"
    # shock concentrates on the first bar's gap; trend concentrates on the body
    assert abs(shock.U[0, 0]) > abs(trend.U[0, 0])
    assert abs(trend.U[0, 1]) > abs(shock.U[0, 1])
    assert abs(shock.U[10, 0]) < abs(shock.U[0, 0])


def test_guidance_uses_full_5_dimensional_table():
    import torch
    from kit_control.model.event_control import GuidanceState, guide_velocity
    v = torch.zeros(4, 3, 5)
    U = torch.ones(3, 5)
    out = guide_velocity(v, GuidanceState(U, lam=1.0, t=0.5))
    assert out.shape == (4, 3, 5)
    assert torch.allclose(out, -U.unsqueeze(0))
    U2 = torch.zeros(3, 5)
    U2[:, 1] = 1.0
    out2 = guide_velocity(torch.zeros(4, 3, 5), GuidanceState(U2, lam=1.0, t=0.5))
    assert torch.allclose(out2[:, :, 1], -torch.ones(4, 3))
    assert torch.allclose(out2[:, :, 0], torch.zeros(4, 3))  # other columns untouched


def test_guidance_supports_per_feature_lambda():
    import torch
    from kit_control.model.event_control import GuidanceState, guide_velocity
    v = torch.zeros(2, 3, 5)
    U = torch.ones(3, 5)
    lam = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])
    out = guide_velocity(v, GuidanceState(U, lam, t=0.5))
    expected = -1.0 * lam.view(1, 1, 5) * U.view(1, 3, 5)
    assert torch.allclose(out, expected.expand(2, -1, -1))
