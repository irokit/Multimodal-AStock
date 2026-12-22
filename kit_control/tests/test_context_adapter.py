"""Tests for the KiT market-context adapter (P2 acceptance checks).

Run with:  python -m pytest kit_v1/tests/test_context_adapter.py -q
or simply: python kit_v1/tests/test_context_adapter.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

if __package__ in (None, ""):  # run as a script: put the repo root on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kit_control.paths import ensure_kit_importable  # noqa: E402

ensure_kit_importable()


from kit_v1.config import get_config
from kit_v1.model import KlineDiT
from kit_control.model.context_adapter import (CONTEXT_GROUPS, ContextAdapter,
                                          ContextSpec)
from kit_control.model.context_control import ContextControl, attach_adapter


def make_batch(B=2, Lh=16, Lc=64):
    cfg = get_config("tiny")
    d, F = cfg.model.d_model, cfg.model.in_features
    torch.manual_seed(123)
    m = KlineDiT(cfg.model).eval()
    # The tiny preset has zero-init AdaLN; make it "trained-like" so control has an effect.
    with torch.no_grad():
        for p in m.adaln.parameters():
            p.normal_()
        for p in m.out_proj.parameters():
            p.normal_()
    z = torch.randn(B, Lc + Lh, F)
    t = torch.full((B,), 0.6)
    cond = dict(clock=torch.randn(B, Lc + Lh, 16), sess=torch.randn(B, Lc + Lh, 2),
                dow=torch.zeros(B, Lc + Lh, dtype=torch.long),
                event=torch.zeros(B, Lc + Lh, dtype=torch.long),
                month=torch.zeros(B, Lc + Lh, dtype=torch.long),
                yday=torch.randn(B, Lc + Lh, 8),
                market=torch.zeros(B, dtype=torch.long), sector=torch.zeros(B, dtype=torch.long),
                inst=torch.zeros(B, dtype=torch.long), scale=torch.zeros(B, dtype=torch.long))
    return m, cfg, z, t, cond


def test_context_spec_and_defaults():
    spec = ContextSpec()
    assert spec.total_dim == 20
    assert list(spec.slices().keys()) == list(CONTEXT_GROUPS)
    assert spec.to_dict()["total_dim"] == 20
    assert ContextSpec.from_dict(spec.to_dict()).total_dim == 20


def test_fresh_adapter_is_zero():
    spec = ContextSpec()
    ad = ContextAdapter(spec, d_model=64)
    x = torch.randn(3, spec.total_dim)
    d = ad(x, torch.ones(3, 5), torch.zeros(3, 5), torch.ones(3, 5))
    assert torch.count_nonzero(d) == 0


def test_availability_gate():
    spec = ContextSpec()
    ad = ContextAdapter(spec, d_model=64)
    with torch.no_grad():
        for p in ad.mlp.parameters():
            p.normal_()
    x = torch.randn(2, spec.total_dim)
    d_full = ad(x, torch.ones(2, 5), torch.zeros(2, 5), torch.ones(2, 5))
    d_none = ad(x, torch.zeros(2, 5), torch.zeros(2, 5), torch.ones(2, 5))
    d_part = ad(x, torch.tensor([[1, 0, 1, 0, 0], [0, 0, 0, 0, 0]]),
                torch.zeros(2, 5), torch.ones(2, 5))
    assert d_full.norm() > 0
    assert torch.count_nonzero(d_none) == 0
    assert torch.count_nonzero(d_part[1]) == 0


def test_no_context_is_bit_identical():
    m, cfg, z, t, cond = make_batch()
    with torch.no_grad():
        v0 = m(z, t, cond, cfg.data.Lh)
    ctl = attach_adapter(m, ContextAdapter(ContextSpec(), cfg.model.d_model))
    with torch.no_grad():
        assert torch.equal(v0, m(z, t, cond, cfg.data.Lh))
    ctl.detach()
    with torch.no_grad():
        assert torch.equal(v0, m(z, t, cond, cfg.data.Lh))


def test_control_changes_target_only():
    m, cfg, z, t, cond = make_batch()
    with torch.no_grad():
        v0, aux0 = m(z, t, cond, cfg.data.Lh, return_aux=True)
    ad = ContextAdapter(ContextSpec(), cfg.model.d_model)
    with torch.no_grad():
        for p in ad.mlp.parameters():
            p.normal_()
    ctl = attach_adapter(m, ad, lambda_ctx=1.0)
    B = z.shape[0]
    ctl.set_context(torch.randn(B, ad.spec.total_dim), torch.ones(B, 5),
                    torch.zeros(B, 5), torch.ones(B, 5))
    with torch.no_grad():
        v1, aux1 = m(z, t, cond, cfg.data.Lh, return_aux=True)
    assert not torch.equal(v0, v1)
    assert not torch.allclose(aux0["c_mod_tgt"], aux1["c_mod_tgt"])
    assert torch.allclose(aux0["c_mod_ctx"], aux1["c_mod_ctx"])
    assert ctl.delta() is not None and ctl.delta().norm() > 0
    ctl.detach()


def test_lambda_zero_equivalent_to_baseline():
    m, cfg, z, t, cond = make_batch()
    with torch.no_grad():
        v0 = m(z, t, cond, cfg.data.Lh)
    ad = ContextAdapter(ContextSpec(), cfg.model.d_model)
    with torch.no_grad():
        for p in ad.mlp.parameters():
            p.normal_()
    ctl = attach_adapter(m, ad, lambda_ctx=0.0)
    B = z.shape[0]
    ctl.set_context(torch.randn(B, ad.spec.total_dim), torch.ones(B, 5),
                    torch.zeros(B, 5), torch.ones(B, 5))
    with torch.no_grad():
        assert torch.equal(v0, m(z, t, cond, cfg.data.Lh))
    ctl.detach()


def test_gradient_flows_to_adapter_only():
    m, cfg, z, t, cond = make_batch()
    m.train()
    for p in m.parameters():
        p.requires_grad_(False)
    ad = ContextAdapter(ContextSpec(), cfg.model.d_model)
    ctl = attach_adapter(m, ad)
    B = z.shape[0]
    ctl.set_context(torch.randn(B, ad.spec.total_dim), torch.ones(B, 5),
                    torch.zeros(B, 5), torch.ones(B, 5))
    v = m(z, t, cond, cfg.data.Lh)
    v.square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in ad.parameters())
    assert all(p.grad is None for p in m.parameters())
    ctl.detach()


def test_context_batch_expansion():
    """A single context can be applied to a K-expanded flow_sample batch."""
    m, cfg, z, t, cond = make_batch()
    ctl = attach_adapter(m, ContextAdapter(ContextSpec(), cfg.model.d_model))
    ctl.set_context(torch.randn(1, 20), torch.ones(1, 5), torch.zeros(1, 5), torch.ones(1, 5))
    # Build an 8-row batch directly (avoid expand() shape pitfalls on 1-D ids).
    cond8 = {}
    for k, v in cond.items():
        v1 = v[:1]
        cond8[k] = v1.repeat(8, *([1] * (v1.ndim - 1)))
    z8 = z[:1].repeat(8, 1, 1)
    with torch.no_grad():
        out = m(z8, t[:1].repeat(8), cond8, cfg.data.Lh)
    assert out.shape[0] == 8
    ctl.detach()


if __name__ == "__main__":
    test_context_spec_and_defaults()
    test_fresh_adapter_is_zero()
    test_availability_gate()
    test_no_context_is_bit_identical()
    test_control_changes_target_only()
    test_lambda_zero_equivalent_to_baseline()
    test_gradient_flows_to_adapter_only()
    test_context_batch_expansion()
    print("All context-adapter tests passed.")
