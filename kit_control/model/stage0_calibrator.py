#!/usr/bin/env python
"""Single structured controller for frozen KiT (Stage 0: PIT quantile calibration).

Motivation
----------
Clean paired ablations showed that KiT's dominant error is an *asymmetric*
location/scale bias: on three rolling folds the 90% interval missed low on
23.7%/37.8%/32.0% of anchors but high on only 7.6%/1.4%/8.0%, with median
bias ``q50 - realised`` of +0.024/+0.047/+0.029 (t = +3.00/+6.66/+2.35).
Isotropic ensemble widening amplified the already-too-high upper tail and
made CRPS significantly worse.

Architecture
------------
One controller, one injection site: ``KlineDiT.adaln`` produces ``head_mod``
``[B, 2*d_model] = [shift_f, scale_f]`` for the target branch.  We add a
learnable residual ``[mu_shift, log_k_hi]`` to ``head_mod`` (zero at init =>
bit-identical to frozen KiT).  Because ``h = final_norm(x_tgt) * (1 + scale_f)
+ shift_f`` and ``v = out_proj(h)``, this shifts the central location and
scales the upper/lower tails asymmetrically through the frozen head.

Stage 0 has exactly two PIT parameters (fit strictly on training anchors):

    mu_shift   location correction (negative removes KiT's bullish bias)
    log_k_hi   upper-tail scale adjustment, bounded to [-0.5, +0.5]

The paired quantile calibration in :mod:`kit_control.stage0_calibrator`
realises an exact asymmetric lower/upper tail correction on the sampled
terminal distribution; both are strictly PIT and evaluated with paired noise.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn


LOG_K_BOUND = 0.5
MU_BOUND = 0.20
SHIFT_REG = 1e-4


class Stage0Calibrator(nn.Module):
    """Two-parameter asymmetric calibration on KiT's target-branch ``head_mod``."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.raw = nn.Parameter(torch.zeros(2))   # [mu_shift, log_k_hi]

    @property
    def mu_shift(self) -> torch.Tensor:
        return torch.tanh(self.raw[0]) * MU_BOUND

    @property
    def k_hi(self) -> torch.Tensor:
        return torch.exp(torch.clamp(self.raw[1], -LOG_K_BOUND, LOG_K_BOUND))

    def as_dict(self) -> Dict[str, float]:
        return {"mu_shift": float(self.mu_shift), "k_hi": float(self.k_hi)}

    def head_residual(self) -> torch.Tensor:
        """Additive residual for ``head_mod`` [2*d_model], zero at init."""
        # shift_f gets a uniform location shift; scale_f gets a mild positive
        # damping/amplification on the upper half of the head dimensions.
        shift = self.mu_shift.expand(self.d_model)
        half = self.d_model // 2
        log_scale = torch.zeros(self.d_model, dtype=torch.float32, device=shift.device)
        log_scale[half:] = torch.clamp(self.raw[1], -LOG_K_BOUND, LOG_K_BOUND)
        scale = torch.exp(log_scale) - 1.0
        return torch.cat([shift, scale])


class HeadCalibration:
    """Attach a :class:`Stage0Calibrator` to the target-branch ``head_mod``."""

    def __init__(self, model: nn.Module, calibrator: Stage0Calibrator) -> None:
        self.model = model
        self.calibrator = calibrator
        self._orig_forward = None
        self._attached = False

    def attach(self) -> "HeadCalibration":
        if self._attached:
            return self
        model = self.model
        cal = self.calibrator
        orig_forward = model.forward

        def patched_forward(z, t, cond, Lh, return_aux=False):
            orig_adaln = model.adaln.forward
            res = cal.head_residual().to(z.dtype)
            called = [0]

            def adaln_with_cal(t_emb_vec, c_base):
                called[0] += 1
                c_mod, head_mod = orig_adaln(t_emb_vec, c_base)
                if called[0] == 1:          # target branch only
                    head_mod = head_mod + res.unsqueeze(0)
                return c_mod, head_mod

            model.adaln.forward = adaln_with_cal
            try:
                return orig_forward(z, t, cond, Lh, return_aux=return_aux)
            finally:
                model.adaln.forward = orig_adaln

        model.forward = patched_forward
        self._attached = True
        return self

    def detach(self) -> None:
        if self._attached and self._orig_forward is not None:
            self.model.forward = self._orig_forward
            self._orig_forward = None
            self._attached = False

    def __enter__(self) -> "HeadCalibration":
        return self.attach()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.detach()


def differentiable_crps(samples: torch.Tensor, realised: torch.Tensor) -> torch.Tensor:
    """Differentiable empirical CRPS of ``samples [K]`` against ``realised`` scalar."""
    s = samples.float().reshape(-1)
    y = realised.float().reshape(()) if isinstance(realised, torch.Tensor) else float(realised)
    return torch.abs(s - y).mean() - 0.5 * torch.abs(s[:, None] - s[None, :]).mean()


def apply_quantile_calibration(
    samples: np.ndarray, mu_shift: float, k_hi: float,
    k_lo: float = 1.0,
) -> np.ndarray:
    """Exact asymmetric location/tail calibration on terminal returns [K].

    ``mu_shift`` is expressed in units of the ensemble's 90% half-width so the
    same PIT-fitted scalar transfers across instruments and regimes; ``k_lo``
    and ``k_hi`` scale the lower and upper half-widths respectively.  With
    ``mu_shift=0, k_lo=k_hi=1`` the input is returned unchanged.
    """
    s = np.asarray(samples, dtype=np.float64)
    q05, q50, q95 = np.quantile(s, [0.05, 0.50, 0.95])
    half_lo = max(q50 - q05, 1e-6)
    half_hi = max(q95 - q50, 1e-6)
    shift = float(mu_shift) * 0.5 * (half_lo + half_hi)
    lo = q50 + shift - float(k_lo) * half_lo
    hi = q50 + shift + float(k_hi) * half_hi
    # Monotone piecewise-linear map through (q05, q50, q95).
    out = np.where(s <= q50,
                   lo + (s - q05) / half_lo * ((q50 + shift) - lo),
                   (q50 + shift) + (s - q50) / half_hi * (hi - (q50 + shift)))
    return out
