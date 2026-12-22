#!/usr/bin/env python
"""Two extra control channels for KiT (Step-4 思路二, positions B and C).

B  per-bar event embedding
    ``event_proj`` maps the [Lh, 5] control table to a d_model vector that is
    added to the target token embeddings.  Zero-initialised, so with no news the
    tokens are exactly the original ones.

C  ODE guidance
    ``v_guided = v_hat - lambda * g(t) * U_tgt`` with ``g(t) = 2t``.  The target
    velocity is nudged towards the desired direction U_tgt; two minus signs are
    involved (one in the control term, one in the reverse Euler update), so
    :func:`guide_velocity` is unit-tested for sign correctness.

Neither channel touches KiT's own parameters; both are attached/detached around
sampling exactly like :class:`ContextControl`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional

import torch
import torch.nn as nn


class PerBarEventEmbedding(nn.Module):
    """[Lh,5] control table -> [Lh,d_model] additive embedding (zero-initialised)."""

    def __init__(self, d_model: int, n_features: int = 5, hidden: int = 64) -> None:
        super().__init__()
        # 5 维控制值（跳空/实体/上影/下影/量）-> hidden -> d_model
        # 最后一层不使用 bias：U=0 时隐藏层的偏置仍可能产生一个共享常数向量，
        # 它会被优化器快速放大，导致“无新闻也注入扰动”。无 bias 后 e(0)=0 恒成立。
        self.proj = nn.Sequential(
            nn.Linear(n_features, hidden), nn.SiLU(),
            nn.Linear(hidden, d_model, bias=False))
        # 不能把最后一层零初始化：当前 forward 显式减去 proj(0)，因此输出
        # 与最后一层的权重无关，零初始化会让 e(U)=0 且所有路径的梯度也恒为 0。
        # 这里改为小尺度随机初始化；e(0)=0 仍由 forward 的差值保证。
        nn.init.normal_(self.proj[-1].weight, mean=0.0, std=0.01)

    def forward(self, U: torch.Tensor) -> torch.Tensor:
        """U: [Lh,5] or [B,Lh,5] -> [Lh,d] or [B,Lh,d].

        Explicitly subtract ``proj(0)`` so e(0)=0 even though the hidden layer
        keeps its bias.  The result is a pure deviation from the no-news case.
        """
        base = self.proj(U.new_zeros((1,) * (U.ndim - 1) + (U.shape[-1],)))
        return self.proj(U) - base


@dataclass
class GuidanceState:
    U_tgt: torch.Tensor            # [Lh,5] normalised target displacement
    lam: float | torch.Tensor      # scalar or [5] per-K-line-feature strength
    t: float

    def g(self) -> float:
        return 2.0 * float(self.t)


def guide_velocity(v_hat: torch.Tensor, state: Optional[GuidanceState]) -> torch.Tensor:
    """v_guided = v_hat - lam * g(t) * U_tgt  (position C)."""
    # g(t)=2t：越靠近数据端（t 小）修正越弱，越靠近噪声端（t 大）修正越强
    if state is None:
        return v_hat
    lam = state.lam
    if not isinstance(lam, torch.Tensor):
        lam = torch.as_tensor(lam, dtype=v_hat.dtype, device=v_hat.device)
    lam = lam.to(v_hat.device, v_hat.dtype)
    if lam.ndim == 1 and lam.numel() == 1:
        lam = lam[0]
    return v_hat - state.g() * lam * state.U_tgt.to(v_hat.device, v_hat.dtype)


class EventControl:
    """Attach per-bar event embeddings (B) and, optionally, ODE guidance (C)."""

    def __init__(self, model: nn.Module, event_embedding: Optional[PerBarEventEmbedding] = None,
                 lambda_ode: float = 0.0) -> None:
        self.model = model
        self.event_embedding = event_embedding
        self.lambda_ode = float(lambda_ode)
        self._U: Optional[torch.Tensor] = None
        self._orig_forward = None
        self._attached = False
        self._guidance: Optional[GuidanceState] = None
        self.last_embedding: Optional[torch.Tensor] = None
        self._gate_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None

    # ------------------------------------------------------------------ setup
    def set_gate(self, gate_fn: Optional[Callable[[torch.Tensor], torch.Tensor]]) -> None:
        """Register a gate applied to the event embedding inside the forward hook.

        ``gate_fn(U)`` must return a scalar/tensor broadcastable to ``[Lh, 1]``.
        This is the only supported way to gate position B: setting it here makes
        training and evaluation share the exact same path, and keeps no-news
        samples bit-identical to the frozen KiT model.
        """
        self._gate_fn = gate_fn

    def set_control(self, U) -> None:
        """U: [Lh,5] tensor or numpy array (already in normalised feature units)."""
        self._U = None if U is None else torch.as_tensor(U, dtype=torch.float32)
        self.last_embedding = None

    def set_guidance(self, U_tgt, lam: float, t: float) -> None:
        self._guidance = None if U_tgt is None else GuidanceState(
            torch.as_tensor(U_tgt, dtype=torch.float32), float(lam), float(t))

    def clear(self) -> None:
        self._U = None
        self._guidance = None
        self.last_embedding = None

    # ----------------------------------------------------------------- attach
    def attach(self) -> "EventControl":
        if self._attached:
            return self
        self._orig_forward = self.model.forward
        control = self
        orig_forward = self._orig_forward

        # Wrap the original in_proj.forward with a plain function (not a module
        # attribute assignment).  This keeps autograd connected to the injected
        # event vector; a forward hook on the output does not.
        def patched_forward(z, t, cond, Lh, return_aux=False):
            if control._U is not None and control.event_embedding is not None:
                U = control._U
                if U.shape[0] != Lh:
                    raise ValueError(f"control table has {U.shape[0]} bars, expected Lh={Lh}")
                base_module = control.model.in_proj
                orig_in_proj_forward = base_module.forward

                def in_proj_with_event(x, *args, **kwargs):
                    out = orig_in_proj_forward(x, *args, **kwargs)
                    emb = control.event_embedding(
                        U.to(next(control.event_embedding.parameters()).device))
                    if control._gate_fn is not None:
                        scale = torch.as_tensor(
                            control._gate_fn(U), dtype=emb.dtype, device=emb.device)
                        while scale.ndim < emb.ndim:
                            scale = scale.unsqueeze(-1)
                        emb = emb * scale
                    control.last_embedding = emb
                    if bool(torch.any(emb != 0)):
                        # 必须在切片处做「非原地」加法：先 clone 再 in-place 赋值
                        # 会让 requires_grad 丢失，模型前向对 B 的梯度被截断，
                        # 路径级 CRPS/pinball 就永远训练不到 embedding。
                        n = emb.shape[0]
                        out = torch.cat(
                            [out[:, :-n, :],
                             out[:, -n:, :] + emb.unsqueeze(0).to(out.dtype)],
                            dim=1)
                    return out

                base_module.forward = in_proj_with_event
                try:
                    return orig_forward(z, t, cond, Lh, return_aux=return_aux)
                finally:
                    base_module.forward = orig_in_proj_forward
            return orig_forward(z, t, cond, Lh, return_aux=return_aux)

        self.model.forward = patched_forward
        self._attached = True
        return self

    def detach(self) -> None:
        if self._attached and self._orig_forward is not None:
            self.model.forward = self._orig_forward
            self._orig_forward = None
            self._attached = False
        self.clear()
