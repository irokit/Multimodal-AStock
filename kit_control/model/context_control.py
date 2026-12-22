"""Non-invasive injection of a :class:`ContextAdapter` into a frozen KlineDiT.

The upstream ``KlineDiT.forward`` computes two AdaLN condition vectors::

    c_mod_tgt, head_mod = self.adaln(self.t_emb(t), c_base)          # target tokens
    c_mod_ctx, _        = self.adaln(self.t_emb(0), c_base)           # history tokens

We inject the context residual into ``c_base`` **only for the target branch**, by
temporarily patching ``self.adaln`` so that its forward receives
``c_base + lambda * delta`` when called with the real time ``t``.  The history
call uses ``t=0`` and is left untouched.  With a freshly zero-initialised
adapter, or when ``has_context`` is false, ``delta == 0`` and the original model
output is bit-identical.

Usage::

    adapter = ContextAdapter(spec, d_model=cfg.model.d_model)
    ctl = attach_adapter(model, adapter, lambda_ctx=1.0)
    # ctl.set_context(features, mask, age, quality) before every forward/sample
    # ... call flow_sample(model, ...) as usual ...
    ctl.detach()  # restore the original model

The control object is also safe to use with ``torch.no_grad()`` inference and
with gradient-based adapter training (gradients flow through the frozen trunk
into the adapter, as required by the plan).
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from kit_control.model.context_adapter import ContextAdapter


class ContextControl:
    """Holds the current context batch and manages the forward hook."""

    def __init__(self, model: nn.Module, adapter: ContextAdapter,
                 lambda_ctx: float = 1.0) -> None:
        self.model = model
        self.adapter = adapter
        self.lambda_ctx = float(lambda_ctx)
        self._features: Optional[torch.Tensor] = None
        self._mask: Optional[torch.Tensor] = None
        self._age: Optional[torch.Tensor] = None
        self._quality: Optional[torch.Tensor] = None
        self._delta: Optional[torch.Tensor] = None
        self._orig_forward = None
        self._attached = False

    # ------------------------------------------------------------------ context
    def set_context(self, features: torch.Tensor, mask: Optional[torch.Tensor] = None,
                    age: Optional[torch.Tensor] = None,
                    quality: Optional[torch.Tensor] = None) -> None:
        """Set context for the next model forward. No copy; caller retains ownership."""
        self._features = features
        self._mask = mask
        self._age = age
        self._quality = quality
        self._delta = None

    def clear_context(self) -> None:
        self._features = None
        self._mask = None
        self._age = None
        self._quality = None
        self._delta = None

    def delta(self) -> Optional[torch.Tensor]:
        """Most recently computed control residual (for logging/regularisation)."""
        return self._delta

    # ------------------------------------------------------------------- attach
    def attach(self) -> "ContextControl":
        if self._attached:
            return self
        model = self.model
        self._orig_forward = model.forward

        # adapter and control captured by closure; no changes to upstream files
        control = self
        orig_forward = self._orig_forward
        lam = self.lambda_ctx

        def patched_forward(z, t, cond, Lh, return_aux=False):
            feats = control._features
            if feats is None:
                # 没有设置上下文：直接走原始前向，保证与原版 KiT 完全一致
                return orig_forward(z, t, cond, Lh, return_aux=return_aux)
            B = z.shape[0]
            # 上下文只算一次残差 delta（[B,d_model]），与 K 线序号无关
            delta = control.adapter(feats, control._mask, control._age,
                                      control._quality)
            if delta.shape[0] == 1 and B > 1:
                # 一条上下文可复用到同一批的 K 条采样路径上
                delta = delta.expand(B, -1)
            if delta.shape[0] != B:
                raise ValueError(
                    f"context batch {delta.shape[0]} does not match model batch {B}")
            control._delta = delta
            c_base = model.cond_emb(cond["market"], cond["sector"],
                                    cond["inst"], cond["scale"])
            # KlineDiT.forward 每次前向恰好调用 adaln 两次：
            #   第 1 次 = 目标分支（真实 t），第 2 次 = 历史分支（t=0）。
            # 用调用计数器区分，比判断 t 是否为 0 更可靠（最后一步 t 就是 0）。
            orig_adaln = model.adaln.forward
            call_count = [0]

            def adaln_with_control(t_emb_vec, base):
                call_count[0] += 1
                if call_count[0] == 1:          # 只改目标分支
                    base = base + lam * delta
                return orig_adaln(t_emb_vec, base)

            model.adaln.forward = adaln_with_control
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
        self.clear_context()

    def __enter__(self) -> "ContextControl":
        return self.attach()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.detach()

    @property
    def attached(self) -> bool:
        return self._attached


def attach_adapter(model: nn.Module, adapter: ContextAdapter,
                   lambda_ctx: float = 1.0) -> ContextControl:
    """Attach ``adapter`` to ``model`` and return a :class:`ContextControl`."""
    ctl = ContextControl(model, adapter, lambda_ctx=lambda_ctx)
    return ctl.attach()
