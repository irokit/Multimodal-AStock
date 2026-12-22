#!/usr/bin/env python
"""Guided Euler sampler (Step-4 思路二, position C) without touching upstream code.

Re-implements the reverse Euler update of ``kit_v1.infer.flow_sample`` and adds
the guidance term::

    v_guided = v_hat - lambda * g(t) * U_tgt,     g(t) = 2t
    z        = z - dt * v_guided

With ``lambda = 0`` (or ``U_tgt = None``) the update is exactly the original
Euler step, so guided sampling with zero control reproduces ``flow_sample``.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch

from kit_v1.infer.sampler import _chunked_forward
from kit_control.model.event_control import guide_velocity, GuidanceState


def guided_euler_sample(
    model: torch.nn.Module,
    x_ctx: torch.Tensor,
    cond: Dict[str, torch.Tensor],
    Lh: int,
    U_tgt: Optional[torch.Tensor] = None,
    ctrl_lambda: float = 0.0,
    steps: int = 32,
    n_paths: int = 16,
    cfg_w: float = 1.0,
    hist_cfg_w: float = 1.0,
    generator: Optional[torch.Generator] = None,
    device: Optional[torch.device] = None,
    chunk_size: int = 8,
    precision: str = "bf16",
    scale_gate: float = 0.0,
) -> torch.Tensor:
    """Sample [B,K,Lh,F] with optional ODE guidance and *scale* conditioning.

    ``scale_gate >= 0`` widens the path ensemble multiplicatively by
    ``1 + scale_gate`` **around the common ensemble mean**, so that the
    uncertainty scale changes without shifting the mean or relying on
    handcrafted unsigned shadow/volume offsets::

        z <- z_mean + (1 + scale_gate) * (z - z_mean)

    Applied on the terminal state after the reverse Euler loop.  With
    ``scale_gate = 0`` the sampler is bit-identical to ``flow_sample``.
    """
    from kit_v1.infer.sampler import _autocast

    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    B, Lc, F = x_ctx.shape
    K = int(n_paths)
    BK = B * K
    x_ctx_rep = x_ctx.to(device).repeat_interleave(K, dim=0)
    cond_rep = {k: v.to(device).repeat_interleave(K, dim=0) for k, v in cond.items()}
    # PPT p.17：CFG 的 no-history 分支必须同时清掉历史 token 和历史条件；
    # 直接复用上游 make_nohist_cond，避免历史 calendar/pad_mask 残留导致引导方向不纯。
    from kit_v1.infer.sampler import _CFG_NULL_KEYS, make_nohist_cond
    use_id_cfg = float(cfg_w) != 1.0
    use_hist_cfg = float(hist_cfg_w) != 1.0
    branch_conds = [cond_rep]
    if use_id_cfg:
        branch_conds.append({k: (torch.zeros_like(v) if k in _CFG_NULL_KEYS else v)
                             for k, v in cond_rep.items()})
    if use_hist_cfg:
        # 历史分支：condition 和 z 的历史片段都清零
        branch_conds.append(make_nohist_cond(cond_rep, Lc))
    if use_hist_cfg and "pad_mask" not in cond_rep:
        # 主分支/identity 分支需要一个明确的 pad_mask
        full_mask = torch.ones(BK, cond_rep["clock"].shape[1], dtype=torch.bool, device=device)
        cond_rep["pad_mask"] = full_mask
        branch_conds[0] = cond_rep
        if use_id_cfg:
            branch_conds[1]["pad_mask"] = full_mask
        branch_conds[-1]["pad_mask"][:, :Lc] = False

    hist_branch_idx = 1 + int(use_id_cfg)
    gen_device = generator.device if generator is not None else torch.device("cpu")
    # Generate noise on CPU with the same seeded generator as flow_sample so
    # baseline / controlled arms are strictly paired even when CFG branches
    # require extra forward passes.
    cpu_gen = torch.Generator(device="cpu").manual_seed(int(generator.initial_seed())) if generator is not None else None
    z = torch.randn(BK, Lh, F, generator=cpu_gen, device="cpu",
                    dtype=x_ctx_rep.dtype).to(device)

    lambda_is_zero = True
    if isinstance(ctrl_lambda, (list, tuple)):
        lambda_is_zero = all(float(x) == 0.0 for x in ctrl_lambda)
    else:
        try:
            lambda_is_zero = all(float(x) == 0.0 for x in ctrl_lambda)
        except TypeError:
            lambda_is_zero = float(ctrl_lambda) == 0.0
    U = None
    if U_tgt is not None and not lambda_is_zero:
        U = torch.as_tensor(U_tgt, dtype=torch.float32, device=device)
        if U.ndim == 1:
            U = U.view(-1, 1)          # 兼容旧的标量控制；PPT 标准输入是 [Lh,5]
        if U.shape[0] != Lh:
            raise ValueError(f"U_tgt must have Lh={Lh} rows, got {U.shape[0]}")
        if U.ndim == 2 and U.shape[1] != F:
            if U.shape[1] == 1:
                U = U.expand(-1, F)    # [Lh,1] 显式广播到 5 类特征
            else:
                raise ValueError(f"U_tgt must have {F} feature columns, got {U.shape[1]}")
        # [Lh,F] broadcast to [BK,Lh,F] — each of the 5 K-line features gets its own column
        U = U.unsqueeze(0)

    grid = torch.linspace(1.0, 0.0, steps + 1)
    for i in range(steps):
        t_cur, t_next = float(grid[i]), float(grid[i + 1])
        dt = t_cur - t_next
        z_full = torch.cat([x_ctx_rep, z], dim=1)
        t_vec = torch.full((BK,), t_cur, device=device, dtype=x_ctx_rep.dtype)
        with _autocast(precision, device):
            v_hat = _chunked_forward(model, z_full, t_vec, branch_conds[0], Lh, chunk_size).float()
        # PPT p.17 的 CFG 公式
        if use_id_cfg:
            v_noid = _chunked_forward(model, z_full, t_vec, branch_conds[1], Lh, chunk_size).float()
            v_hat = v_hat + (float(cfg_w) - 1.0) * (v_hat - v_noid)
        if use_hist_cfg:
            z_nohist = torch.cat([torch.zeros_like(x_ctx_rep), z], dim=1)
            v_nohist = _chunked_forward(model, z_nohist, t_vec, branch_conds[hist_branch_idx], Lh, chunk_size).float()
            v_hat = v_hat + (float(hist_cfg_w) - 1.0) * (v_hat - v_nohist)
        # GuidanceState 现在接受标量或 [5] 的逐特征强度。
        state = GuidanceState(U, ctrl_lambda, t_cur) if U is not None else None
        v = guide_velocity(v_hat, state)
        z = z - dt * v
    if float(scale_gate) != 0.0:
        z_mean = z.mean(dim=0, keepdim=True)
        z = z_mean + (1.0 + float(scale_gate)) * (z - z_mean)
    return z.unsqueeze(0).reshape(1, K, Lh, F)
