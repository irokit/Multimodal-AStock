#!/usr/bin/env python
"""Train the per-bar event embedding (Step-4 思路二, position B).

Three changes over the original velocity-MSE trainer:

1. 真实终点 CRPS：把采样出的归一化路径还原为 OHLCV，计算 K 条 20 日终点收益相对真实终点收益的经验 CRPS。这与正式评估完全同口径。
2. 逐 bar 分布损失：把 [K,Lh,5] 路径与真实 [Lh,5] 特征逐根逐列比较，直接监督 B 的 [Lh,5] 控制表要改变的五类 K 线特征。
3. 可信度门控：PerBarEventEmbedding 输出乘以 g(S,I,D,age,n)，无新闻时恒为 0；低质文本只产生很小扰动。

支持两阶段训练：先做 velocity MSE warmup，再切换到路径 CRPS 精调。单卡运行或 torchrun 两卡 DDP 均可。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kit_control.paths import (CONTEXT_DIR, DATA_DIR, MAIN_CKPT, RUNTIME,  # noqa: E402
                               ensure_kit_importable)
ensure_kit_importable()

from kit_v1.infer.loader import load_model_and_config  # noqa: E402
from kit_v1.infer.postprocess import denormalize_paths, paths_to_ohlcv  # noqa: E402
from kit_control.model.control_signal import (StockSentiment,  # noqa: E402
                                             build_risk_control_signal,
                                             build_signal_from_stock_sentiment)
from kit_control.model.event_control import EventControl, PerBarEventEmbedding  # noqa: E402


@dataclass
class DistInfo:
    enabled: bool
    rank: int
    world_size: int
    local_rank: int
    device: torch.device


def _init_distributed(requested_device: str) -> DistInfo:
    world_size = int(os.environ.get("WORLD_SIZE", "1") or "1")
    rank = int(os.environ.get("RANK", "0") or "0")
    local_rank = int(os.environ.get("LOCAL_RANK", "0") or "0")
    enabled = world_size > 1
    if enabled:
        if not torch.cuda.is_available():
            raise SystemExit("DDP B training requires CUDA")
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
    if requested_device != "cuda" or not torch.cuda.is_available():
        if enabled:
            raise SystemExit("DDP B training requires --device cuda")
        device = torch.device(requested_device)
    else:
        device = torch.device(f"cuda:{local_rank}") if enabled else torch.device(requested_device)
    return DistInfo(enabled, rank, world_size, local_rank, device)


def _is_main(d: DistInfo) -> bool:
    return d.rank == 0


def _log(d: DistInfo, message: str) -> None:
    if _is_main(d):
        print(message, flush=True)


# ------------------------------------------------------------------ losses
def _crps_1d(samples: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Empirical CRPS for [K] samples against a scalar target; differentiable."""
    x = samples.float().reshape(-1)
    y = torch.as_tensor(float(target), dtype=x.dtype, device=x.device)
    n = x.numel()
    return (x - y).abs().mean() - 0.5 * (x[:, None] - x[None, :]).abs().sum() / (n * n)


def _terminal_log_returns(paths: torch.Tensor, win: Dict, stats: Dict[str, float],
                          cfg, c: float) -> torch.Tensor:
    """[1,K,Lh,5] 归一化路径 -> [K] 真实尺度的 20 日终点对数收益。

    完全在 PyTorch 中计算：归一化特征逆变换为 ``atanh(x/c) * c * scale``，
    而 close 的累计对数收益就是所有 bar 的 ``r_gap + r_body`` 之和。
    这样噪声 z -> 模型输出 -> 采样路径 -> 终点收益 -> CRPS 的梯度链完整可回传。
    """
    from kit_v1.data.normalize import stats_key  # noqa: E402

    x = paths.float()
    if x.ndim != 4 or x.shape[0] != 1:
        raise ValueError(f"expected [1,K,Lh,5] paths, got {tuple(x.shape)}")
    c = float(c)
    eps = 1e-6
    r = (x / c).clamp(min=-(1.0 - eps), max=1.0 - eps)
    scales = [float(stats[stats_key("ashare", "1d", name)])
              for name in ("r_gap", "r_body")]
    gap = torch.atanh(r[..., 0]) * c * scales[0]
    body = torch.atanh(r[..., 1]) * c * scales[1]
    return (gap + body).sum(dim=-1)[0]


def _crps_from_paths(paths: torch.Tensor, realised_norm: float) -> torch.Tensor:
    """旧版代理（保留兼容）；不再作为主要训练目标。"""
    x = paths[:, :, 1].reshape(-1).float()
    y = torch.as_tensor(float(realised_norm), dtype=x.dtype, device=x.device)
    n = x.numel()
    return (x - y).abs().mean() - 0.5 * (x[:, None] - x[None, :]).abs().mean()


def _all_gather_variable(x: torch.Tensor, dist_info: DistInfo) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather [n_local,...] tensors of possibly different lengths; return values, valid mask."""
    if not dist_info.enabled:
        return x, torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
    n = torch.as_tensor(x.shape[0], device=x.device, dtype=torch.long)
    n_max = n.clone()
    dist.all_reduce(n_max, op=dist.ReduceOp.MAX)
    cap = int(n_max.item())
    pad_shape = (cap,) + tuple(x.shape[1:])
    x_pad = x.new_zeros(pad_shape)
    x_pad[: x.shape[0]] = x
    gathered = [torch.zeros_like(x_pad) for _ in range(dist_info.world_size)]
    dist.all_gather(gathered, x_pad)
    counts = [torch.zeros(1, device=x.device, dtype=torch.long)
              for _ in range(dist_info.world_size)]
    dist.all_gather(counts, n.view(1))
    arange = torch.arange(cap, device=x.device)
    valid = torch.cat([arange < int(c.item()) for c in counts])
    return torch.cat(gathered), valid


def _distributed_crps_1d(x_local: torch.Tensor, y_local: torch.Tensor,
                         dist_info: DistInfo) -> torch.Tensor:
    """Exact CRPS when K samples are split across DDP ranks.

    y_local is only used on rank 0 to avoid broadcasting the label; all ranks need
    the same scalar y so we broadcast it from rank 0.
    """
    if not dist_info.enabled:
        return _crps_1d(x_local, y_local)
    x_all, valid = _all_gather_variable(x_local.float(), dist_info)
    y_vec = y_local.reshape(1).clone()
    dist.broadcast(y_vec, src=0)
    n = valid.sum().clamp(min=1).float()
    diff = (x_all[:, None] - x_all[None, :]).abs()
    m = valid[:, None] & valid[None, :]
    crps = (((x_all - y_vec[0]).abs() * valid).sum() / n
            - 0.5 * (diff * m).sum() / (n * n))
    return crps / dist_info.world_size  # DDP averages gradients


def _bar_distribution_loss(paths: torch.Tensor, y: torch.Tensor,
                           dist_info: DistInfo, weights: torch.Tensor) -> torch.Tensor:
    """[K,Lh,5] samples vs [Lh,5] realised features, averaged over bars/features."""
    x_local = paths.float().squeeze(0)       # [k_rank,Lh,5]
    x_all, valid = _all_gather_variable(x_local, dist_info)  # [K,Lh,5]
    n = valid.sum().clamp(min=1).float()
    diff_obs = (x_all - y.float()[None]).abs()        # [K,Lh,5]
    pair = (x_all[:, None] - x_all[None, :]).abs()      # [K,K,Lh,5]
    m = valid[:, None] & valid[None, :]                # [K,K]
    diff_obs = diff_obs.sum(dim=0)                     # [Lh,5]
    pair = (pair * m[:, :, None, None]).sum(dim=(0, 1))  # [Lh,5]
    per_bar_feat = diff_obs / n - 0.5 * pair / (n * n)
    weights = weights.view(1, 5)
    loss = (per_bar_feat * weights).mean()
    return loss / dist_info.world_size if dist_info.enabled else loss


# ---------------------------------------------------------------- sampling
def _sample_path_chunk(model, x_ctx, cond, Lh, steps, n_paths, seed, device,
                       chunk, precision, start, end):
    from kit_v1.infer.sampler import _autocast, _chunked_forward
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    n = end - start
    B, _, F = x_ctx.shape
    x_rep = x_ctx.to(device).repeat_interleave(n, dim=0)
    cond_rep = {k: v.to(device).repeat_interleave(n, dim=0) for k, v in cond.items()}
    z = torch.randn(n * B, Lh, F, generator=g, device="cpu", dtype=x_rep.dtype).to(device)
    grid = torch.linspace(1.0, 0.0, steps + 1)
    for i in range(steps):
        t_cur, t_next = float(grid[i]), float(grid[i + 1])
        z_full = torch.cat([x_rep, z], dim=1)
        t_vec = torch.full((n * B,), t_cur, device=device, dtype=x_rep.dtype)
        with _autocast(precision, device):
            v = _chunked_forward(model, z_full, t_vec, cond_rep, Lh,
                                 max(1, int(chunk))).float()
        z = z - (t_cur - t_next) * v
        del z_full, v
    return z


def _sample_paths(model, x_ctx, cond, Lh, steps, n_paths, seed, device,
                  chunk, precision):
    chunks = []
    step = max(1, int(chunk))
    for start in range(0, int(n_paths), step):
        chunks.append(_sample_path_chunk(
            model, x_ctx, cond, Lh, steps, n_paths, int(seed) + start,
            device, 1, precision, start, min(start + step, int(n_paths))))
    return torch.cat(chunks, dim=0).unsqueeze(0)   # [1,K,Lh,F]


def _sample_batch(model, s, Lh, args, device, seed, d: DistInfo):
    x_ctx = s["x_ctx"].to(device)
    cond = {k: v.to(device) for k, v in s["cond"].items()}
    K = int(args.crps_paths)
    if not d.enabled:
        return _sample_paths(model, x_ctx, cond, Lh, args.crps_steps, K,
                             seed, device, args.chunk, args.precision)
    per_rank, extra = divmod(K, d.world_size)
    k_rank = per_rank + int(d.rank < extra)
    if k_rank == 0:
        return None
    start = d.rank * per_rank + min(d.rank, extra)
    return _sample_paths(model, x_ctx, cond, Lh, args.crps_steps, k_rank,
                         int(seed) + start, device, args.chunk, args.precision)


# ------------------------------------------------------------------- data
def _build_samples(args, cfg, Lc, Lh, device) -> Tuple[List[Dict], int]:
    sent = StockSentiment(args.sentiment_per_stock)
    instruments = json.loads((args.data_root / "instruments.json").read_text(encoding="utf-8"))
    if args.max_instruments:
        instruments = dict(list(instruments.items())[:args.max_instruments])
    from kit_control.train_context_adapter import make_sample  # noqa: E402
    from kit_v1.data.normalize import load_stats, denormalize, stats_key  # noqa: E402

    class _NoContext:
        def query(self, anchor):
            return {"features": np.zeros(16, dtype=np.float32),
                    "mask": np.zeros(4, dtype=np.float32),
                    "age": np.zeros(4, dtype=np.float32),
                    "quality": np.zeros(4, dtype=np.float32)}

    stats = load_stats(args.data_root / "stats.json")
    warmup = int(math.ceil(12.0 * cfg.data.vol_ema_half_life_days * max(1, Lc / 250.0))) + 8
    samples: List[Dict] = []
    for code, info in instruments.items():
        pq = args.data_root / "ashare" / "1d" / f"{code}.parquet"
        if not pq.exists():
            continue
        df = pd.read_parquet(pq)
        ts = pd.DatetimeIndex(df["datetime"])
        for end in np.flatnonzero((ts >= pd.Timestamp(args.train_start))
                                 & (ts <= pd.Timestamp(args.train_end))):
            if end - warmup < 0 or end + Lh >= len(df):
                continue
            s = make_sample(df, int(end), Lc, Lh, stats, cfg.data.soft_clip_c,
                            cfg.data.vol_ema_half_life_days,
                            int(info.get("vocab_index", 0)), int(info.get("sector", 0)),
                            pit=_NoContext())
            if s is None:
                continue
            # make_sample only returns the normalised future features; derive the
            # realised terminal close from the same [Lh,5] features.  This is a
            # deterministic inverse and needs no extra future-data lookup.
            y_np = np.asarray(s["y"], dtype=np.float64)
            de_y = denormalize(y_np, float(stats[stats_key("ashare", "1d", "r_body")]),
                               c=cfg.data.soft_clip_c)
            de_gap = denormalize(y_np[:, 0], float(stats[stats_key("ashare", "1d", "r_gap")]),
                                 c=cfg.data.soft_clip_c)
            prev_close = float(df["close"].iloc[end])
            last_close = float(prev_close * np.exp(np.sum(de_gap + de_y[:, 1])))
            q = sent.query(code, pd.Timestamp(s["anchor"]) + pd.Timedelta(hours=15))
            # 2022+ 数据过滤：早期文本质量低，避免用噪声训练 B
            if args.min_text_year and q is not None:
                anchor_year = int(str(s["anchor"])[:4])
                if anchor_year < int(args.min_text_year):
                    q = None
            if args.signal_version == "v2":
                sig = build_risk_control_signal(q, Lh=Lh,
                                                half_life_bars=args.half_life_bars)
            else:
                sig = build_signal_from_stock_sentiment(q, Lh=Lh,
                                                        half_life_bars=args.half_life_bars)
            s["U"] = sig.U
            # 文本可信度四要素：方向强度、冲击强度、分歧惩罚、时效/新闻量
            s["q"] = np.asarray([
                abs(sig.S_ext), sig.I_ext, 1.0 - sig.D_ext,
                math.exp(-q["age_days"] / 30.0) if q else 0.0,
                min(1.0, math.log1p(q["n_news"]) / 2.0) if q else 0.0,
            ], dtype=np.float32)
            # 真实终点收益：由 make_sample 的 [Lh,5] 标签确定性反演，不额外读取未来数据。
            s["realised_terminal_ret"] = math.log(last_close / prev_close)
            # 生成路径的 OHLCV 重建需要 prev_close/prev_ema/half_life_bars。
            # make_sample 未返回这些字段，因此从 win 重新构造（与训练样本完全同一窗口）。
            from kit_v1.infer.window import prepare_inference_window  # noqa: E402
            sub = df.iloc[: end + 1]
            win = prepare_inference_window(
                sub, "ashare", "1d", Lc=Lc, Lh=Lh, stats=stats,
                soft_clip_c=cfg.data.soft_clip_c,
                half_life_days=cfg.data.vol_ema_half_life_days,
                sector_id=int(info.get("sector", 0)),
                inst_id=int(info.get("vocab_index", 0)))
            s["win"] = {"prev_close": float(win["prev_close"]),
                        "prev_ema": float(win["prev_ema"]),
                        "half_life_bars": float(win["half_life_bars"])}
            s["code"] = code
            samples.append(s)
    n_news = sum(bool(np.abs(s["U"]).max() > 0) for s in samples)
    if args.max_no_news_frac is not None and n_news:
        rng = np.random.default_rng(args.seed)
        news_idx = [i for i, s in enumerate(samples) if np.abs(s["U"]).max() > 0]
        none_idx = [i for i, s in enumerate(samples) if np.abs(s["U"]).max() == 0]
        keep_none = int(min(len(none_idx), n_news * args.max_no_news_frac /
                            max(1e-6, 1 - args.max_no_news_frac)))
        keep = news_idx + list(rng.choice(none_idx, size=keep_none, replace=False))
        samples = [samples[i] for i in sorted(keep)]
    return samples, n_news


# ------------------------------------------------------------------ train
def train(args) -> Path:
    d = _init_distributed(args.device)
    torch.manual_seed(args.seed + d.rank)
    np.random.seed(args.seed + d.rank)
    device = d.device

    model, cfg = load_model_and_config(str(args.ckpt), "300m", args.seed)
    for p in model.parameters():
        p.requires_grad_(False)
    if args.grad_ckpt:
        cfg.model.use_activation_checkpointing = True
        model.cfg.use_activation_checkpointing = True
        model.train()
        model.to(device)
    else:
        model.eval().to(device)
    Lc, Lh = cfg.data.window_for("1d")

    samples, n_news = _build_samples(args, cfg, Lc, Lh, device)
    _log(d, f"[data] {len(samples)} samples, {n_news} with news "
           f"({n_news / max(1, len(samples)):.3f})")
    if not samples:
        raise SystemExit("no training samples")

    emb = PerBarEventEmbedding(cfg.model.d_model, hidden=args.hidden).to(device)
    ctl = EventControl(model, emb).attach()
    gate = torch.nn.Sequential(
        torch.nn.Linear(5, 16), torch.nn.SiLU(), torch.nn.Linear(16, 1),
        torch.nn.Sigmoid()).to(device)
    # gate 输出严格位于 [0, 1]；sigmoid 不会像 tanh 那样产生负缩放翻转事件方向。
    nn.init.normal_(gate[-2].weight, mean=0.0, std=0.05)
    nn.init.constant_(gate[-2].bias, 1.0)
    # sigmoid(1)=0.73: the initial gate must be clearly non-zero or the
    # zero-initialised event projection receives no gradient forever.
    if d.enabled:
        gate = DDP(gate, device_ids=[device.index])

    from kit_v1.data.normalize import load_stats  # noqa: E402
    stats = load_stats(args.data_root / "stats.json")
    feat_weights = torch.tensor(
        [float(x) for x in args.bar_weights.split(",")], dtype=torch.float32,
        device=device)
    if feat_weights.numel() != 5:
        raise SystemExit("--bar-weights must contain 5 floats")

    params = list(emb.parameters()) + list(gate.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    # 当前 q 向量使用 |S|，无法区分利好/利空；这里保留与历史 checkpoint 相同的
    # 5 维接口，但 gate 只决定“注入多少”，方向仍由 U 的原始符号保持。
    gate_q: Dict[int, torch.Tensor] = {}

    def gate_fn(U: torch.Tensor, q: Optional[torch.Tensor] = None) -> torch.Tensor:
        if q is None:
            return torch.zeros((), dtype=torch.float32, device=device)
        raw = gate(q.to(device).view(1, -1)).squeeze(0)
        return args.gate_min + (1.0 - args.gate_min) * raw

    # 门控必须在 EventControl 的 hook 内作用于实际注入的 embedding。
    # set_control 同时缓存本样本的 q，使 hook 与训练/评估使用完全相同的门控路径。
    def set_control(U, q=None):
        U_t = torch.as_tensor(U, dtype=torch.float32, device=device)
        if q is not None:
            gate_q[int(U_t.device.index or 0)] = torch.as_tensor(q, dtype=torch.float32, device=device)
        ctl._U = U_t
        ctl.last_embedding = None

    def _gated(U: torch.Tensor) -> torch.Tensor:
        q = gate_q.get(int(U.device.index or 0))
        return gate_fn(U, q)

    ctl.set_gate(_gated)

    t0 = time.time()
    for phase in range(2):
        if phase == 0 and args.warmup_steps <= 0:
            continue
        if phase == 1:
            # 精调阶段降低学习率，防止 K=4 的 CRPS 梯度破坏已学的尺度
            for pg in opt.param_groups:
                pg["lr"] = args.lr * args.phase2_lr_scale
        phase_name = "warmup" if phase == 0 else "crps"
        _log(d, f"[phase {phase_name}] lr={opt.param_groups[0]['lr']:.2e}")
        for pg in opt.param_groups:
            pg["lr"] = args.lr if phase == 0 else args.lr * args.phase2_lr_scale

        order = np.random.permutation(len(samples))
        local_indices = order[d.rank::d.world_size]
        if args.max_steps:
            local_indices = local_indices[: int(args.max_steps)]
        accum, running = 0, []
        for step, i in enumerate(local_indices):
            s = samples[int(i)]
            x_ctx = s["x_ctx"].to(device)
            cond = {k: v.to(device) for k, v in s["cond"].items()}
            y = s["y"].to(device)
            tau = float(np.random.uniform(0, 1))
            eps = torch.randn_like(y)
            z = torch.cat([x_ctx, ((1 - tau) * y + tau * eps).unsqueeze(0)], dim=1)
            set_control(torch.from_numpy(s["U"]).to(device),
                        torch.from_numpy(s["q"]).to(device))
            with torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" \
                    else torch.autocast("cpu", enabled=False):
                v = model(z, torch.full((1,), tau, device=device), cond, Lh).float()
            mse = F.mse_loss(v, (eps - y).unsqueeze(0))
            # ACE warmup: supervise the gated embedding directly toward the
            # scaled control target.  This provides dense gradient even when
            # path-level CRPS is sampled only every few steps.
            emb_reg = torch.zeros_like(y) if ctl.last_embedding is None else ctl.last_embedding
            # Project d_model embedding to the 5 K-line features for dense
            # supervision.  A fixed random projection is enough: the objective
            # is to force a non-zero, event-conditioned embedding, not to learn
            # a separate exact decoder.
            if "emb_readout" not in locals():
                g = torch.Generator(device=device).manual_seed(args.seed + 777)
                emb_readout = torch.randn(
                    (emb_reg.shape[-1], y.shape[-1]), generator=g,
                    dtype=torch.float32, device=device) / math.sqrt(y.shape[-1])
            if args.w_dir > 0:
                pred_feat = emb_reg.float() @ emb_readout
                dense_loss = F.mse_loss(pred_feat, y * args.embed_scale)
            else:
                dense_loss = 0.0
            loss = (args.w_mse * mse + args.eta * emb_reg.square().mean()
                    + args.w_dir * dense_loss)

            if phase == 1 and (step % args.crps_every == 0):
                paths = _sample_batch(model, s, Lh, args, device,
                                      args.seed + phase * 1000000 + int(i), d)
                if paths is not None:
                    # 真实终点收益 CRPS：与正式评估完全同口径
                    r_gen = _terminal_log_returns(paths, s["win"], stats, cfg,
                                                  cfg.data.soft_clip_c)
                    r_true = float(s["realised_terminal_ret"])
                    term = _distributed_crps_1d(
                        r_gen, torch.as_tensor(r_true, device=device), d)
                    # 逐 bar 五特征 CRPS：直接监督控制表 U 要改变的 K 线结构
                    bar = _bar_distribution_loss(paths, y, d, feat_weights)
                    loss = loss + args.w_terminal * term + args.w_bar * bar
            (loss / args.grad_accum).backward()
            accum += 1
            running.append(float(mse.detach()))
            if accum % args.grad_accum == 0 or step == len(local_indices) - 1:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                accum = 0
            if step % args.log_every == 0:
                _log(d, f"[ep {phase_name} rank{d.rank} step {step}/{len(local_indices)}] "
                        f"mse={np.mean(running[-args.log_every:]):.6f} "
                        f"elapsed={time.time()-t0:.0f}s")
            if phase == 0 and (step + 1) >= args.warmup_steps:
                break

    ctl.detach()
    if d.enabled:
        dist.barrier()
    if _is_main(d):
        args.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": emb.state_dict(), "gate_state_dict": gate.state_dict(),
                    "hidden": args.hidden,
                    "config": {"half_life_bars": args.half_life_bars, "eta": args.eta,
                               "w_terminal": args.w_terminal, "w_bar": args.w_bar,
                               "w_mse": args.w_mse, "w_dir": args.w_dir,
                               "signal": "exact_terminal_and_bar_crps_gated",
                               "train_start": args.train_start, "train_end": args.train_end,
                               "n_samples": len(samples), "n_news": n_news,
                               "world_size": d.world_size,
                               "crps_steps": args.crps_steps,
                               "crps_paths": args.crps_paths,
                               "gate_min": args.gate_min,
                               "gate_type": "sigmoid",
                               "signal_version": args.signal_version,
                               "signal": "exact_terminal_and_bar_crps_gated_v2",
                               "warmup_steps": args.warmup_steps}},
                   args.out)
        _log(d, f"[done] saved {args.out}")
    if d.enabled:
        dist.destroy_process_group()
    return args.out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, default=MAIN_CKPT)
    ap.add_argument("--data-root", type=Path, default=DATA_DIR)
    ap.add_argument("--sentiment-per-stock", type=Path,
                    default=CONTEXT_DIR / "sentiment_per_stock_before_announcements.parquet",
                    help="PIT per-stock sentiment; news/research-only is the default "
                         "because the diagnostic shows announcement-heavy S has no return IC")
    ap.add_argument("--out", type=Path, default=RUNTIME / "event_embedding.pt")
    ap.add_argument("--train-start", default="2017-01-01")
    ap.add_argument("--train-end", default="2021-12-31",
                    help="strict walk-forward: must end before the earliest evaluation fold test window")
    ap.add_argument("--signal-version", choices=("v1", "v2"), default="v2",
                    help="v1 = sentiment-direction drive; v2 = PIT attention/disagreement risk control")
    ap.add_argument("--min-text-year", type=int, default=0,
                    help="treat news before this year as absent (e.g. 2022)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--phase2-lr-scale", type=float, default=0.5)
    ap.add_argument("--gate-min", type=float, default=0.05,
                    help="minimum gate scale when U is non-zero")
    ap.add_argument("--warmup-steps", type=int, default=2000)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--eta", type=float, default=1e-4)
    ap.add_argument("--w-mse", type=float, default=0.05)
    ap.add_argument("--w-terminal", type=float, default=0.7)
    ap.add_argument("--w-bar", type=float, default=0.3)
    ap.add_argument("--w-dir", type=float, default=1.0,
                    help="ACE-style direct embedding regression weight")
    ap.add_argument("--embed-scale", type=float, default=0.2,
                    help="target fraction of the real future feature vector")
    ap.add_argument("--bar-weights", default="0.15,0.35,0.15,0.15,0.20")
    ap.add_argument("--crps-every", type=int, default=5)
    ap.add_argument("--crps-steps", type=int, default=4)
    ap.add_argument("--crps-paths", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=2)
    ap.add_argument("--precision", default="bf16", choices=("fp32", "bf16", "fp16"))
    ap.add_argument("--half-life-bars", type=float, default=8.0)
    ap.add_argument("--max-instruments", type=int, default=0)
    ap.add_argument("--max-no-news-frac", type=float, default=0.5)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
