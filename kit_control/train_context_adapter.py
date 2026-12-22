#!/usr/bin/env python
"""Train a zero-initialised context adapter on top of a frozen KiT checkpoint.

Loss (plan §2)::

    L = maskedMSE(v_theta,psi(z_tau, tau | x, c), eps - y) + eta * ||delta||^2

Only adapter parameters are updated; the KiT backbone is frozen.  One flow time
is sampled per window (no ODE unrolling).  Windows are real daily OHLCV slices
from the KiT demo tree; context features are computed from *past-only* bars
(PIT) so no future information enters the control vector.

Run (with the pytorch conda env)::

    /opt/conda/envs/pytorch-2.1.1/bin/python kit_v1/train_context_adapter.py \
        --ckpt ckpt/step_market_284M/step_market_284M.pt \
        --data-root data --out ckpt/context_adapter.pt --steps 200 --device cuda
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

if __package__ in (None, ""):  # run as a script: put the repo root on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kit_control.paths import (ADAPTER_CKPT, CKPT_DIR, CONTEXT_DIR, DATA_DIR,
                               MAIN_CKPT, RESULTS_DIR, RUNTIME, ensure_kit_importable)
ensure_kit_importable()

from kit_v1.data.calendar import bars_per_day, gen_future_timestamps, load_trading_days  # noqa: E402
from kit_v1.data.features import FEATURE_NAMES, compute_features  # noqa: E402
from kit_v1.data.normalize import load_stats, normalize, stats_key  # noqa: E402
from kit_v1.infer.loader import load_model_and_config  # noqa: E402
from kit_control.model.context_adapter import (CONTEXT_GROUPS, ContextAdapter,
                                          ContextSpec, adapter_fingerprint)  # noqa: E402
from kit_control.context_sources.pit_context import PitContext  # noqa: E402
from kit_control.model.context_control import attach_adapter  # noqa: E402


# --------------------------------------------------------------------- context
def build_context_features(pit, anchor: pd.Timestamp) -> Dict[str, np.ndarray]:
    """Strict PIT context for one anchor from the unified context tables.

    Only records with ``available_at <= anchor`` are read (see PitContext).
    Groups without any published record at the anchor are masked off, so the
    adapter learns from whatever is genuinely available at that time.
    """
    q = pit.query(anchor + pd.Timedelta(hours=15))
    return {"features": q["features"], "mask": q["mask"],
            "age": q["age"], "quality": q["quality"]}


def make_sample(df: pd.DataFrame, end_idx: int, Lc: int, Lh: int,
                stats: Dict[str, float], soft_clip_c: float,
                half_life_days: float, inst_id: int, sector_id: int,
                pit=None):
    """Build one (x_ctx, cond, y_normalized, context) sample from a daily frame."""
    from kit_v1.infer.window import prepare_inference_window
    sub = df.iloc[:end_idx + 1]
    win = prepare_inference_window(
        sub, "ashare", "1d", Lc=Lc, Lh=Lh, stats=stats,
        soft_clip_c=soft_clip_c, half_life_days=half_life_days,
        sector_id=sector_id, inst_id=inst_id)
    if win["n_pad"] != 0:
        return None
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    v = df["volume"].to_numpy(dtype=np.float64)
    hl_bars = half_life_days * bars_per_day("ashare", "1d")
    fut = compute_features(o[end_idx + 1:end_idx + 1 + Lh],
                           h[end_idx + 1:end_idx + 1 + Lh],
                           l[end_idx + 1:end_idx + 1 + Lh],
                           c[end_idx + 1:end_idx + 1 + Lh],
                           v[end_idx + 1:end_idx + 1 + Lh], hl_bars)
    cols = []
    for name in FEATURE_NAMES:
        scale = float(stats[stats_key("ashare", "1d", name)])
        cols.append(normalize(fut[name], scale, c=soft_clip_c))
    y = np.stack(cols, axis=1).astype(np.float32)             # [Lh,5]
    anchor = pd.Timestamp(df["datetime"].iloc[end_idx])
    ctx = build_context_features(pit, anchor)
    return {"x_ctx": win["x_ctx"], "cond": win["cond"], "y": torch.from_numpy(y),
            "context": ctx, "anchor": str(anchor)}


# ------------------------------------------------------------------ dataset
class WindowCache:
    """Pre-build all valid windows for a set of instruments and a date range."""

    def __init__(self, args, stats, instruments):
        self.samples: List[dict] = []
        warmup = int(math.ceil(12.0 * args.half_life_days * bars_per_day("ashare", "1d"))) + 8
        self.pit = PitContext(args.context_dir,
                              groups=getattr(args, "context_groups", None))
        # the cache spans train+val; the split itself is applied by anchor date
        span_start = pd.Timestamp(args.train_start)
        span_end = pd.Timestamp(args.train_end)
        if getattr(args, "val_start", None):
            span_end = max(span_end, pd.Timestamp(args.val_start))
        if getattr(args, "val_end", None):
            span_end = max(span_end, pd.Timestamp(args.val_end))
        for code, info in instruments.items():
            pq = args.data_root / "ashare" / "1d" / f"{code}.parquet"
            if not pq.exists():
                continue
            df = pd.read_parquet(pq)
            ts = pd.DatetimeIndex(df["datetime"])
            mask = (ts >= span_start) & (ts <= span_end)
            idxs = np.flatnonzero(mask)
            for end in idxs:
                if end - warmup < 0 or end + args.Lh >= len(df):
                    continue
                # target window must stay within the cached span
                if not (ts[end + args.Lh] <= span_end):
                    continue
                try:
                    s = make_sample(df, int(end), args.Lc, args.Lh, stats,
                                    args.soft_clip_c, args.half_life_days,
                                    int(info.get("vocab_index", 0)), int(info.get("sector", 0)),
                                    pit=self.pit)
                except Exception:
                    continue
                if s is not None:
                    self.samples.append(s)
        print(f"[data] built {len(self.samples)} training windows from {len(instruments)} instruments")

    def __len__(self):
        return len(self.samples)


# ------------------------------------------------------------------ training
def train(args) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    model, cfg = load_model_and_config(str(args.ckpt), "300m", args.seed)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval().to(device)
    Lc, Lh = cfg.data.window_for("1d")
    args.Lc, args.Lh = Lc, Lh

    stats = load_stats(args.data_root / "stats.json")
    instruments = json.loads((args.data_root / "instruments.json").read_text(encoding="utf-8"))
    subset = dict(list(instruments.items())[:args.max_instruments]) if args.max_instruments else instruments
    cache = WindowCache(args, stats, subset)
    if not cache.samples:
        raise SystemExit("no training windows available")

    # estimate normalisation stats from training contexts only (never the val block)
    anchors_all = np.array([s["anchor"] for s in cache.samples])
    val_cut = pd.Timestamp(args.val_start).strftime("%Y-%m-%d") if args.val_start else None
    train_idx = np.flatnonzero(anchors_all < val_cut) if val_cut else np.arange(len(cache.samples))
    val_idx = np.flatnonzero(anchors_all >= val_cut) if val_cut else np.array([], dtype=int)
    if val_cut:
        print(f"[data] train={len(train_idx)} val={len(val_idx)} (cut {val_cut})", flush=True)
    if len(train_idx) == 0:
        raise SystemExit("no training windows before the validation cut")
    feats = torch.from_numpy(np.stack([cache.samples[int(i)]["context"]["features"] for i in train_idx]))
    spec = ContextSpec()
    adapter = ContextAdapter(spec, cfg.model.d_model, hidden=args.hidden).to(device)
    adapter.estimate_norm_stats(feats)
    ctl = attach_adapter(model, adapter, lambda_ctx=args.lambda_ctx)
    opt = torch.optim.AdamW([p for p in adapter.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=args.weight_decay)

    # hold out the last part of the window for validation (by anchor date)
    def eval_loss(indices, n_max: int = 64) -> float:
        """Held-out masked MSE, deterministic tau/noise per sample."""
        if len(indices) == 0:
            return float("nan")
        losses = []
        with torch.no_grad():
            for idx in indices[:n_max]:
                s = cache.samples[int(idx)]
                ctx = s["context"]
                ctl.set_context(torch.from_numpy(ctx["features"]).float().to(device),
                                torch.from_numpy(ctx["mask"]).float().to(device),
                                torch.from_numpy(ctx["age"]).float().to(device),
                                torch.from_numpy(ctx["quality"]).float().to(device))
                y = s["y"].to(device)
                rng = np.random.default_rng(int(idx))
                tau = float(rng.uniform(0, 1))
                eps = torch.from_numpy(rng.standard_normal(y.shape).astype(np.float32)).to(device)
                z_tgt = (1 - tau) * y + tau * eps
                z = torch.cat([s["x_ctx"].to(device), z_tgt.unsqueeze(0)], dim=1)
                cond = {k: v.to(device) for k, v in s["cond"].items()}
                v = model(z, torch.full((1,), tau, device=device), cond, Lh)
                losses.append(float(F.mse_loss(v.float(), (eps - y).unsqueeze(0))))
        ctl.clear_context()
        return float(np.mean(losses))

    print(f"[eval] before training: val_mse={eval_loss(val_idx):.6f}", flush=True)
    t0 = time.time()
    step = 0
    running = []
    for epoch in range(args.epochs):
        order = np.random.permutation(train_idx)
        opt.zero_grad(set_to_none=True)
        accum = 0
        accum_mse = []
        accum_reg = []
        for idx in order:
            s = cache.samples[idx]
            x_ctx = s["x_ctx"].to(device)
            cond = {k: v.to(device) for k, v in s["cond"].items()}
            y = s["y"].to(device)
            B = x_ctx.shape[0]
            # context batch may be smaller than B*K during sampling; here B=1
            ctx = s["context"]
            ctl.set_context(torch.from_numpy(ctx["features"]).float().to(device),
                            torch.from_numpy(ctx["mask"]).float().to(device),
                            torch.from_numpy(ctx["age"]).float().to(device),
                            torch.from_numpy(ctx["quality"]).float().to(device))
            # sample tau and noise
            tau = float(np.random.uniform(0, 1))
            eps = torch.randn_like(y)
            z_tgt = (1 - tau) * y + tau * eps
            z = torch.cat([x_ctx, z_tgt.unsqueeze(0)], dim=1)
            tvec = torch.full((B,), tau, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False):
                v = model(z, tvec, cond, Lh)
            loss_mse = F.mse_loss(v.float(), (eps - y).unsqueeze(0))
            delta = ctl.delta()
            loss_reg = delta.square().mean() if delta is not None else 0.0
            loss = (loss_mse + args.eta * loss_reg) / args.grad_accum
            loss.backward()
            accum_mse.append(float(loss_mse))
            accum_reg.append(float(loss_reg))
            accum += 1
            if accum < args.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            accum = 0
            running.append(float(np.mean(accum_mse)))
            accum_mse, accum_reg = [], []
            step += 1
            if step % args.log_every == 0:
                print(f"[step {step}] loss={np.mean(running[-args.log_every:]):.6f} "
                      f"elapsed={time.time()-t0:.0f}s", flush=True)
            if step >= args.steps:
                break
        if step >= args.steps:
            break

    val_mse = eval_loss(val_idx)
    train_mse = eval_loss(train_idx)
    ctl.detach()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": adapter.state_dict(), "spec": spec.to_dict(),
                "ckpt": str(args.ckpt), "ckpt_sha256": adapter_fingerprint(str(args.ckpt), spec),
                "lambda_ctx": args.lambda_ctx, "steps": step, "loss": float(np.mean(running[-10:])),
                "val_mse": val_mse, "train_mse": train_mse, "hidden": args.hidden,
                "config": {"Lc": Lc, "Lh": Lh, "eta": args.eta, "lr": args.lr,
                           "train_start": args.train_start, "train_end": args.train_end,
                           "val_start": args.val_start}},
               out)
    print(f"[done] saved adapter to {out} ({step} steps, {time.time()-t0:.0f}s) "
          f"train_mse={train_mse:.6f} val_mse={val_mse:.6f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, default=MAIN_CKPT)
    ap.add_argument("--data-root", type=Path, default=DATA_DIR)
    ap.add_argument("--out", type=Path, default=ADAPTER_CKPT)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--train-start", default="2024-01-01")
    ap.add_argument("--train-end", default="2025-09-30",
                    help="strictly before --val-start (no train/val overlap)")
    ap.add_argument("--val-start", default="2025-10-01",
                    help="anchors on/after this date are held out for early stopping")
    ap.add_argument("--context-dir", type=Path, default=CONTEXT_DIR)
    ap.add_argument("--max-instruments", type=int, default=0, help="0 = all instruments")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--grad-accum", type=int, default=16, help="samples averaged per optimizer step")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--eta", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--lambda-ctx", type=float, default=1.0)
    ap.add_argument("--half-life-days", type=float, default=5.0)
    ap.add_argument("--soft-clip-c", type=float, default=6.0)
    ap.add_argument("--context-groups", default=None,
                    help="comma separated subset of macro,industry,policy,sentiment for AdaLN")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=10)
    args = ap.parse_args()
    if args.val_start and str(args.train_end) >= str(args.val_start):
        ap.error("--train-end must be strictly earlier than --val-start (strict walk-forward split)")
    train(args)


if __name__ == "__main__":
    main()
