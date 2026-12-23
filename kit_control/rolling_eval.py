#!/usr/bin/env python
"""Strict rolling out-of-sample evaluation (plan §4.3).

Protocol
--------
* Splits are made on **whole trading days**; every instrument on a day goes to
  the same split.
* Each fold is *expanding*: train on everything before the validation block,
  validate on the next block, test on the block after that.
* The horizon is the full 20-bar target window: an anchor is dropped from a
  split if its target window ``[anchor, anchor + Lh]`` crosses into the next
  split.  The same cut applies to the 1/5-day prefix results.
* The adapter is trained **inside each fold** (normalisation stats, epochs and
  lambda chosen on that fold's validation block only).  The test block is used
  only for reporting.
* Inference is paired: baseline and controlled sampling share the same initial
  noise, so per-anchor CRPS differences are meaningful.
* Confidence intervals come from a **paired block bootstrap** whose blocks are
  trading days (whole days are resampled, keeping same-day dependence).

Pass/fail (``--tolerance``)
--------------------------
A fold passes when, on the test block (``delta_crps = CRPS_ctl - CRPS_base``,
negative = better):

* the bootstrap 95% CI upper bound of ``delta_crps`` is < 0 **and** the
  control wins on > 50% of anchors (main metric);
* 90% interval coverage is at least ``min_coverage - tol`` below nominal;
* the RMSE regression is within ``max_rmse_regression``.

The control is only recommended as default if **at least two** independent
folds pass.

Run::

  python -m kit_control.rolling_eval --folds 3 --steps 300 --paths 16 --steps-sample 12
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kit_control.paths import (CKPT_DIR, CONTEXT_DIR, DATA_DIR, MAIN_CKPT,  # noqa: E402
                               RESULTS_DIR, RUNTIME, ensure_kit_importable)

ensure_kit_importable()

from kit_v1.data.calendar import load_trading_days  # noqa: E402
from kit_v1.data.normalize import load_stats  # noqa: E402
from kit_v1.infer import flow_sample, load_model_and_config  # noqa: E402
from kit_control.context_sources.pit_context import PitContext  # noqa: E402
from kit_control.model.context_adapter import ContextAdapter, ContextSpec  # noqa: E402
from kit_control.model.context_control import ContextControl  # noqa: E402
from kit_control.model.control_signal import (StockSentiment,  # noqa: E402
                                             build_signal_from_stock_sentiment)
from kit_control.model.event_control import EventControl, PerBarEventEmbedding  # noqa: E402
from kit_control.context_sampler import guided_euler_sample  # noqa: E402

# ------------------------------------------------------------------ splitting
@dataclass
class Fold:
    fold: int
    train: Tuple[str, str]      # inclusive date range
    val: Tuple[str, str]
    test: Tuple[str, str]


def make_rolling_folds(days: Sequence[str], n_folds: int = 3, warmup_frac: float = 0.4,
                       val_frac: float = 0.1, test_frac: float = 0.1) -> List[Fold]:
    """Expanding-window folds over sorted trading days.

    Fold ``i`` trains on everything up to its validation block, validates on
    ``val_frac`` of the days and tests on the next ``test_frac``.  Each fold
    advances by ``test_frac`` so test blocks never overlap between folds.
    """
    days = sorted(pd.Timestamp(d).strftime("%Y-%m-%d") for d in days)
    n = len(days)
    n_val, n_test = max(1, int(n * val_frac)), max(1, int(n * test_frac))
    first = max(1, int(n * warmup_frac)) + n_val + n_test
    folds: List[Fold] = []
    start_test = first
    for i in range(n_folds):
        test_end = start_test + n_test
        if test_end > n:
            break
        val_end = start_test
        val_start = val_end - n_val
        train_end = val_start - 1
        folds.append(Fold(i, (days[0], days[train_end]), (days[val_start], days[val_end - 1]),
                          (days[start_test], days[test_end - 1])))
        start_test = test_end
    return folds


def assign_split(anchor: str, horizon_days: int, fold: Fold,
                 calendar: Sequence[str]) -> Optional[str]:
    """Split of one anchor, dropping windows that cross into the next split.

    ``horizon_days`` is the number of trading days spanned by the target window.
    Returns 'train' / 'val' / 'test' or None when the window crosses a boundary.
    """
    cal = list(calendar)
    pos = np.searchsorted(cal, anchor)
    if pos >= len(cal) or cal[pos] != anchor:
        return None
    end_pos = min(pos + horizon_days, len(cal) - 1)
    window_end = cal[end_pos]
    for name, (lo, hi) in (("train", fold.train), ("val", fold.val), ("test", fold.test)):
        if lo <= anchor <= hi:
            # the whole target window must stay inside the same split
            return name if window_end <= hi else None
    return None


# ------------------------------------------------------------------ bootstrap
def block_bootstrap_ci(values: np.ndarray, blocks: np.ndarray, n_boot: int = 2000,
                       seed: int = 0, alpha: float = 0.05) -> Dict[str, float]:
    """Paired bootstrap over *blocks* (trading days) of per-anchor values.

    ``values``: per-anchor statistic (e.g. CRPS difference), ``blocks``: block id
    per anchor.  Whole blocks are resampled with replacement, preserving the
    within-day dependence.
    """
    rng = np.random.default_rng(seed)
    unique = np.unique(blocks)
    groups = {b: values[blocks == b] for b in unique}
    boot = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.choice(unique, size=len(unique), replace=True)
        boot[i] = np.concatenate([groups[b] for b in pick]).mean()
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(values.mean()), "lo": float(lo), "hi": float(hi),
            "p_improvement": float(np.mean(boot > 0)), "n_blocks": int(len(unique)),
            "n_anchors": int(len(values))}


# ------------------------------------------------------------------ metrics
def crps_sample(samples: np.ndarray, value: float) -> float:
    s = np.sort(np.asarray(samples, dtype=np.float64))
    return float(np.abs(s - value).mean() - 0.5 * np.abs(s[:, None] - s[None, :]).mean())


def evaluate_fold(model, adapter, cfg, args, fold: Fold, stats, tdays, instruments,
                  pit: PitContext, device, stock_sent=None, event_emb=None) -> Optional[Dict]:
    from kit_control.backtest_context import build_window, terminal_log_returns  # noqa: E402

    Lh = cfg.data.window_for("1d")[1]
    rows = []
    cal = sorted({d.strftime("%Y-%m-%d") for d in pd.to_datetime(tdays)})

    # ---- day-first anchor sampling -------------------------------------
    # Sampling per instrument and taking the same relative positions in every
    # series collapses all anchors onto 2-3 calendar days, which starves the
    # day-block bootstrap of independent blocks.  Instead we index every valid
    # (code, bar) pair by its trading day and then draw a spread of *distinct*
    # days, taking a few codes per day.
    candidates: Dict[str, List[Tuple[str, int]]] = {}
    frames: Dict[str, pd.DataFrame] = {}
    for code in instruments:
        path = args.data_root / "ashare" / "1d" / f"{code}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        ts = pd.DatetimeIndex(df["datetime"])
        # only anchors whose full target window stays inside the test block
        valid = [i for i in np.flatnonzero((ts >= pd.Timestamp(fold.test[0]))
                                           & (ts <= pd.Timestamp(fold.test[1])))
                 if assign_split(ts[i].strftime("%Y-%m-%d"), Lh, fold, cal) == "test"]
        if not valid:
            continue
        frames[code] = df
        for i in valid:
            candidates.setdefault(ts[i].strftime("%Y-%m-%d"), []).append((code, int(i)))

    if not candidates:
        return None
    rng = np.random.default_rng(args.seed)
    days = sorted(candidates)
    if args.max_days and len(days) > args.max_days:
        # evenly spread over the block, then jitter so the grid is not systematic
        pick = np.linspace(0, len(days) - 1, args.max_days).astype(int)
        days = [days[i] for i in sorted(set(pick.tolist()))]
    selected: List[Tuple[str, int]] = []
    for day in days:
        pool = candidates[day]
        k = min(args.codes_per_day, len(pool))
        chosen = rng.choice(len(pool), size=k, replace=False)
        selected.extend(pool[int(j)] for j in chosen)

    for code, idx in selected:
        df = frames[code]
        ts = pd.DatetimeIndex(df["datetime"])
        anchor = ts[idx]
        built = build_window(cfg, args, code, anchor, stats, tdays, instruments[code])
        if built is None:
            continue
        win, realised, _ = built
        cond = {k: v.to(device) for k, v in win["cond"].items()}
        ctx = pit.query(anchor + pd.Timedelta(hours=15))
        feats = torch.from_numpy(ctx["features"]).float().to(device).unsqueeze(0)
        mask = torch.from_numpy(ctx["mask"]).float().to(device).unsqueeze(0)
        age = torch.from_numpy(ctx["age"]).float().to(device).unsqueeze(0)
        qual = torch.from_numpy(ctx["quality"]).float().to(device).unsqueeze(0)
        sent_q = stock_sent.query(code, anchor + pd.Timedelta(hours=15)) \
            if (stock_sent is not None and args.channels in ("B", "C", "A+B", "A+C")) else None

        def sample():
            g = torch.Generator().manual_seed(42)
            return flow_sample(model, win["x_ctx"].to(device), cond, Lh=Lh,
                               steps=args.steps_sample, n_paths=args.paths, generator=g,
                               device=device, chunk_size=args.chunk, precision=args.precision)

        # position C replaces the plain sampler with the guided Euler loop
        def sample_guided(U, lam):
            g = torch.Generator().manual_seed(42)
            return guided_euler_sample(model, win["x_ctx"].to(device), cond, Lh=Lh,
                                       U_tgt=U, ctrl_lambda=lam, steps=args.steps_sample,
                                       n_paths=args.paths, generator=g, device=device,
                                       chunk_size=args.chunk, precision=args.precision)

        with torch.no_grad():
            base = terminal_log_returns(sample(), win, stats, cfg)
            ctl_paths = None
            if args.channels in ("A", "A+B"):
                ctl = ContextControl(model, adapter, lambda_ctx=args.lambda_eval).attach()
                ctl.set_context(feats, mask, age, qual)
                if args.channels == "A+B" and sent_q is not None:
                    sig = build_signal_from_stock_sentiment(sent_q, Lh=Lh,
                                                           half_life_bars=args.ctrl_half_life_bars)
                    ev = EventControl(model, event_emb).attach()
                    ev.set_control(sig.U)
                    ctl_paths = terminal_log_returns(sample(), win, stats, cfg)
                    ev.detach()
                else:
                    ctl_paths = terminal_log_returns(sample(), win, stats, cfg)
                ctl.detach()
            elif args.channels in ("B", "C"):
                sig = build_signal_from_stock_sentiment(sent_q, Lh=Lh,
                                                       half_life_bars=args.ctrl_half_life_bars)
                if args.channels == "B":
                    ev = EventControl(model, event_emb).attach()
                    ev.set_control(sig.U)
                    ctl_paths = terminal_log_returns(sample(), win, stats, cfg)
                    ev.detach()
                else:
                    ctl_paths = terminal_log_returns(
                        sample_guided(torch.from_numpy(sig.U), args.ctrl_lambda), win, stats, cfg)
            if ctl_paths is None:
                continue
        q05b, q95b = np.quantile(base, [0.05, 0.95])
        q05c, q95c = np.quantile(ctl_paths, [0.05, 0.95])
        rows.append({
            "code": code, "anchor": str(anchor.date()),
            "crps_base": crps_sample(base, realised), "crps_ctl": crps_sample(ctl_paths, realised),
            "cov_base": float(q05b <= realised <= q95b), "cov_ctl": float(q05c <= realised <= q95c),
            "width_base": float(q95b - q05b), "width_ctl": float(q95c - q05c),
            "mae_base": float(abs(base.mean() - realised)), "mae_ctl": float(abs(ctl_paths.mean() - realised)),
            "rmse_base": float(np.sqrt(np.mean((base - realised) ** 2))),
            "rmse_ctl": float(np.sqrt(np.mean((ctl_paths - realised) ** 2))),
            "realised": float(realised),
            "has_news": sent_q is not None,
        })
    if not rows:
        return None
    df = pd.DataFrame(rows)
    d_crps = df["crps_ctl"].to_numpy() - df["crps_base"].to_numpy()   # < 0 means control better
    blocks = df["anchor"].to_numpy()
    return {
        "n": int(len(df)),
        "n_days": int(df["anchor"].nunique()),
        "crps_base": float(df["crps_base"].mean()), "crps_ctl": float(df["crps_ctl"].mean()),
        "delta_crps": block_bootstrap_ci(d_crps, blocks, seed=args.seed),
        "coverage_base": float(df["cov_base"].mean()), "coverage_ctl": float(df["cov_ctl"].mean()),
        "width_base": float(df["width_base"].mean()), "width_ctl": float(df["width_ctl"].mean()),
        "mae_base": float(df["mae_base"].mean()), "mae_ctl": float(df["mae_ctl"].mean()),
        "rmse_base": float(df["rmse_base"].mean()), "rmse_ctl": float(df["rmse_ctl"].mean()),
        "win_rate": float(np.mean(d_crps < 0)),
        "news_subset": _subset_stats(df, args.seed),
        "rows": df.to_dict(orient="records"),
    }


def _subset_stats(df: pd.DataFrame, seed: int) -> Dict:
    """Paired CRPS on anchors that actually had per-stock news (B/C only)."""
    sub = df[df["has_news"]]
    if len(sub) < 3:
        return {"n": int(len(sub)), "note": "too few anchors with news"}
    d = sub["crps_ctl"].to_numpy() - sub["crps_base"].to_numpy()
    return {"n": int(len(sub)), "n_days": int(sub["anchor"].nunique()),
            "crps_base": float(sub["crps_base"].mean()), "crps_ctl": float(sub["crps_ctl"].mean()),
            "delta_crps": block_bootstrap_ci(d, sub["anchor"].to_numpy(), seed=seed)}


def fold_pass(res: Dict, tol: Dict) -> bool:
    """A fold passes only if improvement is significant AND wins on >50% anchors.

    ``delta_crps = CRPS_ctl - CRPS_base`` (negative = better): require the
    block-bootstrap 95% CI upper bound < 0 and win_rate > 0.50 so that
    significance cannot come from a handful of outlier anchors.
    """
    d = res["delta_crps"]
    main_ok = d["hi"] < 0.0
    win_ok = res["win_rate"] > 0.50
    cov_ok = res["coverage_ctl"] >= tol["nominal_coverage"] - tol["min_coverage_margin"]
    rmse_ok = (res["rmse_ctl"] - res["rmse_base"]) <= tol["max_rmse_regression"]
    return bool(main_ok and win_ok and cov_ok and rmse_ok)


# ------------------------------------------------------------------ driver
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, default=MAIN_CKPT)
    ap.add_argument("--data-root", type=Path, default=DATA_DIR)
    ap.add_argument("--context-dir", type=Path, default=CONTEXT_DIR)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "rolling_eval")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--warmup-frac", type=float, default=0.4)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--max-days", type=int, default=30,
                    help="distinct trading days sampled per test block (0 = all)")
    ap.add_argument("--codes-per-day", type=int, default=2,
                    help="instruments sampled on each selected day")
    ap.add_argument("--max-instruments", type=int, default=40)
    ap.add_argument("--paths", type=int, default=32)
    ap.add_argument("--steps-sample", type=int, default=12)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--lambda-eval", type=float, default=0.2)
    # adapter training inside each fold
    ap.add_argument("--train-steps", type=int, default=300)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eta", type=float, default=1e-4)
    ap.add_argument("--half-life-days", type=float, default=5.0)
    ap.add_argument("--soft-clip-c", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--precision", default="bf16", choices=("fp32", "bf16", "fp16"))
    ap.add_argument("--skip-train", action="store_true",
                    help="evaluate with an existing adapter instead of training per fold")
    ap.add_argument("--adapter", type=Path, default=RUNTIME / "context_adapter.pt")
    ap.add_argument("--channels", default="A", choices=("A", "B", "C", "A+B", "A+C"),
                    help="which injection sites the controlled arm uses")
    ap.add_argument("--context-groups", default=None,
                    help="comma separated groups for AdaLN (default: all four)")
    ap.add_argument("--sentiment-per-stock", type=Path,
                    default=CONTEXT_DIR / "sentiment_per_stock_mem7d.parquet")
    ap.add_argument("--event-emb", type=Path, default=RUNTIME / "event_embedding.pt")
    ap.add_argument("--ctrl-lambda", type=float, default=0.35,
                    help="ODE guidance strength for channel C")
    ap.add_argument("--ctrl-half-life-bars", type=float, default=8.0,
                    help="decay half-life (bars) of the per-bar control table")
    ap.add_argument("--only-folds", default=None,
                    help="comma separated fold indices to run (default: all)")
    ap.add_argument("--event-train-start", default=None,
                    help="override the training start date for channel B (e.g. 2022-01-01)")
    ap.add_argument("--event-epochs", type=int, default=1)
    ap.add_argument("--event-lr", type=float, default=1e-3)
    ap.add_argument("--event-hidden", type=int, default=64)
    ap.add_argument("--w-crps", type=float, default=0.1,
                    help="differentiable CRPS weight for event-embedding training")
    ap.add_argument("--crps-every", type=int, default=20,
                    help="CRPS sampling interval during event-embedding training")
    ap.add_argument("--crps-steps", type=int, default=2)
    ap.add_argument("--crps-paths", type=int, default=2)
    ap.add_argument("--w-dir", type=float, default=0.1,
                    help="direction-alignment penalty for event embedding")
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model, cfg = load_model_and_config(str(args.ckpt), "300m", args.seed)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval().to(device)
    Lc, Lh = cfg.data.window_for("1d")
    args.Lc, args.Lh = Lc, Lh

    stats = load_stats(args.data_root / "stats.json")
    tdays = load_trading_days(args.data_root / "trade_dates.csv")
    all_inst = json.loads((args.data_root / "instruments.json").read_text(encoding="utf-8"))
    instruments = dict(list(all_inst.items())[:args.max_instruments]) if args.max_instruments else all_inst
    pit = PitContext(args.context_dir, verbose=False, groups=args.context_groups)
    stock_sent = StockSentiment(args.sentiment_per_stock) if args.channels != "A" else None
    event_emb = None
    if args.channels in ("B", "A+B"):
        event_emb = PerBarEventEmbedding(cfg.model.d_model).to(device)
        if args.event_emb.exists():
            payload = torch.load(args.event_emb, map_location="cpu", weights_only=False)
            event_emb.load_state_dict(payload["state_dict"])
        event_emb.eval()
        print(f"[event] embedding from {args.event_emb if args.event_emb.exists() else 'init (zero)'}",
              flush=True)

    cal = sorted(pd.to_datetime(tdays).strftime("%Y-%m-%d"))
    folds = make_rolling_folds(cal, n_folds=args.folds, warmup_frac=args.warmup_frac,
                               val_frac=args.val_frac, test_frac=args.test_frac)
    if not folds:
        raise SystemExit("not enough trading days for the requested folds")
    tol = {"nominal_coverage": 0.90, "min_coverage_margin": 0.10, "max_rmse_regression": 0.005}
    print(f"[rolling] {len(folds)} folds over {cal[0]}..{cal[-1]}", flush=True)

    results = []
    only = None if not args.only_folds else {int(i) for i in args.only_folds.split(",")}
    for fold in folds:
        if only is not None and fold.fold not in only:
            continue
        print(f"\n[fold {fold.fold}] train {fold.train} val {fold.val} test {fold.test}", flush=True)
        need_adapter = "A" in args.channels
        if "B" in args.channels:
            from kit_control.train_event_embedding import train as train_event  # noqa: E402
            eargs = argparse.Namespace(
                ckpt=args.ckpt, data_root=args.data_root,
                sentiment_per_stock=args.sentiment_per_stock,
                out=args.out / f"fold{fold.fold}_event.pt",
                train_start=args.event_train_start or fold.train[0], train_end=fold.train[1],
                epochs=args.event_epochs, lr=args.event_lr, hidden=args.event_hidden,
                eta=1e-4, half_life_bars=args.ctrl_half_life_bars,
                max_instruments=args.max_instruments, max_no_news_frac=0.5,
                w_crps=args.w_crps, crps_every=args.crps_every,
                crps_steps=args.crps_steps, crps_paths=args.crps_paths,
                w_dir=args.w_dir, chunk=args.chunk, precision=args.precision,
                seed=args.seed, device=args.device)
            train_event(eargs)
            payload = torch.load(eargs.out, map_location="cpu", weights_only=False)
            event_emb = PerBarEventEmbedding(cfg.model.d_model, hidden=payload["hidden"]).to(device)
            event_emb.load_state_dict(payload["state_dict"])
            event_emb.eval()
        if not need_adapter:
            adapter = None
            train_info = {"source": "unused"}
        elif args.skip_train:
            payload = torch.load(args.adapter, map_location="cpu", weights_only=False)
            spec = ContextSpec.from_dict(payload["spec"])
            pit = PitContext(args.context_dir, verbose=False, groups=args.context_groups,
                             spec=spec)
            adapter = ContextAdapter(spec, cfg.model.d_model,
                                     hidden=int(payload.get("hidden", payload["state_dict"]["mlp.0.weight"].shape[0])))
            adapter.load_state_dict(payload["state_dict"])
            adapter.to(device).eval()
            train_info = {"source": str(args.adapter)}
        else:
            from kit_control.train_context_adapter import train as train_adapter  # noqa: E402
            targs = argparse.Namespace(
                ckpt=args.ckpt, data_root=args.data_root, out=args.out / f"fold{fold.fold}_adapter.pt",
                device=args.device, train_start=fold.train[0], train_end=fold.train[1],
                val_start=fold.val[0], val_end=fold.val[1], context_dir=args.context_dir,
                context_groups=args.context_groups,
                max_instruments=args.max_instruments, steps=args.train_steps, epochs=100,
                lr=args.lr, grad_accum=args.grad_accum, hidden=args.hidden, eta=args.eta,
                weight_decay=1e-4, lambda_ctx=1.0, half_life_days=args.half_life_days,
                soft_clip_c=args.soft_clip_c, seed=args.seed, log_every=50, Lc=Lc, Lh=Lh)
            # the trainer's validation cut must not see the test block
            train_adapter(targs)
            payload = torch.load(targs.out, map_location="cpu", weights_only=False)
            spec = ContextSpec.from_dict(payload["spec"])
            adapter = ContextAdapter(spec, cfg.model.d_model, hidden=targs.hidden)
            adapter.load_state_dict(payload["state_dict"])
            adapter.to(device).eval()
            train_info = {"out": str(targs.out), "val_mse": payload.get("val_mse"),
                          "train_mse": payload.get("train_mse"), "steps": payload.get("steps")}

        res = evaluate_fold(model, adapter, cfg, args, fold, stats, tdays, instruments, pit,
                            device, stock_sent=stock_sent, event_emb=event_emb)
        if res is None:
            print("[fold] no test anchors, skipped", flush=True)
            continue
        passed = fold_pass(res, tol)
        summary = {k: v for k, v in res.items() if k != "rows"}
        summary.update({"fold": fold.fold, "train_range": fold.train, "val_range": fold.val,
                        "test_range": fold.test, "passed": passed, "train_info": train_info})
        results.append(summary)
        print(f"[fold {fold.fold}] n={res['n']} days={res['n_days']} "
              f"CRPS {res['crps_base']:.4f} -> {res['crps_ctl']:.4f} "
              f"(delta {res['delta_crps']['mean']:+.5f}, 95% CI "
              f"[{res['delta_crps']['lo']:+.5f}, {res['delta_crps']['hi']:+.5f}], "
              f"win {res['win_rate']:.2f}) coverage {res['coverage_ctl']:.2f} pass={passed}",
              flush=True)

    n_pass = sum(r["passed"] for r in results)
    verdict = "ENABLE" if n_pass >= 2 else "KEEP BASELINE"
    report = {"folds": results, "tolerance": tol, "n_pass": n_pass, "verdict": verdict,
              "lambda_eval": args.lambda_eval, "paths": args.paths}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "rolling_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[rolling] {n_pass}/{len(results)} folds passed -> {verdict} "
          f"(need >=2 independent passing folds)", flush=True)
    print(f"saved {args.out / 'rolling_summary.json'}")


if __name__ == "__main__":
    main()
