#!/usr/bin/env python
"""Single-fold, multi-arm ablation for Step-4 思路二.

Runs **one** expensive forward pass at each (code, anchor) and derives all
arms from the same noise / same frozen KiT trunk:

    baseline   no control
    B          per-bar event embedding (PPT position B)
    CFG        history/identity classifier-free guidance weights (p.17)
    ODE        velocity guidance with the 20x5 event table (p.18)
    B+CFG+ODE  full generative-level fusion

The arm choice is made *before* sampling (control state and CFG weights are
set once per arm), so the baseline path is regenerated per arm with the same
generator seed; this is the standard paired protocol from the PPT p.21.

Run::

  python -m kit_control.ablation_single_fold --fold 3 --max-days 25 \
      --codes-per-day 1 --paths 12 --steps-sample 12
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kit_control.paths import (CONTEXT_DIR, DATA_DIR, MAIN_CKPT, RESULTS_DIR,  # noqa: E402
                               RUNTIME, ensure_kit_importable)
ensure_kit_importable()

from kit_v1.data.calendar import load_trading_days  # noqa: E402
from kit_v1.data.normalize import load_stats  # noqa: E402
from kit_v1.infer import flow_sample, load_model_and_config  # noqa: E402
from kit_control.backtest_context import build_window, terminal_log_returns  # noqa: E402
from kit_control.context_sources.pit_context import PitContext  # noqa: E402
from kit_control.model.context_adapter import ContextAdapter, ContextSpec  # noqa: E402
from kit_control.model.context_control import ContextControl  # noqa: E402
from kit_control.context_sampler import guided_euler_sample  # noqa: E402
from kit_control.model.control_signal import (StockSentiment,  # noqa: E402
                                             build_factorized_control_signal,
                                             build_risk_control_signal,
                                             cf_weights)
from kit_control.model.event_control import EventControl, PerBarEventEmbedding  # noqa: E402
from kit_control.rolling_eval import (assign_split, block_bootstrap_ci,  # noqa: E402
                                      crps_sample, make_rolling_folds)

ARMS = ("baseline", "A", "B", "CFG", "ODE", "B+CFG+ODE", "A+B+CFG+ODE")
QL = np.array([0.05, 0.25, 0.50, 0.75, 0.95], dtype=np.float64)


def _metrics(paths: np.ndarray, realised: float) -> Dict[str, float]:
    """Terminal distribution metrics from the sampled path ensemble."""
    s = np.sort(np.asarray(paths, dtype=np.float64))
    qs = np.quantile(s, [0.05, 0.25, 0.5, 0.75, 0.95])
    q05, q25, q50, q75, q95 = qs
    alpha = 0.10
    interval = (q95 - q05) + 2.0 / alpha * (q05 - realised) * (realised < q05) \
        + 2.0 / alpha * (realised - q95) * (realised > q95)
    tail = 0.5 * ((s <= realised).mean() + (s < realised).mean())
    return {
        "crps": crps_sample(s, realised),
        "coverage": float(q05 <= realised <= q95),
        "width": float(q95 - q05),
        "i80_width": float(q75 - q25),
        "interval_score": float(interval),
        "tail_prob": tail,
        "q05": float(q05),
        "q50": float(q50),
        "q95": float(q95),
        "mae": float(abs(s.mean() - realised)),
        "rmse": float(np.sqrt(np.mean((s - realised) ** 2))),
        "p_up": float(np.mean(s > 0)),
    }


def _cfg_from_signal(sig, hist_ret: float) -> Tuple[float, float]:
    return cf_weights(sig.S_ext, sig.I_ext, sig.D_ext, hist_ret)


def run(args) -> Dict:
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
    tdays = load_trading_days(args.data_root / "trade_dates.csv")
    all_inst = json.loads((args.data_root / "instruments.json").read_text(encoding="utf-8"))
    instruments = dict(list(all_inst.items())[:args.max_instruments]) if args.max_instruments else all_inst
    cal = sorted(pd.to_datetime(tdays).strftime("%Y-%m-%d"))
    folds = make_rolling_folds(cal, n_folds=args.folds, warmup_frac=args.warmup_frac,
                               val_frac=args.val_frac, test_frac=args.test_frac)
    fold = next((f for f in folds if f.fold == args.fold), None)
    if fold is None:
        raise SystemExit(f"fold {args.fold} does not exist (n_folds={args.folds})")
    print(f"[fold {fold.fold}] train {fold.train} val {fold.val} test {fold.test}", flush=True)

    sent = StockSentiment(args.sentiment_per_stock)
    pit = PitContext(args.context_dir, verbose=False,
                     groups=args.context_groups.split(",") if args.context_groups else None)
    adapter = None
    if args.adapter and args.adapter.exists():
        payload = torch.load(args.adapter, map_location="cpu", weights_only=False)
        spec = ContextSpec.from_dict(payload["spec"])
        hidden = int(payload.get("hidden", payload["state_dict"]["mlp.0.weight"].shape[0]))
        adapter = ContextAdapter(spec, cfg.model.d_model, hidden=hidden)
        adapter.load_state_dict(payload["state_dict"])
        adapter.to(device).eval()
        print(f"[adapter] loaded {args.adapter}", flush=True)

    emb = PerBarEventEmbedding(cfg.model.d_model, hidden=args.event_hidden)
    if args.event_emb.exists():
        payload = torch.load(args.event_emb, map_location="cpu", weights_only=False)
        # v2 embedding has no final bias; older checkpoints contain one.
        missing, unexpected = emb.load_state_dict(payload["state_dict"], strict=False)
        if missing:
            print(f"[event] missing keys ignored: {missing}", flush=True)
        print(f"[event] loaded {args.event_emb}", flush=True)
    else:
        print("[event] zero-initialised embedding", flush=True)
    emb.to(device).eval()

    # day-first anchor sampling: index every valid (code, bar) pair by its
    # trading day, so the day-block bootstrap has independent day blocks.
    candidates: Dict[str, List[Tuple[str, int]]] = {}
    frames: Dict[str, pd.DataFrame] = {}
    for code in instruments:
        path = args.data_root / "ashare" / "1d" / f"{code}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        ts = pd.DatetimeIndex(df["datetime"])
        valid = [i for i in np.flatnonzero((ts >= pd.Timestamp(fold.test[0]))
                                           & (ts <= pd.Timestamp(fold.test[1])))
                 if assign_split(ts[i].strftime("%Y-%m-%d"), Lh, fold, cal) == "test"]
        if not valid:
            continue
        frames[code] = df
        for i in valid:
            candidates.setdefault(ts[i].strftime("%Y-%m-%d"), []).append((code, int(i)))
    if not candidates:
        raise SystemExit("no valid test anchors in this fold")
    rng = np.random.default_rng(args.seed)
    days = sorted(candidates)

    if args.max_days and len(days) > args.max_days:
        days = [days[i] for i in sorted(set(np.linspace(0, len(days) - 1, args.max_days).astype(int).tolist()))]
    if args.day_offset or args.day_limit:
        days = days[args.day_offset:]
        if args.day_limit:
            days = days[:args.day_limit]
        print(f"[shard] days {args.day_offset}:{args.day_offset + len(days)}/{len(candidates)}", flush=True)
    selected: List[Tuple[str, int]] = []
    for day in days:
        pool = candidates[day]
        k = min(args.codes_per_day, len(pool))
        selected.extend(pool[int(j)] for j in rng.choice(len(pool), size=k, replace=False))

    rows: List[Dict] = []
    for n, (code, idx) in enumerate(selected, 1):
        df = frames[code]
        anchor = pd.DatetimeIndex(df["datetime"])[idx]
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
        q = sent.query(code, anchor + pd.Timedelta(hours=15))
        # CFG 用历史 5 日真实收益作为趋势对齐项（与 PPT trend_align 定义一致）
        h = pd.DatetimeIndex(df["datetime"])
        pos = int(np.searchsorted(h, anchor))
        hist_ret = float(np.log(df["close"].iloc[pos] / df["close"].iloc[pos - 5])) if pos >= 5 else 0.0
        q_dir = dict(q) if q else {}
        q_dir["trend_5d"] = float(np.clip(hist_ret / 0.10, -1.0, 1.0))
        if args.signal_version == "factorized_v1":
            sig = build_factorized_control_signal(q_dir, Lh=Lh,
                                                  half_life_bars=args.ctrl_half_life_bars)
        elif args.signal_version == "v2+scale":
            # v2 direction/shadow U plus a conditional dispersion multiplier
            sig = build_risk_control_signal(q, Lh=Lh,
                                            half_life_bars=args.ctrl_half_life_bars)
        else:
            sig = build_risk_control_signal(q, Lh=Lh,
                                            half_life_bars=args.ctrl_half_life_bars)
        if args.signal_version == "factorized_v1":
            scale_gate = float(sig.groups.get("g_scale", 0.0))
        elif args.signal_version == "v2+scale":
            # Conditional scale tied to the same attention surprise / disagreement
            # features; calibrated floor addresses KiT's 0.75 90%-coverage.
            n_n = max(float(q.get("n_news", 1.0)), 0.0) if q else 1.0
            h_n = max(float(q.get("hist_n", 1.0)), 0.0) if q else 1.0
            surprise = max(math.log1p(n_n) - math.log1p(h_n), 0.0)
            dis = float(np.clip(q.get("disagreement", 0.0), 0.0, 1.0)) if q else 0.0
            scale_gate = 0.20 + 0.80 * sig.I_ext if q else 0.0
        else:
            scale_gate = 0.0
        ws = (1.0, 1.0) if args.no_cfg else _cfg_from_signal(sig, hist_ret)
        w_id, w_hist = ws
        U = torch.from_numpy(sig.U).float().to(device)
        # Per-bar control gate: suppress noise on anchors without credible text.
        event_scale = torch.tensor(1.0 if U.abs().max() > 0 else 0.0, device=device)
        def event_gate(_U, s=event_scale):
            return s

        # 同一噪声种子：baseline / B / CFG / ODE / full 严格配对
        seed = args.seed + 1000 * n
        arm_paths: Dict[str, np.ndarray] = {}
        need_A = (not args.only_arms or "A" in args.only_arms or "A+B+CFG+ODE" in args.only_arms)
        ctl = EventControl(model, emb).attach()
        actl = ContextControl(model, adapter, lambda_ctx=args.lambda_ctx).attach() if (adapter and need_A) else None
        def sample(cfg_w: float = 1.0, hist_cfg_w: float = 1.0, use_scale: bool = True):
            g = torch.Generator().manual_seed(seed)
            return guided_euler_sample(model, win["x_ctx"].to(device), cond, Lh=Lh,
                                       ctrl_lambda=0.0,
                                       cfg_w=cfg_w, hist_cfg_w=hist_cfg_w,
                                       steps=args.steps_sample, n_paths=args.paths,
                                       generator=g, device=device,
                                       chunk_size=args.chunk, precision=args.precision,
                                       scale_gate=scale_gate if use_scale else 0.0)[0]

        def sample_ode(cfg_w: float = 1.0, hist_cfg_w: float = 1.0, use_scale: bool = True):
            g = torch.Generator().manual_seed(seed)
            return guided_euler_sample(model, win["x_ctx"].to(device), cond, Lh=Lh,
                                       U_tgt=U,
                                       ctrl_lambda=args.ctrl_lambda,
                                       cfg_w=cfg_w, hist_cfg_w=hist_cfg_w,
                                       steps=args.steps_sample, n_paths=args.paths,
                                       generator=g, device=device,
                                       chunk_size=args.chunk, precision=args.precision,
                                       scale_gate=scale_gate if use_scale else 0.0)[0]

        with torch.no_grad():
            # baseline: no control at all
            arm_paths["baseline"] = terminal_log_returns(sample(), win, stats, cfg)
            # A only: window-level AdaLN delta on target tokens (macro/industry/policy)
            if actl is not None and (not args.only_arms or "A" in args.only_arms):
                actl.set_context(feats, mask, age, qual)
                arm_paths["A"] = terminal_log_returns(sample(use_scale=False), win, stats, cfg)
                actl.clear_context()
            # CFG only
            if not args.only_arms or "CFG" in args.only_arms:
                arm_paths["CFG"] = terminal_log_returns(sample(1.0, w_hist, False), win, stats, cfg)
            # B only, plus diagnostic gate / sign / uncertainty-only variants.
            # 所有变体使用同一 U、同一噪声种子，只有注入方式不同。
            if not args.only_arms or "B" in args.only_arms:
                ctl.set_gate(event_gate)
                ctl.set_control(U)
                arm_paths["B"] = terminal_log_returns(sample(), win, stats, cfg)
                ctl.clear()
            # ODE only
            if not args.only_arms or "ODE" in args.only_arms:
                arm_paths["ODE"] = terminal_log_returns(sample_ode(), win, stats, cfg)
            # full without A: B + CFG + ODE
            if not args.only_arms or "B+CFG+ODE" in args.only_arms:
                ctl.set_gate(event_gate)
                ctl.set_control(U)
                arm_paths["B+CFG+ODE"] = terminal_log_returns(sample_ode(1.0, w_hist, False), win, stats, cfg)
                ctl.clear()
            # full: A + B + CFG + ODE
            if actl is not None and (not args.only_arms or "A+B+CFG+ODE" in args.only_arms):
                actl.set_context(feats, mask, age, qual)
                ctl.set_gate(event_gate)
                ctl.set_control(U)
                arm_paths["A+B+CFG+ODE"] = terminal_log_returns(sample_ode(1.0, w_hist, False), win, stats, cfg)
                ctl.clear()
                actl.clear_context()
        ctl.detach()
        if actl is not None:
            actl.detach()

        base = arm_paths["baseline"]
        rec = {"code": code, "anchor": str(anchor.date()), "has_text": q is not None,
               "event": sig.groups.get("event", "none"),
               "S": sig.S_ext, "I": sig.I_ext, "D": sig.D_ext,
               "n_news": float(q["n_news"]) if q else 0.0,
               "age_days": float(q["age_days"]) if q else np.nan,
               "w_hist": w_hist, "realised": float(realised)}

        for arm, p in arm_paths.items():
            m = _metrics(p, realised)
            rec[f"crps_{arm}"] = m["crps"]
            rec[f"pup_{arm}"] = m["p_up"]
            rec[f"width_{arm}"] = m["width"]
            rec[f"i80_width_{arm}"] = m["i80_width"]
            rec[f"interval_{arm}"] = m["interval_score"]
            rec[f"tail_{arm}"] = m["tail_prob"]
            rec[f"q05_{arm}"] = m["q05"]
            rec[f"q50_{arm}"] = m["q50"]
            rec[f"q95_{arm}"] = m["q95"]
            rec[f"cover_{arm}"] = m["coverage"]
        rows.append(rec)
        if n % 10 == 0:
            print(f"[anchor {n}/{len(selected)}] {code} {anchor.date()}", flush=True)

    df = pd.DataFrame(rows)
    summary = {}
    for arm in ARMS:
        if f"crps_{arm}" not in df.columns:
            continue
        # ΔCRPS = CRPS_arm - CRPS_base：负值表示受控臂更优（与 rolling_eval 的
        # d_crps = base - ctl 符号相反，rolling_eval 中正=更优）。
        d = (df[f"crps_{arm}"] - df["crps_baseline"]).to_numpy()
        summary[arm] = {
            "n": int(len(df)), "n_days": int(df["anchor"].nunique()),
            "delta_crps": block_bootstrap_ci(d, df["anchor"].to_numpy(), seed=args.seed),
            "win_rate": float((d < 0).mean()),
            "pup_base": float(df["pup_baseline"].mean()),
            "pup_arm": float(df[f"pup_{arm}"].mean()),
            "width_base": float(df["width_baseline"].mean()),
            "width_arm": float(df[f"width_{arm}"].mean()),
            "delta_width": block_bootstrap_ci(
                (df[f"width_{arm}"] - df["width_baseline"]).to_numpy(),
                df["anchor"].to_numpy(), seed=args.seed + 11),
            "interval_base": float(df["interval_baseline"].mean()),
            "interval_arm": float(df[f"interval_{arm}"].mean()),
            "delta_interval": block_bootstrap_ci(
                (df[f"interval_{arm}"] - df["interval_baseline"]).to_numpy(),
                df["anchor"].to_numpy(), seed=args.seed + 12),
            "cover_base": float(df["cover_baseline"].mean()),
            "cover_arm": float(df[f"cover_{arm}"].mean()),
        }
    out = args.out / f"fold{fold.fold}"
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "anchors.parquet", index=False)
    (out / "summary.json").write_text(
        json.dumps({"fold": fold.fold, "test": fold.test, "summary": summary,
                    "args": {k: str(v) for k, v in vars(args).items()}},
                   indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: {"mean": round(v["delta_crps"]["mean"], 5),
                          "lo": round(v["delta_crps"]["lo"], 5),
                          "hi": round(v["delta_crps"]["hi"], 5)} for k, v in summary.items()},
                     indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, default=MAIN_CKPT)
    ap.add_argument("--data-root", type=Path, default=DATA_DIR)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "ablation_single")
    ap.add_argument("--context-dir", type=Path, default=CONTEXT_DIR)
    ap.add_argument("--adapter", type=Path, default=None,
                    help="AdaLN adapter checkpoint; omit to skip A arms")
    ap.add_argument("--context-groups", default="macro,industry,policy")
    ap.add_argument("--lambda-ctx", type=float, default=1.0)
    ap.add_argument("--event-emb", type=Path, default=RUNTIME / "event_embedding.pt")
    ap.add_argument("--sentiment-per-stock", type=Path,
                    default=CONTEXT_DIR / "sentiment_per_stock_before_announcements.parquet",
                    help="default to news/research-only sentiment; the all-source table "
                         "is announcement-dominated and has no return IC")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--fold", type=int, default=3)
    ap.add_argument("--warmup-frac", type=float, default=0.4)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--max-instruments", type=int, default=40)
    ap.add_argument("--max-days", type=int, default=25)
    ap.add_argument("--day-offset", type=int, default=0,
                    help="skip this many selected trading days (shard resume)")
    ap.add_argument("--day-limit", type=int, default=0,
                    help="only run this many selected trading days (0 means all)")
    ap.add_argument("--codes-per-day", type=int, default=1)
    ap.add_argument("--paths", type=int, default=32)
    ap.add_argument("--steps-sample", type=int, default=12)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--precision", default="bf16", choices=("fp32", "bf16", "fp16"))
    ap.add_argument("--ctrl-lambda", default="0.15", help="scalar or comma-separated 5 values")
    ap.add_argument("--ctrl-half-life-bars", type=float, default=8.0)
    ap.add_argument("--event-hidden", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--only-arms", default=None,
                    help="comma separated subset of A,B,CFG,ODE,B+CFG+ODE,A+B+CFG+ODE")
    ap.add_argument("--factorized", action="store_true",
                    help="alias for --signal-version factorized_v1")
    ap.add_argument("--signal-version", default="v2",
                    choices=("v2", "v2+scale", "factorized_v1"),
                    help="v2 = handcrafted U[20,5]; factorized_v1 = small direction U + conditional scale gate")
    ap.add_argument("--no-cfg", action="store_true", help="force w_id=w_hist=1 (debug)")
    args = ap.parse_args()
    if args.factorized:
        args.signal_version = "factorized_v1"
    if args.only_arms:
        args.only_arms = {a.strip() for a in args.only_arms.split(",") if a.strip()}
    vals = [float(x) for x in str(args.ctrl_lambda).split(",") if x.strip()]
    args.ctrl_lambda = vals[0] if len(vals) == 1 else vals
    run(args)


if __name__ == "__main__":
    main()
