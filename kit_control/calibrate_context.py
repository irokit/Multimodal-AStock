#!/usr/bin/env python
"""Calibration diagnostics for the terminal-return distribution.

Separates the two reasons a 90% interval can under-cover:

1. **under-dispersion** -- the predictive spread really is too narrow
   (``spread_skill < 1``: mean predictive std vs std of realised errors);
2. **path-count noise** -- with K paths the empirical 5/95% quantiles are
   unstable.  We re-score the *same* saved samples with K = 4..K_max
   subsamples, so coverage as a function of K shows how much is pure sampling.

Also reports a reliability table (nominal vs empirical coverage per quantile)
and the per-anchor rank of the realised value inside the sampled distribution
(should be ~uniform when calibrated).

Run::

  python -m kit_control.calibrate_context --anchors 24 --paths 32 --steps 12
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kit_control.paths import (ADAPTER_CKPT, CKPT_DIR, CONTEXT_DIR, DATA_DIR,  # noqa: E402
                               MAIN_CKPT, RESULTS_DIR, ensure_kit_importable)

ensure_kit_importable()

from kit_v1.data.calendar import load_trading_days  # noqa: E402
from kit_v1.data.normalize import load_stats  # noqa: E402
from kit_v1.infer import flow_sample, load_model_and_config  # noqa: E402
from kit_control.backtest_context import build_window, terminal_log_returns  # noqa: E402
from kit_control.context_sources.pit_context import PitContext  # noqa: E402
from kit_control.model.context_adapter import ContextAdapter, ContextSpec  # noqa: E402
from kit_control.model.context_control import ContextControl  # noqa: E402

NOMINAL = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)


def coverage_at_k(samples: np.ndarray, realised: float, k: int, reps: int = 50,
                  seed: int = 0) -> float:
    """Mean 90% coverage when only ``k`` of the paths are used (random subsets)."""
    rng = np.random.default_rng(seed)
    if k >= len(samples):
        q05, q95 = np.quantile(samples, [0.05, 0.95])
        return float(q05 <= realised <= q95)
    hits = []
    for _ in range(reps):
        sub = rng.choice(samples, size=k, replace=False)
        q05, q95 = np.quantile(sub, [0.05, 0.95])
        hits.append(q05 <= realised <= q95)
    return float(np.mean(hits))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=MAIN_CKPT)
    ap.add_argument("--adapter", type=Path, default=ADAPTER_CKPT)
    ap.add_argument("--data-root", type=Path, default=DATA_DIR)
    ap.add_argument("--context-dir", type=Path, default=CONTEXT_DIR)
    ap.add_argument("--start", default="2026-09-01")
    ap.add_argument("--end", default="2026-12-01")
    ap.add_argument("--anchors", type=int, default=24)
    ap.add_argument("--codes", default="")
    ap.add_argument("--paths", type=int, default=32)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--lambdas", default="0.0,0.2")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--precision", default="bf16", choices=("fp32", "bf16", "fp16"))
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "calibration")
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(0)
    model, cfg = load_model_and_config(str(args.ckpt), "300m", 0)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    payload = torch.load(args.adapter, map_location="cpu", weights_only=False)
    spec = ContextSpec.from_dict(payload["spec"])
    adapter = ContextAdapter(spec, cfg.model.d_model,
                             hidden=int(payload.get("hidden",
                                                    payload["state_dict"]["mlp.0.weight"].shape[0])))
    adapter.load_state_dict(payload["state_dict"])
    adapter.to(device).eval()

    stats = load_stats(args.data_root / "stats.json")
    tdays = load_trading_days(args.data_root / "trade_dates.csv")
    instruments = json.loads((args.data_root / "instruments.json").read_text(encoding="utf-8"))
    codes = [c.strip() for c in args.codes.split(",") if c.strip()] or list(instruments)
    pit = PitContext(args.context_dir, verbose=False)

    jobs = []
    per_code = max(1, math.ceil(args.anchors / len(codes)))
    for code in codes:
        df = pd.read_parquet(args.data_root / "ashare" / "1d" / f"{code}.parquet")
        ts = pd.DatetimeIndex(df["datetime"])
        idx = np.flatnonzero((ts >= pd.Timestamp(args.start)) & (ts <= pd.Timestamp(args.end)))
        if len(idx) == 0:
            continue
        take = idx[np.linspace(0, len(idx) - 1, min(per_code, len(idx))).astype(int)]
        jobs += [(code, ts[i]) for i in take]
        if len(jobs) >= args.anchors:
            break
    jobs = jobs[:args.anchors]
    print(f"[calibrate] {len(jobs)} anchors, {args.paths} paths, lambdas={args.lambdas}", flush=True)

    lambdas = [float(v) for v in args.lambdas.split(",")]
    rows = []
    t0 = time.time()
    for code, anchor in jobs:
        built = build_window(cfg, args, code, anchor, stats, tdays, instruments[code])
        if built is None:
            continue
        win, realised, Lh = built
        cond = {k: v.to(device) for k, v in win["cond"].items()}
        ctx = pit.query(anchor + pd.Timedelta(hours=15))
        feats = torch.from_numpy(ctx["features"]).float().to(device).unsqueeze(0)
        mask = torch.from_numpy(ctx["mask"]).float().to(device).unsqueeze(0)
        age = torch.from_numpy(ctx["age"]).float().to(device).unsqueeze(0)
        qual = torch.from_numpy(ctx["quality"]).float().to(device).unsqueeze(0)

        def sample():
            g = torch.Generator().manual_seed(42)
            return flow_sample(model, win["x_ctx"].to(device), cond, Lh=Lh,
                               steps=args.steps, n_paths=args.paths, generator=g,
                               device=device, chunk_size=args.chunk, precision=args.precision)

        for lam in lambdas:
            if lam == 0.0:
                terminal = terminal_log_returns(sample(), win, stats, cfg)
            else:
                ctl = ContextControl(model, adapter, lambda_ctx=lam).attach()
                ctl.set_context(feats, mask, age, qual)
                terminal = terminal_log_returns(sample(), win, stats, cfg)
                ctl.detach()
            rows.append({"code": code, "anchor": str(anchor.date()), "lam": lam,
                         "realised": realised, "samples": terminal.tolist()})
        print(f"[{anchor.date()}] realised={realised:+.4f} done ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "calibration_samples.parquet", index=False)
    summarize(df, out)


def summarize(df: pd.DataFrame, out: Path) -> dict:
    summary = {}
    for lam, part in df.groupby("lam"):
        samples = np.stack([np.asarray(s) for s in part["samples"]])
        realised = part["realised"].to_numpy()
        pred_std = samples.std(axis=1)
        err = realised - samples.mean(axis=1)
        spread_skill = float(pred_std.mean() / err.std()) if err.std() > 0 else float("nan")
        # rank of the realised value inside the sampled distribution
        ranks = (samples < realised[:, None]).mean(axis=1)
        ks = [k for k in (4, 8, 16, 32) if k <= samples.shape[1]]
        cov_k = {k: float(np.mean([coverage_at_k(samples[i], realised[i], k)
                                  for i in range(len(realised))])) for k in ks}
        # empirical P(realised <= nominal quantile); should equal q when calibrated
        reliability = {f"{q:.2f}": float(np.mean(
            [realised[i] <= np.quantile(samples[i], q) for i in range(len(realised))]))
            for q in NOMINAL}
        summary[str(lam)] = {
            "n": int(len(realised)),
            "paths_per_anchor": int(samples.shape[1]),
            "mean_pred_std": float(pred_std.mean()),
            "std_of_errors": float(err.std()),
            "spread_skill": spread_skill,
            "coverage90_by_paths": cov_k,
            "p_realised_below_q": reliability,
            "rank_mean": float(ranks.mean()),
            "rank_uniform_ks": float(np.max(np.abs(
                np.sort(ranks) - np.linspace(0, 1, len(ranks))))),
            "crps": float(np.mean([np.abs(samples[i] - realised[i]).mean()
                                   - 0.5 * np.abs(samples[i][:, None] - samples[i][None, :]).mean()
                                   for i in range(len(realised))])),
        }
    (out / "calibration_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
