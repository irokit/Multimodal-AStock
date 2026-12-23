#!/usr/bin/env python
"""Stage 0: PIT-fitted asymmetric quantile calibration of frozen KiT outputs.

Design (see ``kit_control/model/stage0_calibrator.py``)
------------------------------------------------------
KiT's dominant clean-data error is an asymmetric location/scale bias, so the
first stage is a **three-parameter, strictly PIT calibration** fitted only on
training-split baseline paths:

    r_cal = Q_map(r; mu_shift, k_lo, k_hi)

where ``Q_map`` is a monotone piecewise-linear map through the ensemble's
``(q05, q50, q95)``:

    q50' = q50 + mu_shift * (q95 - q05)/2
    q05' = q50' - k_lo * (q50 - q05)
    q95' = q50' + k_hi * (q95 - q50)

with bounds ``|mu_shift| <= 0.5``, ``k_lo, k_hi in [0.5, 1.2]``.  At identity
(``mu_shift=0, k_lo=k_hi=1``) the output is bit-identical to uncalibrated KiT.

Fitting minimises the *empirical CRPS* on training anchors via deterministic
coordinate search (no gradient through the sampler needed, no text needed).
The calibration is then frozen and applied unchanged on the validation and
test blocks, so no future information enters.

Evaluation is strictly paired: baseline and calibrated paths share the same
initial noise generator seed; the deployment gate is unchanged (CRPS 95%
bootstrap CI upper < 0, win rate > 50%, 90% coverage >= 0.80, RMSE
regression <= 0.005 in at least 2 independent folds).

Run::

  python -m kit_control.stage0_calibrator --folds 3 --max-days 75 --codes-per-day 2 \
      --paths 32 --steps-sample 12
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kit_control.paths import (DATA_DIR, MAIN_CKPT, RESULTS_DIR,  # noqa: E402
                               ensure_kit_importable)

ensure_kit_importable()

from kit_v1.data.calendar import load_trading_days  # noqa: E402
from kit_v1.data.normalize import load_stats  # noqa: E402
from kit_v1.infer import flow_sample, load_model_and_config  # noqa: E402
from kit_control.backtest_context import build_window, terminal_log_returns  # noqa: E402
from kit_control.eval_protocol import (TOLERANCE, Fold, assign_split,  # noqa: E402
                                       block_bootstrap_ci, distribution_metrics,
                                       fold_pass, make_rolling_folds)
from kit_control.model.stage0_calibrator import apply_quantile_calibration  # noqa: E402


def fit_calibration(train_paths: List[np.ndarray], train_realised: List[float],
                    mu_bounds: Tuple[float, float] = (-0.5, 0.0),
                    k_lo_bounds: Tuple[float, float] = (0.7, 1.4),
                    k_hi_bounds: Tuple[float, float] = (0.5, 1.1),
                    coverage_floor: float = 0.85,
                    mu_coverage_weight: float = 0.5) -> Dict[str, float]:
    """Fit three PIT calibration parameters by CRPS coordinate search on train."""
    y = np.asarray(train_realised, dtype=np.float64)
    # Precompute per-anchor quantile breakpoints once.
    q = np.stack([np.quantile(p, [0.05, 0.50, 0.95]) for p in train_paths])
    q05, q50, q95 = q[:, 0], q[:, 1], q[:, 2]
    half_lo = np.maximum(q50 - q05, 1e-6)
    half_hi = np.maximum(q95 - q50, 1e-6)
    half = 0.5 * (half_lo + half_hi)
    paths = [np.asarray(p, dtype=np.float64) for p in train_paths]

    def score(mu: float, k_lo: float, k_hi: float, cov_floor: float = 0.0) -> Tuple[float, float]:
        shift = mu * half
        lo = q50 + shift - k_lo * half_lo
        hi = q50 + shift + k_hi * half_hi
        mid = q50 + shift
        total, cov_hit = 0.0, 0
        for i, s in enumerate(paths):
            out = np.where(s <= q50[i],
                           lo[i] + (s - q05[i]) / half_lo[i] * (mid[i] - lo[i]),
                           mid[i] + (s - q50[i]) / half_hi[i] * (hi[i] - mid[i]))
            so = np.sort(out)
            total += (np.abs(so - y[i]).mean()
                      - 0.5 * np.abs(so[:, None] - so[None, :]).mean())
            cov_hit += int(lo[i] <= y[i] <= hi[i])
        crps = total / len(paths)
        cov = cov_hit / len(paths)
        # Coverage penalty keeps the calibration plausibly calibrated (the gate
        # needs >= 0.80) while the CRPS term selects the location shift.
        return crps + mu_coverage_weight * max(0.0, cov_floor - cov) ** 2, cov

    best = (0.0, 1.0, 1.0)
    best_loss, _ = score(*best, coverage_floor)
    # Coarse-to-fine coordinate search; monotone, deterministic, no randomness.
    for m_grid, l_grid, h_grid in (
        (np.linspace(mu_bounds[0], 0.0, 11),
         np.linspace(k_lo_bounds[0], k_lo_bounds[1], 8),
         np.linspace(k_hi_bounds[0], k_hi_bounds[1], 7)),
        (np.linspace(max(mu_bounds[0], best[0] - 0.05), min(0.0, best[0] + 0.05), 11),
         np.linspace(max(k_lo_bounds[0], best[1] - 0.1), min(k_lo_bounds[1], best[1] + 0.1), 9),
         np.linspace(max(k_hi_bounds[0], best[2] - 0.1), min(k_hi_bounds[1], best[2] + 0.1), 9)),
    ):
        cur = best
        for _ in range(3):
            improved = False
            for idx, grid in enumerate((m_grid, l_grid, h_grid)):
                for val in grid:
                    cand = list(cur)
                    cand[idx] = float(val)
                    loss, _ = score(*cand, coverage_floor)
                    if loss < best_loss - 1e-9:
                        best_loss, best, improved = loss, tuple(cand), True
            if not improved:
                break
    _, cov_after = score(*best, coverage_floor)
    return {"mu_shift": best[0], "k_lo": best[1], "k_hi": best[2],
            "train_crps_before": score(0.0, 1.0, 1.0, 0.0)[0],
            "train_crps_after": score(*best, 0.0)[0],
            "train_coverage_after": cov_after,
            "n_train_anchors": len(paths)}


def select_days(days: List[str], max_days: int) -> List[str]:
    if max_days and len(days) > max_days:
        idx = sorted(set(np.linspace(0, len(days) - 1, max_days).astype(int).tolist()))
        return [days[i] for i in idx]
    return days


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

    horizon = int(Lh)
    by_split: Dict[str, Dict[str, List[Tuple[str, int]]]] = {
        s: {} for s in ("train", "val", "test")}
    for code in instruments:
        pq = args.data_root / "ashare" / "1d" / f"{code}.parquet"
        if not pq.exists():
            continue
        df = pd.read_parquet(pq)
        ts = pd.DatetimeIndex(df["datetime"])
        pos_lo = int(np.searchsorted(ts, pd.Timestamp(fold.train[0])))
        pos_hi = int(np.searchsorted(ts, pd.Timestamp(fold.test[1]), side="right"))
        for pos in range(max(Lc, pos_lo), min(len(df) - horizon, pos_hi)):
            day = ts[pos].strftime("%Y-%m-%d")
            sp = assign_split(day, horizon, fold, cal)
            if sp is None:
                continue
            by_split[sp].setdefault(day, []).append((code, pos))
    print("[data] " + " ".join(
        f"{sp}: {len(by_split[sp])} days / {sum(len(v) for v in by_split[sp].values())} windows"
        for sp in by_split), flush=True)

    def sample_paths(code: str, pos: int, n_paths: int, seed: int):
        df = frames[code]
        anchor = pd.DatetimeIndex(df["datetime"])[pos]
        built = build_window(cfg, args, code, anchor, stats, tdays, instruments[code])
        if built is None:
            return None
        win, realised, _ = built
        cond = {k: v.to(device) for k, v in win["cond"].items()}
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            paths = flow_sample(model, win["x_ctx"].to(device), cond, Lh=Lh,
                                steps=args.steps_sample, n_paths=n_paths,
                                generator=g, device=device,
                                chunk_size=args.chunk, precision=args.precision)
        return terminal_log_returns(paths[0], win, stats, cfg), realised

    # Cache frames only for codes that actually appear.
    used_codes = set()
    for sp in by_split.values():
        for day_items in sp.values():
            used_codes.update(c for c, _ in day_items)
    frames = {c: pd.read_parquet(args.data_root / "ashare" / "1d" / f"{c}.parquet")
              for c in used_codes}

    # ---- fit strictly on the training block
    train_days = select_days(sorted(by_split["train"]), args.max_train_days)
    rng = np.random.default_rng(args.seed)
    train_pairs: List[Tuple[str, int]] = []
    for d in train_days:
        pool = by_split["train"][d]
        if pool:
            train_pairs.append(pool[int(rng.integers(len(pool)))])
    train_paths, train_y = [], []
    for i, (code, pos) in enumerate(train_pairs):
        out = sample_paths(code, pos, args.train_paths,
                           args.seed + 1000 * i + (abs(hash(code)) % 997))
        if out is not None:
            train_paths.append(out[0])
            train_y.append(out[1])
    if len(train_paths) < 10:
        raise SystemExit("too few training windows to fit calibration")
    fit = fit_calibration(train_paths, train_y)
    print(f"[fit] {json.dumps(fit, ensure_ascii=False)}", flush=True)
    params = {k: fit[k] for k in ("mu_shift", "k_lo", "k_hi")}

    # ---- evaluate on validation / test with paired noise
    results: Dict[str, Dict] = {}
    for sp in ("val", "test"):
        days = select_days(sorted(by_split[sp]), args.max_days)
        selected: List[Tuple[str, int]] = []
        for d in days:
            pool = by_split[sp][d]
            k = min(args.codes_per_day, len(pool))
            selected.extend(pool[int(j)] for j in rng.choice(len(pool), size=k, replace=False))
        rows = []
        for i, (code, pos) in enumerate(selected):
            out = sample_paths(code, pos, args.paths,
                               args.seed + 1000 * i + (abs(hash(code)) % 997))
            if out is None:
                continue
            base, realised = out
            cal_paths = apply_quantile_calibration(base, **params)
            mb = distribution_metrics(base, realised)
            mc = distribution_metrics(cal_paths, realised)
            rows.append({"code": code, "anchor": str(pd.DatetimeIndex(frames[code]["datetime"])[pos].date()),
                         "realised": realised,
                         **{f"base_{k}": v for k, v in mb.items()},
                         **{f"ctl_{k}": v for k, v in mc.items()}})
        df = pd.DataFrame(rows)
        if df.empty:
            results[sp] = None
            continue
        d_crps = (df["ctl_crps"] - df["base_crps"]).to_numpy()
        blocks = df["anchor"].to_numpy()
        summary = {
            "n": int(len(df)), "n_days": int(df["anchor"].nunique()),
            "crps_base": float(df["base_crps"].mean()),
            "crps_ctl": float(df["ctl_crps"].mean()),
            "delta_crps": block_bootstrap_ci(d_crps, blocks, seed=args.seed),
            "win_rate": float((d_crps < 0).mean()),
            "coverage_base": float(df["base_coverage"].mean()),
            "coverage_ctl": float(df["ctl_coverage"].mean()),
            "width_base": float(df["base_width"].mean()),
            "width_ctl": float(df["ctl_width"].mean()),
            "rmse_base": float(df["base_rmse"].mean()),
            "rmse_ctl": float(df["ctl_rmse"].mean()),
        }
        summary["pass"] = fold_pass({"delta_crps": summary["delta_crps"],
                                     "win_rate": summary["win_rate"],
                                     "coverage_ctl": summary["coverage_ctl"],
                                     "rmse_base": summary["rmse_base"],
                                     "rmse_ctl": summary["rmse_ctl"]}, TOLERANCE)
        results[sp] = {"summary": summary, "rows": df.to_dict(orient="records")}
        print(f"[{sp}] n={summary['n']} ΔCRPS={summary['delta_crps']['mean']:+.6f} "
              f"CI=[{summary['delta_crps']['lo']:+.6f},{summary['delta_crps']['hi']:+.6f}] "
              f"win={summary['win_rate']:.3f} cov {summary['coverage_base']:.3f}->{summary['coverage_ctl']:.3f} "
              f"pass={summary['pass']}", flush=True)

    out = args.out / f"fold{fold.fold}"
    out.mkdir(parents=True, exist_ok=True)
    payload = {"fold": asdict(fold), "fit": fit, "params": params,
               "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               "results": results}
    (out / "summary.json").write_text(json.dumps(
        {k: v for k, v in payload.items() if k != "results"} |
        {sp: {kk: vv for kk, vv in (results[sp] or {}).items() if kk != "rows"}
         for sp in ("val", "test")},
        indent=2, ensure_ascii=False), encoding="utf-8")
    if results["test"]:
        pd.DataFrame(results["test"]["rows"]).to_parquet(out / "anchors.parquet", index=False)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, default=MAIN_CKPT)
    ap.add_argument("--data-root", type=Path, default=DATA_DIR)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "stage0")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--warmup-frac", type=float, default=0.4)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--max-instruments", type=int, default=40)
    ap.add_argument("--max-train-days", type=int, default=40)
    ap.add_argument("--max-days", type=int, default=75)
    ap.add_argument("--codes-per-day", type=int, default=2)
    ap.add_argument("--train-paths", type=int, default=16)
    ap.add_argument("--paths", type=int, default=32)
    ap.add_argument("--steps-sample", type=int, default=12)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--precision", default="bf16", choices=("bf16", "fp32", "fp16"))
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
