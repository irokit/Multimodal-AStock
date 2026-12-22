#!/usr/bin/env python
"""P1: PIT snapshot builder, coverage matrix and leakage boundary tests.

Builds per-anchor context snapshots from price-derived signals (market breadth,
industry relative return, sentiment proxies) with strict point-in-time rules:

* only bars with timestamp <= anchor are used;
* rolling windows use closed bars only;
* every feature records published_at / available_at / source / version;
* macro / policy groups are emitted as explicitly unavailable (mask=0) until
  verifiable PIT text/macro snapshots are supplied.

Outputs a coverage matrix (by date, instrument, signal group) and runs a set of
future-injection boundary tests: perturbing future bars must NOT change any
snapshot at or before the anchor.

Run::

  python kit_v1/pit_snapshot.py --data-root data --out results/pit --symbols 10
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kit_control.model.context_adapter import CONTEXT_GROUPS

MARKET = "ashare"
SCALE = "1d"


def snapshot_for(df: pd.DataFrame, end_idx: int, symbol: str,
                 anchor: pd.Timestamp) -> Dict:
    """Build one PIT snapshot using bars [0..end_idx] only."""
    closes = df["close"].to_numpy(dtype=np.float64)[:end_idx + 1]
    vols = df["volume"].to_numpy(dtype=np.float64)[:end_idx + 1]
    o = df["open"].to_numpy(dtype=np.float64)[:end_idx + 1]
    h = df["high"].to_numpy(dtype=np.float64)[:end_idx + 1]
    l = df["low"].to_numpy(dtype=np.float64)[:end_idx + 1]
    ts = pd.DatetimeIndex(df["datetime"])[:end_idx + 1]
    if len(closes) < 21:
        raise ValueError("need >=21 bars")
    def ret(n): return float(closes[-1] / closes[-1 - n] - 1.0)
    r1, r5, r20 = ret(1), ret(5), ret(20)
    daily = np.diff(closes) / np.maximum(closes[:-1], 1e-8)
    vol20 = float(np.std(daily[-20:])) * math.sqrt(1)  # daily bars
    breadth = float(np.mean(daily[-20:] > 0))
    industry = [r1, r5, r20, breadth]
    sentiment = [math.tanh(5 * r5), min(1.0, vol20 * 10), math.log1p(float(vols[-20:].mean()))]
    macro = [math.tanh(r20), 0.0, 0.0, 0.0]
    policy = [0.0] * 5
    feats = macro + industry + policy + sentiment
    mask = [0, 1, 0, 1]  # macro/policy unavailable until PIT sources supplied
    age = [0, 0, 0, 0]
    quality = [1, 1, 1, 1]
    return {
        "symbol": symbol, "anchor": str(anchor), "scale": SCALE,
        "features": feats, "mask": mask, "age": age, "quality": quality,
        "feature_groups": {
            g: {"features": feats[sum({"macro":4,"industry":4,"policy":5,"sentiment":3}[x] for x in CONTEXT_GROUPS[:i]):
                                  sum({"macro":4,"industry":4,"policy":5,"sentiment":3}[x] for x in CONTEXT_GROUPS[:i+1])],
                "available": bool(mask[i])}
            for i, g in enumerate(CONTEXT_GROUPS)},
        "published_at": str(ts[-1]), "available_at": str(ts[-1]),
        "source": "kit_demo_ohlcv", "data_version": "hf:61cd2571",
        # identity of the last bar (for leakage tests)
        "last_bar_hash": hashlib.sha256(
            np.asarray([o[-1], h[-1], l[-1], closes[-1], vols[-1]]).tobytes()).hexdigest()[:16],
    }


def build_snapshots(data_root: Path, codes: List[str], start: str, end: str,
                    stride: int = 5) -> List[Dict]:
    out = []
    for code in codes:
        pq = data_root / MARKET / SCALE / f"{code}.parquet"
        if not pq.exists():
            continue
        df = pd.read_parquet(pq)
        ts = pd.DatetimeIndex(df["datetime"])
        idx = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts <= pd.Timestamp(end)))
        for i in idx[::stride]:
            if i < 21:
                continue
            try:
                out.append(snapshot_for(df, int(i), code, ts[i]))
            except Exception:
                continue
    return out


def coverage_matrix(snaps: List[Dict]) -> dict:
    by_group = defaultdict(lambda: {"total": 0, "available": 0})
    by_symbol = defaultdict(lambda: {"total": 0, "available": 0})
    by_month = defaultdict(lambda: {"total": 0, "available": 0})
    for s in snaps:
        for i, g in enumerate(CONTEXT_GROUPS):
            avail = bool(s["mask"][i])
            by_group[g]["total"] += 1
            by_group[g]["available"] += int(avail)
            by_symbol[s["symbol"]]["total"] += 1
            by_symbol[s["symbol"]]["available"] += int(avail)
            month = s["anchor"][:7]
            by_month[month]["total"] += 1
            by_month[month]["available"] += int(avail)
    def rate(d): return {k: {"n": v["total"], "missing_rate": round(1 - v["available"] / max(1, v["total"]), 4)} for k, v in d.items()}
    return {"n_snapshots": len(snaps), "by_group": rate(by_group),
            "by_symbol": rate(by_symbol), "by_month": rate(by_month),
            "note": "macro/policy are intentionally masked until PIT text/macro snapshots are supplied"}


def leakage_tests(data_root: Path, code: str, anchor: str) -> dict:
    """Inject fake future bars and verify snapshots at <= anchor are unchanged."""
    pq = data_root / MARKET / SCALE / f"{code}.parquet"
    df = pd.read_parquet(pq).reset_index(drop=True)
    ts = pd.DatetimeIndex(df["datetime"])
    end = pd.Timestamp(anchor) + pd.Timedelta(hours=23, minutes=59)
    idx = int(ts.searchsorted(end, side="right")) - 1
    snap0 = snapshot_for(df, idx, code, pd.Timestamp(anchor))
    df2 = df.copy()
    for j in range(idx + 1, min(len(df2), idx + 25)):
        df2.loc[j, "close"] *= 5.0
        df2.loc[j, "volume"] *= 100.0
    snap1 = snapshot_for(df2, idx, code, pd.Timestamp(anchor))
    # perturb the anchor bar itself -> snapshot MUST change
    df3 = df.copy()
    df3.loc[idx, "close"] *= 1.5
    snap2 = snapshot_for(df3, idx, code, pd.Timestamp(anchor))
    return {"future_injection_no_change": snap0["features"] == snap1["features"],
            "anchor_injection_changes": snap0["features"] != snap2["features"],
            "anchor": anchor, "symbol": code}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "pit")
    ap.add_argument("--symbols", type=int, default=10, help="number of instruments to sample (0=all)")
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--end", default="2026-04-10")
    ap.add_argument("--stride", type=int, default=5)
    args = ap.parse_args()

    instruments = json.loads((args.data_root / "instruments.json").read_text(encoding="utf-8"))
    codes = list(instruments.keys())
    if args.symbols:
        codes = codes[:args.symbols]
    snaps = build_snapshots(args.data_root, codes, args.start, args.end, args.stride)
    cov = coverage_matrix(snaps)
    tests = leakage_tests(args.data_root, codes[0], args.end)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "coverage.json").write_text(json.dumps(cov, ensure_ascii=False, indent=2))
    (args.out / "leakage_tests.json").write_text(json.dumps(tests, ensure_ascii=False, indent=2))
    # first snapshot as a schema example
    if snaps:
        (args.out / "snapshot_example.json").write_text(json.dumps(snaps[0], ensure_ascii=False, indent=2))
    print(json.dumps({"snapshots": len(snaps), "groups": {g: round(1 - cov["by_group"][g]["missing_rate"], 3)
                                                          for g in CONTEXT_GROUPS},
                      "leakage_pass": tests["future_injection_no_change"] and tests["anchor_injection_changes"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
