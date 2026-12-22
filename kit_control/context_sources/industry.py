#!/usr/bin/env python
"""Industry context source (plan §7.4) from Shenwan level-1 indices.

The industry environment is a market-level quantity: every stock in an industry
sees the same index, so it belongs to ``c`` (not to ``x``).  We fetch daily SW
index history and derive 1/5/20d returns, 20d volatility and up-day breadth.
The target stock's own return is never used here.

Run::

  python kit_v1/context_sources/industry.py --indices 801120,801080 --out data/context/industry.parquet
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):  # run as a script: put the repo root on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kit_control.paths import (ADAPTER_CKPT, CKPT_DIR, CONTEXT_DIR, DATA_DIR,
                               MAIN_CKPT, RESULTS_DIR, RUNTIME, ensure_kit_importable)
ensure_kit_importable()

# Stable eight-industry universe.  The 31-industry table is retained as a
# separate artifact but empirical ablation showed it makes the small HCC
# controller unstable; training defaults back to this validated subset.
SW_L1 = {
    "食品饮料": "801120", "电子": "801080", "银行": "801780", "医药生物": "801150",
    "电力设备": "801730", "计算机": "801750", "有色金属": "801050", "非银金融": "801790",
}


def fetch_index(code: str) -> pd.DataFrame:
    import akshare as ak
    df = ak.index_hist_sw(symbol=code, period="day")
    df = df.rename(columns={"日期": "date", "收盘": "close", "开盘": "open",
                            "最高": "high", "最低": "low", "成交量": "volume",
                            "成交额": "amount"})
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"].astype(float)
    ret = close.pct_change()
    out = pd.DataFrame({"anchor_date": df["date"].dt.strftime("%Y-%m-%d")})
    out["r1"] = close.pct_change(1)
    out["r5"] = close.pct_change(5)
    out["r20"] = close.pct_change(20)
    out["vol20"] = ret.rolling(20).std()
    out["breadth20"] = (ret > 0).rolling(20).mean()
    return out.dropna().reset_index(drop=True)


def build(indices: dict, out: Path) -> dict:
    frames = []
    for name, code in indices.items():
        try:
            f = features(fetch_index(code))
        except Exception as error:
            print(f"[warn] {name}({code}) failed: {error}")
            continue
        if f.empty:
            continue
        f["industry"] = name
        f["sw_code"] = code
        frames.append(f)
    if not frames:
        raise SystemExit("no industry index retrieved")
    allf = pd.concat(frames, ignore_index=True)
    # market-level aggregate across industries
    agg = (allf.groupby("anchor_date").agg(
        ind_r1=("r1", "mean"), ind_r5=("r5", "mean"), ind_r20=("r20", "mean"),
        ind_vol20=("vol20", "mean"), ind_breadth=("breadth20", "mean"),
        ind_dispersion=("r1", "std"), n_industries=("r1", "size")).reset_index())
    agg["group"] = "industry"
    agg["mask"] = 1
    agg["quality"] = 1.0
    agg["available_at"] = agg["anchor_date"] + " 15:00:00"
    agg["source"] = "sw_index(index_hist_sw)"
    agg["source_version"] = "akshare:index_hist_sw"
    out.parent.mkdir(parents=True, exist_ok=True)
    agg.to_parquet(out, index=False)
    allf.to_parquet(out.with_name("industry_by_index.parquet"), index=False)
    summary = {"n_industries": int(allf["industry"].nunique()),
               "date_min": agg["anchor_date"].min(), "date_max": agg["anchor_date"].max(),
               "rows": int(len(agg)), "out": str(out)}
    (out.with_name("industry_summary.json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--indices", default=",".join(SW_L1.values()))
    ap.add_argument("--out", type=Path, default=CONTEXT_DIR / "industry.parquet")
    args = ap.parse_args()
    code_to_name = {v: k for k, v in SW_L1.items()}
    indices = {code_to_name.get(c, c): c for c in args.indices.split(",") if c}
    print(json.dumps(build(indices, args.out), ensure_ascii=False))


if __name__ == "__main__":
    main()
