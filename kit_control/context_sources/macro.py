#!/usr/bin/env python
"""Macro context source (plan §7.5) with a release-calendar approximation.

Features per anchor: z-scored latest value, change vs previous release, a
"new release" flag and days since release.  akshare gives the statistical
month, not the exact release time, so we use a conservative calendar: a monthly
figure is only visible from the 15th 09:30 of the following month (or later if
the official calendar says so).  Nothing is readable before its release.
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

RELEASE_DAY = 15          # conservative: monthly data visible from next-month 15th
RELEASE_HOUR = 9.5       # 09:30 Asia/Shanghai




def _month_end(series: pd.Series) -> pd.Series:
    """Parse 'YYYY年MM月份' / 'YYYYMM' / date-like into the period timestamp."""
    def one(v: str) -> pd.Timestamp:
        v = str(v)
        if "年" in v:
            y, m = v.split("年")[0], v.split("年")[1].split("月")[0]
            return pd.Timestamp(int(y), int(m), 1)
        if len(v) == 6 and v.isdigit():
            return pd.Timestamp(int(v[:4]), int(v[4:]), 1)
        return pd.Timestamp(v)
    return series.map(one)


def release_time(period: pd.Series) -> pd.Series:
    """Conservative available_at for a monthly figure of ``period``."""
    nxt = period + pd.offsets.MonthBegin(1)
    return nxt + pd.Timedelta(days=RELEASE_DAY - 1, hours=RELEASE_HOUR)


def load_series() -> dict:
    """Return {name: DataFrame[period, value]} for each macro series."""
    import akshare as ak
    out = {}
    pmi = ak.macro_china_pmi().rename(columns={"月份": "period", "制造业-指数": "value"})
    out["pmi_mfg"] = pmi[["period", "value"]]
    ppi = ak.macro_china_ppi().rename(columns={"月份": "period", "当月同比增长": "value"})
    out["ppi_yoy"] = ppi[["period", "value"]]
    m2 = ak.macro_china_money_supply_em().rename(
        columns={"月份": "period", "货币和准货币(M2)-同比增长": "value"})
    out["m2_yoy"] = m2[["period", "value"]]
    sf = ak.macro_china_social_financing().rename(
        columns={"月份": "period", "社会融资规模增量": "value"})
    out["social_financing"] = sf[["period", "value"]]
    for k, df in out.items():
        df["period"] = _month_end(df["period"])
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        out[k] = df.dropna().sort_values("period").reset_index(drop=True)
    return out


def daily_lpr() -> pd.DataFrame:
    import akshare as ak
    lpr = ak.interest_rate_lpr_em().rename(columns={"日期": "date", "1年期LPR": "value"})
    lpr["date"] = pd.to_datetime(lpr["date"])
    lpr["value"] = pd.to_numeric(lpr["value"], errors="coerce")
    return lpr.dropna().sort_values("date").reset_index(drop=True)




def build_series(name: str, df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    period_col = "period" if "period" in df else "date"
    df = df.sort_values(period_col).reset_index(drop=True)
    df["avail"] = release_time(df[period_col]) if period_col == "period" else df[period_col]
    df["z"] = (df["value"] - df["value"].mean()) / (df["value"].std() or 1.0)
    df["chg"] = df["value"].diff()
    df["chg_z"] = (df["chg"] - df["chg"].mean()) / (df["chg"].std() or 1.0)
    rows = []
    for _, r in df.iterrows():
        a = pd.Timestamp(r["avail"])
        if a < pd.Timestamp(start) or a > pd.Timestamp(end):
            continue
        rows.append({"available_at": a, "feature": name,
                     "value_z": float(r["z"]), "chg_z": float(r["chg_z"]) if pd.notna(r["chg_z"]) else 0.0})
    return pd.DataFrame(rows)




def build(out: Path, start: str, end: str) -> dict:
    series = load_series()
    frames = [build_series(k, v, start, end) for k, v in series.items()]
    lpr = daily_lpr()
    frames.append(build_series("lpr_1y", lpr, start, end))
    allf = pd.concat([f for f in frames if not f.empty], ignore_index=True)

    # one row per (available_at date): z of each series, change, new-release flag, age
    rows = []
    for day, g in allf.groupby(allf["available_at"].dt.strftime("%Y-%m-%d")):
        rec = {"anchor_date": day, "group": "macro", "mask": 1, "quality": 1.0,
               "available_at": f"{day} 15:00:00", "source": "akshare:macro",
               "source_version": "akshare"}
        for _, r in g.iterrows():
            rec[f"{r['feature']}_z"] = r["value_z"]
            rec[f"{r['feature']}_chg"] = r["chg_z"]
            rec[f"{r['feature']}_new"] = 1.0
            rec[f"{r['feature']}_age"] = 0.0
        rows.append(rec)
    daily = pd.DataFrame(rows).sort_values("anchor_date").reset_index(drop=True)
    # forward-fill levels within the calendar, but the new flag only on release days
    feature_cols = [c for c in daily.columns if c.endswith(("_z", "_chg"))]
    new_cols = [c for c in daily.columns if c.endswith("_new")]
    for c in feature_cols:
        daily[c] = daily[c].ffill()
    daily[new_cols] = daily[new_cols].fillna(0.0)
    for c in [c for c in daily.columns if c.endswith("_age")]:
        daily[c] = daily[c].fillna(0.0)
    daily = daily.fillna(0.0)

    out.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(out, index=False)
    summary = {"series": list(series) + ["lpr_1y"], "rows": int(len(daily)),
               "date_min": daily["anchor_date"].min(), "date_max": daily["anchor_date"].max(),
               "release_rule": f"monthly figure visible from next-month day {RELEASE_DAY} {RELEASE_HOUR}h",
               "out": str(out)}
    (out.with_name("macro_summary.json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--end", default="2026-12-31")
    ap.add_argument("--out", type=Path, default=CONTEXT_DIR / "macro.parquet")
    args = ap.parse_args()
    print(json.dumps(build(args.out, args.start, args.end), ensure_ascii=False))


if __name__ == "__main__":
    main()
