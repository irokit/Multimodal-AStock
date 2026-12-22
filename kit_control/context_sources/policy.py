#!/usr/bin/env python
"""Policy context source (plan §7.6) from CCTV news text + a rule classifier.

Policy events are market-level: each headline is classified into
(monetary / fiscal / industry / regulatory / geopolitical), and only
market-wide events feed ``c``.  Per-stock announcements belong to ``x``.

PIT: ``alternative_news_cctv`` is broadcast at 19:00 Asia/Shanghai, so an item
dated day d is available from day d 19:00 and is assigned to the next anchor.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):  # run as a script: put the repo root on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kit_control.paths import (ADAPTER_CKPT, CKPT_DIR, CONTEXT_DIR, DATA_DIR,
                               MAIN_CKPT, RESULTS_DIR, RUNTIME, ensure_kit_importable)
ensure_kit_importable()

CATEGORY_KEYWORDS = {
    "monetary": ["降准", "降息", "利率", "货币政策", "流动性", "再贷款", "mlf", "lpr", "公开市场"],
    "fiscal": ["财政", "专项债", "赤字", "减税", "补贴", "国债", "转移支付"],
    "industry": ["产业", "新质生产力", "新能源", "半导体", "芯片", "人工智能", "制造业", "设备更新"],
    "regulatory": ["证监会", "监管", "退市", "ipo", "并购重组", "上市公司", "交易所", "处罚"],
    "geopolitical": ["关税", "制裁", "出口管制", "地缘", "贸易", "反制"],
}
# per-stock markers -> belongs to x, not c
STOCK_MARKERS = ["股份有限公司", "本公司", "控股子公司"]


def classify(text: str) -> dict:
    low = (text or "").lower()
    hits = {cat: sum(1 for kw in kws if kw in low) for cat, kws in CATEGORY_KEYWORDS.items()}
    total = sum(hits.values())
    per_stock = any(m in (text or "") for m in STOCK_MARKERS)
    scope = "stock" if per_stock else "market"
    return {"hits": hits, "n_events": total, "scope": scope,
            "confidence": float(min(1.0, total / 3.0))}


def fetch_cctv(start: str, end: str, workers: int = 8) -> pd.DataFrame:
    import akshare as ak
    from concurrent.futures import ThreadPoolExecutor

    days = [d.strftime("%Y%m%d") for d in pd.date_range(start, end, freq="D")]
    # 每天 12 条新闻串行下载约 3s；并发只是为了缩短回填时间，不改变内容。
    def one(day: str):
        try:
            df = ak.alternative_news_cctv(date=day)
        except Exception:
            return None
        if df is None or df.empty:
            return None
        df = df.copy()
        df["date"] = f"{day[:4]}-{day[4:6]}-{day[6:]}"
        return df

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        frames = [f for f in pool.map(one, days) if f is not None]
    if not frames:
        return pd.DataFrame(columns=["date", "title", "content"])
    raw = pd.concat(frames, ignore_index=True)
    raw = raw.rename(columns={"date": "date", "title": "title", "content": "content"})
    return raw


def build(out: Path, start: str, end: str, workers: int = 8) -> dict:
    raw = fetch_cctv(start, end, workers)
    if raw.empty:
        raise SystemExit("no CCTV news retrieved")
    raw["text"] = (raw.get("title", "").fillna("") + "。" + raw.get("content", "").fillna(""))
    records = []
    for _, r in raw.iterrows():
        info = classify(r["text"])
        rec = {"date": r["date"], "scope": info["scope"], "n_events": info["n_events"],
               "confidence": info["confidence"]}
        rec.update({f"cat_{k}": v for k, v in info["hits"].items()})
        records.append(rec)
    ev = pd.DataFrame(records)
    market = ev[ev["scope"] == "market"]
    daily = market.groupby("date").agg(
        n_events=("n_events", "sum"), confidence=("confidence", "mean"),
        **{f"cat_{c}": (f"cat_{c}", "sum") for c in CATEGORY_KEYWORDS}).reset_index()
    daily["group"] = "policy"
    daily["mask"] = 1
    daily["quality"] = daily["confidence"].clip(0, 1)
    # broadcast 19:00 -> available to the next anchor
    daily["available_at"] = (pd.to_datetime(daily["date"]) + pd.Timedelta(hours=19)).astype(str)
    daily["anchor_date"] = (pd.to_datetime(daily["date"]) + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    daily["freshness"] = np.exp(-np.arange(len(daily))[::-1] / 10.0)
    daily["source"] = "cctv_news"
    daily["source_version"] = "akshare:alternative_news_cctv"
    out.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(out, index=False)
    summary = {"days": int(daily["date"].nunique()), "rows": int(len(daily)),
               "date_min": daily["date"].min(), "date_max": daily["date"].max(),
               "stock_scoped_events": int((ev["scope"] == "stock").sum()),
               "out": str(out)}
    (out.with_name("policy_summary.json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2026-06-01")
    ap.add_argument("--end", default="2026-12-15")
    ap.add_argument("--out", type=Path, default=CONTEXT_DIR / "policy.parquet")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    print(json.dumps(build(args.out, args.start, args.end, args.workers), ensure_ascii=False))


if __name__ == "__main__":
    main()
