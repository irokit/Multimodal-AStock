#!/usr/bin/env python
"""Sentiment context source (plan §7.3).

Single-text scoring uses ``yiyanghkust/finbert-tone-chinese`` (labels are
Neutral=0, Positive=1, Negative=2 -- NOT alphabetical, read ``id2label``).
The market-level context is a three-layer aggregate::

    s_k            = P(pos)_k - P(neg)_k                  # per text
    S_{i,t}        = sum_k w_k s_k / sum_k w_k             # per stock per day
    c_sentiment_t  = [mean_i S, std_i S, pct_i S]          # cross-section

PIT: every text carries ``published_at`` and is assigned to the next valid
anchor.  With ``--dual-anchor`` the two anchors are 11:30 (morning close) and
15:00 (afternoon close); text published before 11:30 joins the morning anchor,
text in (11:30, 15:00] joins the afternoon anchor, and later text rolls to the
next trading day.  Without that flag the legacy single 15:00 anchor is kept.
Text whose availability cannot be proven stays out of the anchor.

Run::

  python kit_v1/context_sources/sentiment.py --symbols 300368 --start 2026-01-01 \\
      --end 2026-12-31 --out data/context/sentiment.parquet
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

if __package__ in (None, ""):  # run as a script: put the repo root on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kit_control.paths import (ADAPTER_CKPT, CKPT_DIR, CONTEXT_DIR, DATA_DIR,
                               MAIN_CKPT, RESULTS_DIR, RUNTIME, ensure_kit_importable)
ensure_kit_importable()

MODEL_DIR_DEFAULT = Path(os.environ.get("FINBERT_DIR", "") or (RUNTIME / "models" / "finbert-tone-chinese")).expanduser()
ANCHOR_HOUR = 15  # legacy single-anchor close
AM_ANCHOR = (11, 30)  # Asia/Shanghai morning close
PM_ANCHOR = (15, 0)   # Asia/Shanghai afternoon close


# ------------------------------------------------------------------ scoring
class FinbertScorer:
    """Wraps finbert-tone-chinese with a content-hash cache."""

    def __init__(self, model_dir: Path, device: Optional[str] = None, max_length: int = 256):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).eval()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)
        self.max_length = max_length
        self.id2label = dict(self.model.config.id2label)
        self.pos_idx = next(i for i, l in self.id2label.items() if l.lower() == "positive")
        self.neg_idx = next(i for i, l in self.id2label.items() if l.lower() == "negative")
        self.cache: Dict[str, Dict[str, float]] = {}

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def score(self, texts: List[str], batch_size: int = 16) -> List[Dict[str, float]]:
        todo = [(i, t) for i, t in enumerate(texts) if self._key(t) not in self.cache]
        for start in range(0, len(todo), batch_size):
            chunk = todo[start:start + batch_size]
            enc = self.tok([t for _, t in chunk], padding=True, truncation=True,
                           max_length=self.max_length, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with self.torch.no_grad():
                probs = self.torch.softmax(self.model(**enc).logits, dim=-1).cpu().numpy()
            for (i, t), p in zip(chunk, probs):
                self.cache[self._key(t)] = {
                    "p_pos": float(p[self.pos_idx]),
                    "p_neu": float(p[self.id2label_neu]),
                    "p_neg": float(p[self.neg_idx]),
                }
        return [self.cache[self._key(t)] for t in texts]

    @property
    def id2label_neu(self) -> int:
        return next(i for i, l in self.id2label.items() if l.lower() == "neutral")


# ------------------------------------------------------------------ sources
NEWS_SEARCH_URL = "https://search-api-web.eastmoney.com/search/jsonp"


def fetch_news(symbol: str, max_pages: int = 5, page_size: int = 100,
               timeout: float = 20.0) -> pd.DataFrame:
    """Eastmoney per-stock news with pagination.

    ``akshare.stock_news_em`` hard-codes ``pageIndex=1, pageSize=10``, so it can
    only ever return the 10 most recent articles.  The underlying search API
    accepts up to 100 per page and has several pages (typically ~5, i.e. a few
    months), so we page through it ourselves until it returns an empty page.
    """
    import httpx
    rows = []
    for page in range(1, max_pages + 1):
        inner = {
            "uid": "", "keyword": symbol, "type": ["cmsArticleWebOld"],
            "client": "web", "clientType": "web", "clientVersion": "curr",
            "param": {"cmsArticleWebOld": {
                "searchScope": "default", "sort": "default", "pageIndex": page,
                "pageSize": page_size, "preTag": "<em>", "postTag": "</em>"}},
        }
        response = httpx.get(
            NEWS_SEARCH_URL,
            params={"cb": "jQuery1", "param": json.dumps(inner, ensure_ascii=False), "_": "1"},
            headers={"user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/142.0",
                     "referer": f"https://so.eastmoney.com/news/s?keyword={symbol}"},
            timeout=timeout)
        response.raise_for_status()
        text = response.text
        payload = json.loads(text[text.find("(") + 1:text.rfind(")")])
        items = (payload.get("result") or {}).get("cmsArticleWebOld") or []
        if not items:
            break
        rows.extend(items)
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["stock_code", "published_at", "title", "text", "source", "url"])
    df = df.rename(columns={"date": "published_at", "mediaName": "source",
                           "title": "title", "content": "content", "code": "article_code"})
    for col in ("title", "content"):
        df[col] = (df[col].fillna("").astype(str)
                   .str.replace(r"</?em>", "", regex=True)
                   .str.replace("\u3000", "", regex=True)
                   .str.replace(r"\r\n", " ", regex=True))
    df["url"] = "http://finance.eastmoney.com/a/" + df["article_code"].astype(str) + ".html"
    df["text"] = (df["title"] + "。" + df["content"]).str.strip()
    df["stock_code"] = symbol
    keep = ["stock_code", "published_at", "title", "text", "source", "url"]
    df = df[keep].dropna(subset=["text"])
    df = df[df["text"].str.len() > 0]
    return df.drop_duplicates(subset=["stock_code", "published_at", "title"]).reset_index(drop=True)


def assign_anchor(published: pd.Series) -> pd.Series:
    """Map published_at to the legacy single anchor (15:00) at or after it.

    Text published after 15:00 rolls to the next trading day; we only use the
    calendar here and leave weekend/holiday skipping to the trade-date join.
    """
    ts = pd.to_datetime(published, errors="coerce")
    anchor = ts.dt.normalize() + pd.Timedelta(hours=ANCHOR_HOUR)
    after_close = ts > anchor
    anchor = anchor.where(~after_close, anchor + pd.Timedelta(days=1))
    return anchor


def assign_dual_anchors(published: pd.Series) -> pd.DataFrame:
    """Map published_at to the next 11:30 or 15:00 anchor.

    ``published <= 11:30`` joins that morning anchor, ``11:30 < published <=
    15:00`` joins the afternoon anchor, and later text rolls to the next
    calendar day's morning anchor.  Weekend/holiday dates are left to the
    downstream trade-date join, exactly as in the legacy single-anchor path.
    """
    ts = pd.to_datetime(published, errors="coerce")
    day = ts.dt.normalize()
    morning = day + pd.Timedelta(hours=AM_ANCHOR[0], minutes=AM_ANCHOR[1])
    afternoon = day + pd.Timedelta(hours=PM_ANCHOR[0], minutes=PM_ANCHOR[1])
    anchor = morning.where(ts <= morning, afternoon)
    after_close = ts > afternoon
    anchor = anchor.where(~after_close, morning + pd.Timedelta(days=1))
    slot = np.where(anchor == afternoon, "pm", "am")
    slot = pd.Series(slot, index=ts.index, dtype="object")
    slot[ts.isna()] = pd.NA
    return pd.DataFrame({"anchor": anchor, "anchor_slot": slot})


# ------------------------------------------------------------------ builder
def build(symbols: List[str], start: str, end: str, model_dir: Path,
          out: Path, device: Optional[str] = None, max_pages: int = 5,
          corpus: Optional[pd.DataFrame] = None,
          dual_anchor: bool = False) -> dict:
    scorer = FinbertScorer(model_dir, device=device)
    if corpus is not None:
        texts = corpus.copy()
        if symbols:
            texts = texts[texts["stock_code"].isin(symbols)]
    else:
        frames = []
        for sym in symbols:
            try:
                frames.append(fetch_news(sym, max_pages=max_pages))
            except Exception as error:  # a source failure must not abort the run
                print(f"[warn] {sym}: news fetch failed: {error}")
        if not frames:
            raise SystemExit("no news retrieved")
        texts = pd.concat(frames, ignore_index=True)
    texts = texts[(pd.to_datetime(texts["published_at"], errors="coerce") >= pd.Timestamp(start))
                  & (pd.to_datetime(texts["published_at"], errors="coerce") <= pd.Timestamp(end))]
    texts = texts.dropna(subset=["text"]).drop_duplicates(subset=["stock_code", "published_at", "text"])
    if texts.empty:
        raise SystemExit("no texts in the requested window")
    scores = scorer.score(texts["text"].tolist())
    texts["p_pos"] = [s["p_pos"] for s in scores]
    texts["p_neu"] = [s["p_neu"] for s in scores]
    texts["p_neg"] = [s["p_neg"] for s in scores]
    texts["s_k"] = texts["p_pos"] - texts["p_neg"]

    if dual_anchor:
        anchors = assign_dual_anchors(texts["published_at"])
        texts["anchor"] = anchors["anchor"]
        texts["anchor_slot"] = anchors["anchor_slot"]
    else:
        texts["anchor"] = assign_anchor(texts["published_at"])
    # layer 2: per stock per anchor
    per_stock = (texts.groupby(["stock_code", "anchor"], as_index=False)
                 .agg(S=("s_k", "mean"), n_news=("s_k", "size"),
                      disagreement=("s_k", "std"),
                      title=("title", lambda v: "；".join(str(x) for x in v.iloc[:5])))
                 .fillna({"disagreement": 0.0, "title": ""}))
    # layer 3: cross-section
    cross = (per_stock.groupby("anchor").agg(
        s_mean=("S", "mean"), s_std=("S", "std"), s_p10=("S", lambda v: v.quantile(0.1)),
        s_p50=("S", "median"), s_p90=("S", lambda v: v.quantile(0.9)),
        n_stocks=("S", "size"), n_news=("n_news", "sum")).reset_index())
    cross["anchor_date"] = pd.to_datetime(cross["anchor"]).dt.strftime("%Y-%m-%d")
    cross["anchor_slot"] = pd.to_datetime(cross["anchor"]).dt.strftime("%H:%M").map(
        {"11:30": "am", "15:00": "pm"})
    cross["available_at"] = cross["anchor"].astype(str)
    cross["source"] = "+".join(sorted(texts["source"].unique())) + "+finbert-tone-chinese"
    cross["source_version"] = "finbert-tone-chinese@hf-mirror"
    cross["group"] = "sentiment"
    cross["mask"] = 1
    # source quality is 1 when the text source responded; disagreement is kept
    # as its own feature (s_std), not folded into quality.
    cross["quality"] = 1.0

    out.parent.mkdir(parents=True, exist_ok=True)
    cross.to_parquet(out, index=False)
    # side tables follow the --out stem (sentiment_guba.parquet ->
    # sentiment_guba_per_stock.parquet / sentiment_guba_texts_scored.parquet)
    # so a run on a subset corpus never overwrites the full-text tables.
    suffix = "" if out.stem == "sentiment" else out.stem.removeprefix("sentiment")
    per_stock.to_parquet(out.with_name(f"sentiment{suffix}_per_stock.parquet"), index=False)
    texts.to_parquet(out.with_name(f"sentiment{suffix}_texts_scored.parquet"), index=False)
    summary = {
        "n_texts": int(len(texts)), "n_stocks": int(texts["stock_code"].nunique()),
        "n_anchors": int(cross["anchor"].nunique()),
        "dual_anchor": bool(dual_anchor),
        "anchors": cross[["anchor_date", "anchor_slot", "s_mean", "s_std", "s_p10", "s_p90", "n_news"]]
                      .to_dict(orient="records"),
        "out": str(out),
    }
    (out.with_name(f"sentiment{suffix}_summary.json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbols", default="300368", help="comma separated stock codes")
    ap.add_argument("--start", default="2026-01-01")
    ap.add_argument("--end", default="2026-12-31")
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR_DEFAULT)
    ap.add_argument("--out", type=Path, default=CONTEXT_DIR / "sentiment.parquet")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-pages", type=int, default=5, help="news pages per stock (100/page)")
    ap.add_argument("--corpus", type=Path, default=None,
                    help="use an existing text corpus parquet instead of fetching news")
    ap.add_argument("--dual-anchor", action="store_true",
                    help="use morning 11:30 and afternoon 15:00 anchors instead of the legacy 15:00 anchor")
    args = ap.parse_args()
    corpus = pd.read_parquet(args.corpus) if args.corpus else None
    summary = build([s.strip() for s in args.symbols.split(",") if s.strip()],
                    args.start, args.end, args.model_dir, args.out, args.device,
                    max_pages=args.max_pages, corpus=corpus,
                    dual_anchor=args.dual_anchor)
    print(json.dumps({k: v for k, v in summary.items() if k != "anchors"},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
