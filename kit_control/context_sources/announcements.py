#!/usr/bin/env python
"""Exchange announcement text source (historical backfill).

Why announcements
------------------
The Eastmoney *news search* endpoint only indexes roughly the last six months,
so per-stock news cannot be recovered for 2017-2025.  The Eastmoney *notice*
feed (``np-anotice-stock``) is a real archive instead: it paginates back to the
listing date (probed 2012 for 300368, 2327 records), is timestamped per record
and covers every A-share.  Announcements are the only text source that is both
dense and historically complete for the whole backtest range.

PIT semantics
-------------
The notice list only carries ``notice_date`` (date only), but the notice
content endpoint carries ``eitime`` with the actual publication timestamp.  We
use ``eitime`` as ``published_at`` whenever available, so the dual-anchor rule
can place a filing into the correct AM/PM close or roll it to the next session.
If an old archive item no longer exposes ``eitime``, we fall back to
``notice_date 23:59:59`` (never 15:00), which conservatively rolls it forward.

Output schema matches ``text_sources.COLUMNS`` so the frame can be appended to
``data/context/texts/corpus.parquet`` and re-scored by FinBERT unchanged.

Run::

  python -m kit_control.context_sources.announcements --codes 300368,600519 \\
      --start 2017-01-01 --append
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kit_control.paths import CONTEXT_DIR, DATA_DIR  # noqa: E402

ENDPOINT = "https://np-anotice-stock.eastmoney.com/api/security/ann"
CONTENT_ENDPOINT = "https://np-cnotice-stock.eastmoney.com/api/content/ann"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0",
    "Referer": "https://data.eastmoney.com/",
}
COLUMNS = ["stock_code", "published_at", "title", "text", "source", "url"]


def bare_code(code: str) -> str:
    """``300368.SZ`` -> ``300368`` (the notice API wants the 6-digit code)."""
    return str(code).split(".")[0].zfill(6)


def fetch_eitime(art_code: str, timeout: float = 20.0) -> str:
    """Actual publication time from the notice content endpoint (``eitime``)."""
    import httpx
    if not art_code:
        return ""
    try:
        r = httpx.get(CONTENT_ENDPOINT,
                      params={"art_code": art_code, "client_source": "web", "page_index": 1},
                      headers=HEADERS, timeout=timeout)
        r.raise_for_status()
        return str((r.json().get("data") or {}).get("eitime") or "")
    except Exception:
        return ""


def fetch_announcements(code: str, start: str = "2017-01-01", end: Optional[str] = None,
                        max_pages: int = 80, page_size: int = 100,
                        timeout: float = 20.0, with_eitime: bool = True) -> pd.DataFrame:
    """All announcements of one stock in ``[start, end]``, headline only.

    The API sorts newest first, so we page until a record is older than
    ``start`` (or the archive is exhausted).
    """
    import httpx
    sym = bare_code(code)
    rows: List[dict] = []
    for page in range(1, max_pages + 1):
        try:
            r = httpx.get(ENDPOINT, params={"sr": "-1", "page_size": page_size, "page_index": page,
                                           "stock_list": sym, "ann_type": "A"},
                          headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            payload = r.json()
        except Exception as error:  # a network hiccup must not abort the batch
            print(f"[warn] {sym} page {page}: {error}", flush=True)
            break
        items = (payload.get("data") or {}).get("list") or []
        if not items:
            break
        stop = False
        for it in items:
            day = str(it.get("notice_date") or it.get("display_time") or "")[:10]
            if not day:
                continue
            if day < start:
                stop = True
                continue
            if end and day > end:
                continue
            title = str(it.get("title") or it.get("title_ch") or "").strip()
            art = str(it.get("art_code") or "")
            if not title:
                continue
            published = ""
            if with_eitime and art:
                published = fetch_eitime(art, timeout=timeout)
            if not published:
                published = f"{day} 23:59:59"
            rows.append({
                "stock_code": sym,
                "published_at": published,
                "title": title,
                "text": title,                      # headline only (body is a PDF)
                "source": "eastmoney_announcement",
                "url": f"https://data.eastmoney.com/notices/detail/{sym}/{art}.html",
            })
        if stop:
            break
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    return (pd.DataFrame(rows)[COLUMNS]
            .drop_duplicates(subset=["stock_code", "url"])
            .reset_index(drop=True))


def universe_codes(data_root: Path, limit: Optional[int] = None) -> List[str]:
    """The traded universe (from ``instruments.json``), suffix stripped."""
    path = data_root / "instruments.json"
    codes = [bare_code(c) for c in json.loads(path.read_text(encoding="utf-8"))]
    return codes[:limit] if limit else codes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--codes", default=None, help="comma separated codes (default: whole universe)")
    ap.add_argument("--data-root", type=Path, default=DATA_DIR)
    ap.add_argument("--start", default="2017-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--limit", type=int, default=None, help="cap number of stocks")
    ap.add_argument("--no-eitime", action="store_true",
                    help="skip detail endpoint and use conservative notice-date fallback")
    ap.add_argument("--corpus", type=Path, default=CONTEXT_DIR / "texts" / "corpus.parquet")
    ap.add_argument("--append", action="store_true", help="append to the corpus parquet")
    ap.add_argument("--out", type=Path, default=None, help="write the fetched frame here")
    args = ap.parse_args()

    codes: Iterable[str] = ([c.strip() for c in args.codes.split(",") if c.strip()]
                           if args.codes else universe_codes(args.data_root, args.limit))
    frames = []
    for i, code in enumerate(codes, 1):
        df = fetch_announcements(code, start=args.start, end=args.end,
                                 with_eitime=not args.no_eitime)
        frames.append(df)
        print(f"[{i}/{len(list(codes)) if not isinstance(codes, list) else len(codes)}] {code}: {len(df)} announcements",
              flush=True)
    merged = pd.concat([f for f in frames if len(f)], ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    print(f"total {len(merged)} announcements, {merged['stock_code'].nunique() if len(merged) else 0} stocks")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(args.out, index=False)
    if args.append and len(merged):
        from kit_control.context_sources.text_sources import append_corpus
        stats = append_corpus([merged], args.corpus)
        print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
