#!/usr/bin/env python
"""Text sources for sentiment, normalised to one schema.

Every source returns the same columns::

    stock_code | published_at | title | text | source | url

Collected text is appended to an append-only corpus
(``data/context/texts/corpus.parquet``) de-duplicated by content hash, so a
source that only exposes recent items (guba, search, news) still accumulates
history over time instead of being lost on the next run.

Sources
-------
news      Eastmoney per-stock news (paginated; ~6 months of history)
research  Eastmoney analyst research reports (back to ~2017)
notice    Exchange announcements from the Eastmoney notice feed (by date)
guba      Eastmoney forum posts (paginated hot list; history back to ~2022)
search    Bocha web search (needs BOCHA_API_KEY; current results only)
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

if __package__ in (None, ""):  # run as a script: put the repo root on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kit_control.paths import (ADAPTER_CKPT, CKPT_DIR, CONTEXT_DIR, DATA_DIR,
                               MAIN_CKPT, RESULTS_DIR, RUNTIME, ensure_kit_importable)
ensure_kit_importable()

COLUMNS = ["stock_code", "published_at", "title", "text", "source", "url"]


def _frame(rows: List[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.DataFrame(rows)
    for col in COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[COLUMNS]


def _strip_em(text: str) -> str:
    import re
    return re.sub(r"</?em>", "", str(text or "")).replace("\u3000", " ").strip()


# ------------------------------------------------------------------ sources
def fetch_news(symbol: str, max_pages: int = 5, page_size: int = 100,
               timeout: float = 20.0) -> pd.DataFrame:
    """Eastmoney per-stock news, paginated (the akshare wrapper is capped at 10)."""
    import httpx
    url = "https://search-api-web.eastmoney.com/search/jsonp"
    rows = []
    for page in range(1, max_pages + 1):
        inner = {
            "uid": "", "keyword": symbol, "type": ["cmsArticleWebOld"],
            "client": "web", "clientType": "web", "clientVersion": "curr",
            "param": {"cmsArticleWebOld": {
                "searchScope": "default", "sort": "default", "pageIndex": page,
                "pageSize": page_size, "preTag": "<em>", "postTag": "</em>"}},
        }
        r = httpx.get(url, params={"cb": "jQuery1", "param": json.dumps(inner, ensure_ascii=False), "_": "1"},
                      headers={"user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/142.0",
                               "referer": f"https://so.eastmoney.com/news/s?keyword={symbol}"},
                      timeout=timeout)
        r.raise_for_status()
        text = r.text
        payload = json.loads(text[text.find("(") + 1:text.rfind(")")])
        items = (payload.get("result") or {}).get("cmsArticleWebOld") or []
        if not items:
            break
        rows.extend(items)
    out = []
    for it in rows:
        title, content = _strip_em(it.get("title")), _strip_em(it.get("content"))
        out.append({"stock_code": symbol, "published_at": str(it.get("date") or "")[:19],
                    "title": title, "text": f"{title}。{content}".strip(),
                    "source": "eastmoney_news",
                    "url": f"http://finance.eastmoney.com/a/{it.get('code')}.html"})
    return _frame(out)


def fetch_research_reports(symbol: str) -> pd.DataFrame:
    """Analyst research reports (title + rating + institution)."""
    import akshare as ak
    df = ak.stock_research_report_em(symbol=symbol)
    out = []
    for _, r in df.iterrows():
        title = _strip_em(r.get("报告名称"))
        inst = _strip_em(r.get("机构"))
        rating = _strip_em(r.get("东财评级"))
        out.append({"stock_code": symbol, "published_at": str(r.get("日期") or "")[:10] + " 23:59:00",
                    "title": title,
                    "text": f"{title}。机构：{inst}。评级：{rating}。",
                    "source": "eastmoney_research",
                    "url": str(r.get("报告PDF链接") or "")})
    return _frame(out)


def fetch_notices(start: str, end: str, codes: Optional[set] = None) -> pd.DataFrame:
    """Market-wide announcements by date (headline only, no body)."""
    import akshare as ak
    out = []
    for day in pd.date_range(start, end, freq="B"):
        try:
            df = ak.stock_notice_report(symbol="全部", date=day.strftime("%Y%m%d"))
        except Exception:
            continue
        if df is None or df.empty:
            continue
        for _, r in df.iterrows():
            code = str(r.get("代码") or "")
            if codes is not None and code not in codes:
                continue
            title = _strip_em(r.get("公告标题"))
            out.append({"stock_code": code, "published_at": f"{day:%Y-%m-%d} 23:59:00",
                        "title": title, "text": title,
                        "source": "eastmoney_notice",
                        "url": str(r.get("网址") or "")})
    return _frame(out)


def _clean_post(text: str) -> str:
    """Strip HTML tags / entities from a forum post body."""
    import html
    text = re.sub(r"<[^>]*>", " ", str(text or ""))
    text = html.unescape(text)
    return re.sub(r"[\s\u3000]+", " ", text).strip()


GUBA_HOT_API = "https://gbcdn.dfcfw.com/gbapi/webarticlelist_api_Hot_Articlelist.js"
GUBA_POST_URL = "https://guba.eastmoney.com/news,{code},{post_id}.html"
_POST_CONTENT = re.compile(r'"post_content":"(.*?)","post_content_text"', re.S)


def fetch_guba_page(symbol: str, page: int = 1, page_size: int = 50,
                    timeout: float = 20.0) -> dict:
    """One page of the Eastmoney forum hot list for ``symbol``.

    Returns ``{"posts": [...raw post dicts...], "count": total}``.  The hot list
    is sorted by views and paginates back to ~2022 for liquid names.
    """
    import httpx
    r = httpx.get(GUBA_HOT_API, params={"ps": page_size, "p": page, "code": symbol,
                                       "callback": "cb"},
                  headers={"user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/142.0",
                           "referer": f"https://guba.eastmoney.com/list,{symbol}.html"},
                  timeout=timeout, follow_redirects=True)
    r.raise_for_status()
    text = r.text
    start, end = text.find("("), text.rfind(")")
    if start < 0 or end <= start:
        return {"posts": [], "count": 0}
    payload = json.loads(text[start + 1:end])
    posts = [p for p in (payload.get("re") or []) if isinstance(p, dict)]
    return {"posts": posts, "count": int(payload.get("count") or 0)}


def fetch_guba_post_content(symbol: str, post_id: str, timeout: float = 20.0) -> str:
    """Body of one post, read from the post page's embedded JSON."""
    import httpx
    r = httpx.get(GUBA_POST_URL.format(code=symbol, post_id=post_id),
                  headers={"user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/142.0"},
                  timeout=timeout, follow_redirects=True)
    if r.status_code != 200:
        return ""
    m = _POST_CONTENT.search(r.text)
    if not m:
        return ""
    try:
        raw = json.loads(f'"{m.group(1)}"')   # unescape the JSON string literal
    except json.JSONDecodeError:
        raw = m.group(1)
    return _clean_post(raw)


def fetch_guba(symbol: str, start: str = "2017-01-01", end: Optional[str] = None,
               max_pages: int = 400, page_size: int = 50,
               with_content: bool = False, content_delay: float = 0.5,
               page_delay: float = 0.2, timeout: float = 20.0,
               verbose: bool = True) -> pd.DataFrame:
    """Eastmoney forum posts of one stock in ``[start, end]``.

    * real publish time is preserved, so the PIT anchor rule in
      ``sentiment.assign_anchor`` (legacy 15:00) or
      ``sentiment.assign_dual_anchors`` (11:30/15:00) applies unchanged.
    * Only posts from the stock's own board (``stockbar_code == symbol``) are
      kept: the hot list also mixes in other boards' posts and 财富号 articles.
    * Titles come with the list; bodies need one request per post and the post
      pages are captcha-gated ("身份核实") when hit repeatedly, so
      ``with_content`` is off by default.
    """
    rows: List[dict] = []
    seen: set = set()
    total = None
    for page in range(1, max_pages + 1):
        try:
            payload = fetch_guba_page(symbol, page, page_size, timeout=timeout)
        except Exception as error:  # a network hiccup must not abort the batch
            if verbose:
                print(f"[warn] {symbol} page {page}: {error}", flush=True)
            break
        posts = payload["posts"]
        if total is None:
            total = payload["count"]
        if not posts:
            break
        oldest = None
        for post in posts:
            day = str(post.get("post_publish_time") or "")[:10]
            if not day:
                continue
            oldest = day if oldest is None or day < oldest else oldest
            if day < start or (end and day > end):
                continue
            if str(post.get("stockbar_code") or "") != symbol:
                continue
            pid = str(post.get("post_id") or "")
            if not pid or pid in seen:
                continue
            seen.add(pid)
            title = _clean_post(post.get("post_title"))
            content = (fetch_guba_post_content(symbol, pid, timeout=timeout)
                       if with_content else "")
            if with_content:
                time.sleep(content_delay)
            if not title and not content:
                continue
            rows.append({
                "stock_code": symbol,
                "published_at": str(post.get("post_publish_time"))[:19],
                "title": title,
                "text": f"{title}。{content}".strip("。") if content else title,
                "source": "eastmoney_guba",
                "url": GUBA_POST_URL.format(code=symbol, post_id=pid),
            })
        if verbose and page % 20 == 0:
            print(f"  {symbol} page {page}: kept {len(rows)}, oldest {oldest}", flush=True)
        if oldest and oldest < start:
            break
        time.sleep(page_delay)
    return _frame(rows)


def fetch_search(symbol: str, name: str = "", limit: int = 20,
                 api_key: Optional[str] = None) -> pd.DataFrame:
    """Bocha web search results (current results only)."""
    import os
    import httpx
    key = (api_key or os.getenv("BOCHA_API_KEY", "")).strip()
    if not key:
        return _frame([])
    subject = f"{name} {symbol}" if name and name != symbol else symbol
    r = httpx.post("https://api.bocha.cn/v1/web-search",
                   headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                   json={"query": f"{subject} 最新 研报 催化", "count": max(1, min(limit, 50)),
                         "freshness": "noLimit", "summary": True},
                   timeout=30)
    if r.status_code != 200:
        return _frame([])
    pages = ((r.json().get("data") or {}).get("webPages") or {}).get("value") or []
    out = []
    for item in pages:
        title = _strip_em(item.get("name"))
        summary = _strip_em(item.get("summary") or item.get("snippet"))
        out.append({"stock_code": symbol, "published_at": str(item.get("datePublished") or "")[:19],
                    "title": title, "text": f"{title}。{summary}",
                    "source": "bocha_search", "url": str(item.get("url") or "")})
    return _frame(out)


# ------------------------------------------------------------------ corpus
def append_corpus(frames: List[pd.DataFrame], corpus: Path) -> dict:
    """Append new texts to an append-only corpus, de-duplicated by content hash."""
    frames = [f for f in frames if f is not None and len(f)]
    if not frames:
        return {"added": 0, "total": 0}
    new = pd.concat(frames, ignore_index=True)
    new["text"] = new["text"].astype(str).str.strip()
    new = new[new["text"].str.len() > 0]
    new["content_hash"] = new["text"].map(lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest())
    corpus.parent.mkdir(parents=True, exist_ok=True)
    if corpus.exists():
        old = pd.read_parquet(corpus)
        merged = pd.concat([old, new], ignore_index=True)
    else:
        old, merged = None, new
    merged = merged.drop_duplicates(subset=["content_hash"], keep="first")
    added = len(merged) - (len(old) if old is not None else 0)
    merged.to_parquet(corpus, index=False)
    return {"added": int(added), "total": int(len(merged))}


def universe_codes(data_root: Path, limit: Optional[int] = None) -> List[str]:
    """The traded universe (from ``instruments.json``), suffix stripped."""
    codes = [str(c).split(".")[0].zfill(6)
             for c in json.loads((data_root / "instruments.json").read_text(encoding="utf-8"))]
    return codes[:limit] if limit else codes


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="guba", choices=["guba"])
    ap.add_argument("--codes", default=None, help="comma separated codes (default: whole universe)")
    ap.add_argument("--data-root", type=Path, default=DATA_DIR)
    ap.add_argument("--limit", type=int, default=None, help="cap number of stocks")
    ap.add_argument("--start", default="2017-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--max-pages", type=int, default=400)
    ap.add_argument("--with-content", action="store_true",
                    help="also fetch each post body (one request per post, captcha-gated)")
    ap.add_argument("--corpus", type=Path, default=CONTEXT_DIR / "texts" / "corpus.parquet")
    ap.add_argument("--append", action="store_true", help="append to the corpus parquet")
    ap.add_argument("--out", type=Path, default=None, help="write the fetched frame here")
    args = ap.parse_args()

    codes: List[str] = ([c.strip() for c in args.codes.split(",") if c.strip()]
                        if args.codes else universe_codes(args.data_root, args.limit))
    frames = []
    for i, code in enumerate(codes, 1):
        df = fetch_guba(code, start=args.start, end=args.end,
                        max_pages=args.max_pages, with_content=args.with_content)
        frames.append(df)
        print(f"[{i}/{len(codes)}] {code}: {len(df)} posts", flush=True)
    merged = (pd.concat([f for f in frames if len(f)], ignore_index=True)
              if frames else pd.DataFrame(columns=COLUMNS))
    print(f"total {len(merged)} posts, {merged['stock_code'].nunique() if len(merged) else 0} stocks")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(args.out, index=False)
    if args.append and len(merged):
        print(json.dumps(append_corpus([merged], args.corpus), ensure_ascii=False))


if __name__ == "__main__":
    main()

