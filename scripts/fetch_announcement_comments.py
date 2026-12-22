#!/usr/bin/env python
"""Collect Eastmoney announcement comment texts via an exported cookie file.

Use a normal browser on your own machine to log in, export cookies for
.eastmoney.com in Netscape ``cookies.txt`` format, then pass the file here.
No password, SMS code, or captcha answer is required or stored by this script.

Output columns match ``kit_control.context_sources.text_sources.COLUMNS``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from http.cookiejar import MozillaCookieJar
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from kit_control.paths import CONTEXT_DIR, DATA_DIR  # noqa: E402
from kit_control.context_sources.text_sources import append_corpus  # noqa: E402

ANNOUNCEMENT_API = "https://np-anotice-stock.eastmoney.com/api/security/ann"
BRIEF_API = "https://gbapi.eastmoney.com/abstract/api/PostShort/ArticleBriefInfo"
REPLY_API = "https://gbapi.eastmoney.com/reply/JSONP/WebArticleNewReplyList"
COMMENT_HASH = "_519d77b29be442f8"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/142.0",
    "Referer": "https://data.eastmoney.com/",
}


def load_cookie_header(path: Path) -> str:
    jar = MozillaCookieJar(str(path))
    jar.load(ignore_discard=True, ignore_expires=True)
    pairs = []
    for cookie in jar:
        if "eastmoney.com" in (cookie.domain or ""):
            pairs.append(f"{cookie.name}={cookie.value}")
    if not pairs:
        raise SystemExit(f"no eastmoney.com cookies found in {path}")
    return "; ".join(pairs)


def api_h(cookie_header: str) -> str:
    values = dict(p.split("=", 1) for p in cookie_header.split("; ") if "=" in p)
    raw = f"ctoken={values.get('ct', '')}utoken={values.get('ut', '')}{COMMENT_HASH}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def parse_jsonp(text: str) -> dict:
    start, end = text.find("("), text.rfind(")")
    if start < 0 or end <= start:
        return {}
    return json.loads(text[start + 1:end])


def fetch_announcements(session: requests.Session, code: str,
                        start: str, end: str, page_size: int = 100) -> List[dict]:
    rows: List[dict] = []
    page = 1
    while True:
        params = {
            "sr": "-1", "page_size": str(page_size), "page_index": str(page),
            "ann_type": "A", "client_source": "web", "f_node": "0", "s_node": "0",
            "stock_list": code,
        }
        if start:
            params["begin_time"] = start
        if end:
            params["end_time"] = end
        response = session.get(ANNOUNCEMENT_API, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json().get("data") or {}
        items = payload.get("list") or []
        if not items:
            break
        rows.extend(items)
        total = int(payload.get("total_hits") or len(rows))
        if len(rows) >= total:
            break
        page += 1
    return rows


def fetch_comment_metadata(session: requests.Session, h: str,
                           art_code: str) -> Optional[dict]:
    params = {"callback": "jQuery1", "plat": "Web", "version": "300",
              "product": "guba", "h": h, "postid": art_code, "type": 3}
    response = session.get(BRIEF_API, params=params, timeout=30)
    rows = parse_jsonp(response.text).get("re") or []
    return rows[0] if rows else None


def iter_replies(session: requests.Session, h: str, art_code: str,
                 max_pages: int) -> Iterable[dict]:
    for page in range(1, max_pages + 1):
        params = {"callback": "jQuery1", "plat": "Web", "version": "300",
                  "product": "guba", "h": h, "postid": art_code,
                  "sort": 1, "sorttype": 1, "p": page, "ps": 5,
                  "type": 3, "needHide": "true"}
        response = session.get(REPLY_API, params=params, timeout=30)
        payload = parse_jsonp(response.text)
        if int(payload.get("rc") or 0) != 1:
            break
        rows = payload.get("re") or []
        if not rows:
            break
        seen: set = set()
        for row in rows:
            rid = row.get("reply_id")
            if rid in seen:
                continue
            seen.add(rid)
            yield row
            for child in row.get("child_replys") or []:
                child_rid = child.get("reply_id")
                if child_rid not in seen:
                    seen.add(child_rid)
                    yield child
        if len(rows) < 5:
            break


def clean_text(value: str) -> str:
    value = re.sub(r"\[at=(.*?)\](.*?)\[/at\]", r"\2", str(value or ""))
    return re.sub(r"[\s\u3000]+", " ", value).strip()


def collect(session: requests.Session, codes: List[str], start: str, end: str,
            max_pages: int, delay: float, verbose: bool = True):
    h = api_h(session.headers.get("Cookie", ""))
    rows = []
    for stock_no, code in enumerate(codes, 1):
        try:
            announcements = fetch_announcements(session, code, start, end)
        except Exception as error:
            if verbose:
                print(f"[warn] {code}: announcement list failed: {error}", flush=True)
            continue
        with_comments = 0
        for item in announcements:
            art_code = str(item.get("art_code") or "")
            date = str(item.get("notice_date") or "")[:10]
            title = clean_text(item.get("title") or "")
            if not art_code or not date:
                continue
            try:
                meta = fetch_comment_metadata(session, h, art_code)
            except Exception:
                meta = None
            if not meta or int(meta.get("post_comment_count") or 0) <= 0:
                continue
            with_comments += 1
            for reply in iter_replies(session, h, art_code, max_pages):
                text = clean_text(reply.get("reply_text") or "")
                if len(text) < 2:
                    continue
                published = str(reply.get("reply_publish_time") or
                                reply.get("reply_time") or f"{date} 23:59:00")
                user = (reply.get("reply_user") or {}).get("user_nickname", "")
                rows.append({
                    "stock_code": code,
                    "published_at": published[:19],
                    "title": title,
                    "text": f"{text}。公告：{title}" if title else text,
                    "source": "eastmoney_announcement_comment",
                    "url": f"https://data.eastmoney.com/notices/detail/{code}/{art_code}.html",
                    "announcement_code": art_code,
                    "reply_id": str(reply.get("reply_id") or ""),
                    "user": clean_text(user),
                })
            if delay:
                time.sleep(delay)
        if verbose:
            print(f"[{stock_no}/{len(codes)}] {code}: {len(announcements)} announcements, "
                  f"{with_comments} with comments, {len(rows)} comment rows total", flush=True)
    columns = ["stock_code", "published_at", "title", "text", "source", "url",
               "announcement_code", "reply_id", "user"]
    import pandas as pd
    return pd.DataFrame(rows, columns=columns)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cookies", type=Path, required=True,
                    help="Netscape cookies.txt exported after logging in")
    ap.add_argument("--codes", default=None, help="comma separated codes (default: universe)")
    ap.add_argument("--data-root", type=Path, default=DATA_DIR)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--max-pages", type=int, default=20)
    ap.add_argument("--delay", type=float, default=0.15)
    ap.add_argument("--corpus", type=Path,
                    default=CONTEXT_DIR / "texts" / "corpus.parquet")
    ap.add_argument("--out", type=Path,
                    default=CONTEXT_DIR / "texts" / "announcement_comments.parquet")
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()

    if args.codes:
        codes = [c.strip() for c in args.codes.split(",") if c.strip()]
    else:
        codes = [str(c).split(".")[0].zfill(6)
                 for c in json.loads((args.data_root / "instruments.json").read_text(encoding="utf-8"))]
    if args.limit:
        codes = codes[:args.limit]

    session = requests.Session()
    session.headers.update(HEADERS)
    session.headers["Cookie"] = load_cookie_header(args.cookies)
    print(f"cookie header: {len(session.headers['Cookie'])} chars")

    df = collect(session, codes, args.start, args.end or "",
                 args.max_pages, args.delay)
    print(f"total {len(df)} comments from {df['stock_code'].nunique() if len(df) else 0} stocks")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    if args.append and len(df):
        print(json.dumps(append_corpus([df], args.corpus), ensure_ascii=False))


if __name__ == "__main__":
    main()
