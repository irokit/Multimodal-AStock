"""Eastmoney A-share announcement adapter and idempotent local store."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx
from fastapi import HTTPException
from bs4 import BeautifulSoup
from pypdf import PdfReader
from pypdf.errors import PdfReadError


@dataclass
class RawIntelItem:
    stock_code: str
    source: str
    title: str
    raw_content: str
    clean_content: str
    url: str
    published_at: str
    author: str = ""
    heat_score: int = 0


def normalize_stock_code(value: str) -> str:
    code = re.sub(r"(?:\.SH|\.SZ)$", "", value.strip().upper())
    code = re.sub(r"^(?:SH|SZ)", "", code)
    if not re.fullmatch(r"\d{6}", code):
        raise HTTPException(status_code=422, detail="请输入 6 位 A 股股票代码")
    return code


def clean_text(value: str) -> str:
    text = re.sub(r"<[^>]*>", " ", value or "")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    lines = [line for line in lines if not re.fullmatch(r"\d{1,3}", line)]
    text = re.sub(r"[\s\u3000]+", " ", " ".join(lines)).strip()
    boilerplate = (
        r"本公司董事会及全体董事保证本公告内容不存在任何虚假记载、误导性陈述或者\s*重\s*大遗漏，?"
        r"并对其内容的真实性、准确性和完整性承担法律责任。?",
        r"本公司及董事会全体成员保证信息披露内容的真实、准确和完整，?"
        r"没有虚假记载、误导性陈述或者重大遗漏。?",
        r"[（(](?:文章来源|信息来源)[:：]?[^）)]*[）)]",
        r"免责声明[:：]?.*?(?:。|$)",
        r"点击查看原文.*?(?:。|$)",
        r"本文内容仅供参考，?不构成投资建议。?",
    )
    for pattern in boilerplate:
        text = re.sub(pattern, " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"(?<=[。！？])\s*", "\n", text).strip()


class EastmoneyAnnouncementAdapter:
    endpoint = "https://np-anotice-stock.eastmoney.com/api/security/ann"
    pdf_template = "https://pdf.dfcfw.com/pdf/H2_{article_code}_1.pdf"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
        "Referer": "https://data.eastmoney.com/",
    }

    def fetch(self, stock_code: str, limit: int = 20) -> list[RawIntelItem]:
        code = normalize_stock_code(stock_code)
        response = httpx.get(
            self.endpoint,
            params={
                "sr": "-1",
                "page_size": min(max(limit * 2, 1), 50),
                "page_index": 1,
                "stock_list": code,
                "ann_type": "A",
            },
            headers=self.headers,
            timeout=15,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("success") != 1:
            raise RuntimeError("东方财富公告接口暂时不可用")

        items = []
        with httpx.Client(headers=self.headers, timeout=15, follow_redirects=True) as client:
            for item in payload.get("data", {}).get("list", []):
                title = str(item.get("title") or item.get("title_ch") or "").strip()
                article_code = str(item.get("art_code") or "")
                if not title or not article_code:
                    continue

                try:
                    pdf_response = client.get(self.pdf_template.format(article_code=article_code))
                    pdf_response.raise_for_status()
                    if "application/pdf" not in pdf_response.headers.get("content-type", ""):
                        continue
                    reader = PdfReader(io.BytesIO(pdf_response.content))
                    raw_content = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
                except (httpx.HTTPError, PdfReadError, ValueError):
                    continue
                if not raw_content:
                    continue

                published_at = str(item.get("display_time") or item.get("notice_date") or "")
                published_at = published_at.replace("T", " ")
                published_at = re.sub(r"([:.])\d{1,6}$", "", published_at)[:16]
                items.append(RawIntelItem(
                    stock_code=code,
                    source="eastmoney_announcement",
                    title=clean_text(title),
                    raw_content=raw_content,
                    clean_content=clean_text(raw_content),
                    url=f"https://data.eastmoney.com/notices/detail/{code}/{article_code}.html",
                    published_at=published_at,
                ))
                if len(items) >= limit:
                    break
        return items


class EastmoneyGubaAdapter:
    board_url = "https://guba.eastmoney.com/list,{stock_code}.html"
    post_url = "https://guba.eastmoney.com/news,{stock_code},{post_id}.html"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
        "Referer": "https://guba.eastmoney.com/",
    }

    @staticmethod
    def _post_content(stock_code: str, post: dict) -> RawIntelItem | None:
        post_id = str(post.get("post_id") or "")
        url = EastmoneyGubaAdapter.post_url.format(stock_code=stock_code, post_id=post_id)
        response = httpx.get(
            url,
            headers={**EastmoneyGubaAdapter.headers, "Referer": EastmoneyGubaAdapter.board_url.format(stock_code=stock_code)},
            timeout=15,
            follow_redirects=True,
        )
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        body = soup.select_one("#zw_body")
        if body is None:
            return None
        footer = body.select_one("#zw_footer")
        if footer:
            footer.decompose()
        raw_content = str(body).strip()
        clean_content = clean_text(body.get_text("\n", strip=True))
        title = clean_text(str(post.get("post_title") or ""))
        if not title or not clean_content:
            return None
        return RawIntelItem(
            stock_code=stock_code,
            source="eastmoney_guba",
            title=title,
            raw_content=raw_content,
            clean_content=clean_content,
            url=url,
            published_at=str(post.get("post_publish_time") or post.get("post_display_time") or "")[:16],
            author=clean_text(str(post.get("user_nickname") or "")),
            heat_score=int(post.get("post_click_count") or 0)
            + 20 * int(post.get("post_comment_count") or 0),
        )

    def fetch(self, stock_code: str, limit: int = 20) -> list[RawIntelItem]:
        code = normalize_stock_code(stock_code)
        response = httpx.get(
            self.board_url.format(stock_code=code),
            headers=self.headers,
            timeout=15,
            follow_redirects=True,
        )
        response.raise_for_status()
        match = re.search(r"var\s+article_list\s*=\s*", response.text)
        if match is None:
            raise RuntimeError("东方财富股吧没有返回帖子列表")
        payload, _ = json.JSONDecoder().raw_decode(response.text[match.end():])
        posts = [
            post for post in payload.get("re", [])
            if str(post.get("stockbar_code", "")) == code and post.get("post_id")
        ]
        posts.sort(
            key=lambda post: int(post.get("post_click_count") or 0)
            + 20 * int(post.get("post_comment_count") or 0),
            reverse=True,
        )
        with ThreadPoolExecutor(max_workers=4) as executor:
            fetched = list(executor.map(lambda post: self._post_content(code, post), posts[:min(limit * 2, 40)]))
        return [item for item in fetched if item is not None][:limit]


def _database_path() -> Path:
    configured = os.getenv("STOCK_INTEL_DB_PATH")
    return Path(configured) if configured else Path(__file__).resolve().parents[1] / "data" / "stock_intel.db"


def _connect() -> sqlite3.Connection:
    path = _database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("""
        CREATE TABLE IF NOT EXISTS stock_intel (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            stock_code TEXT NOT NULL,
            source TEXT NOT NULL,
            title TEXT NOT NULL,
            raw_content TEXT NOT NULL,
            clean_content TEXT NOT NULL,
            url TEXT NOT NULL,
            content_hash TEXT NOT NULL UNIQUE,
            published_at TEXT NOT NULL,
            fetched_at TEXT NOT NULL
        )
    """)
    columns = {row[1] for row in connection.execute("PRAGMA table_info(stock_intel)")}
    if "author" not in columns:
        connection.execute("ALTER TABLE stock_intel ADD COLUMN author TEXT NOT NULL DEFAULT ''")
    if "heat_score" not in columns:
        connection.execute("ALTER TABLE stock_intel ADD COLUMN heat_score INTEGER NOT NULL DEFAULT 0")
    connection.commit()
    return connection


def fetch_and_store(stock_code: str, limit: int = 20, source: str = "announcement") -> dict:
    code = normalize_stock_code(stock_code)
    try:
        if source == "announcement":
            items = EastmoneyAnnouncementAdapter().fetch(code, limit)
            source_label = "东方财富公告"
        elif source == "hot_post":
            items = EastmoneyGubaAdapter().fetch(code, limit)
            source_label = "东方财富股吧热帖"
        else:
            raise HTTPException(status_code=422, detail="source 仅支持 announcement 或 hot_post")
        if not items:
            raise RuntimeError(f"{source_label}没有返回可保存的正文")
    except httpx.HTTPStatusError as error:
        raise HTTPException(status_code=502, detail=f"东方财富返回 HTTP {error.response.status_code}") from error
    except (httpx.HTTPError, ValueError, RuntimeError) as error:
        raise HTTPException(status_code=502, detail=f"抓取{source_label}失败：{error}") from error

    inserted = 0
    fetched_at = datetime.now(timezone.utc).isoformat()
    connection = _connect()
    try:
        for item in items:
            if item.source == "eastmoney_announcement":
                digest_key = f"{item.stock_code}|{item.title}|{item.published_at[:10]}"
            else:
                digest_key = f"{item.source}|{item.url}|{item.title}"
            content_hash = hashlib.sha256(digest_key.encode("utf-8")).hexdigest()
            values = (
                item.stock_code,
                item.source,
                item.title,
                item.raw_content,
                item.clean_content,
                item.url,
                content_hash,
                item.published_at,
                fetched_at,
            )
            result = connection.execute(
                """INSERT OR IGNORE INTO stock_intel
                   (stock_code, source, title, raw_content, clean_content, url,
                    content_hash, published_at, fetched_at, author, heat_score)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (*values, item.author, item.heat_score),
            )
            if result.rowcount:
                inserted += 1
            else:
                connection.execute(
                    """UPDATE stock_intel
                       SET raw_content = ?, clean_content = ?, fetched_at = ?, author = ?, heat_score = ?
                       WHERE content_hash = ? AND (raw_content <> ? OR clean_content <> ? OR author <> ? OR heat_score <> ?)""",
                    (item.raw_content, item.clean_content, fetched_at, item.author, item.heat_score, content_hash,
                     item.raw_content, item.clean_content, item.author, item.heat_score),
                )
        connection.commit()
    finally:
        connection.close()
    return {"query": code, "fetched": len(items), "inserted": inserted, "skipped": len(items) - inserted}


def list_stock_intel(stock_code: str, limit: int = 50, source: str = "all", sort: str = "time") -> dict:
    code = normalize_stock_code(stock_code)
    if source not in {"all", "announcement", "hot_post"}:
        raise HTTPException(status_code=422, detail="source 仅支持 all、announcement 或 hot_post")
    if sort not in {"time", "hot"}:
        raise HTTPException(status_code=422, detail="sort 仅支持 time 或 hot")
    connection = _connect()
    try:
        source_clause = "" if source == "all" else " AND source = ?"
        params = (code,) if source == "all" else (
            code,
            "eastmoney_announcement" if source == "announcement" else "eastmoney_guba",
        )
        rows = connection.execute(
            "SELECT id, stock_code, source, title, raw_content, clean_content, url, published_at, fetched_at, author, heat_score "
            f"FROM stock_intel WHERE stock_code = ?{source_clause}",
            params,
        ).fetchall()
    finally:
        connection.close()
    items = [dict(row) for row in rows]
    if sort == "hot":
        items.sort(key=_hot_rank, reverse=True)
    else:
        items.sort(key=lambda item: (_published_timestamp(str(item.get("published_at") or "")), item.get("id") or 0), reverse=True)
    return {"total": len(items), "items": items[:min(max(limit, 1), 100)]}


def _published_timestamp(value: str) -> float:
    """把 published_at 解析成可比较的时间戳，解析失败时返回 0。"""
    text = (value or "").strip()
    for pattern in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            parsed = datetime.strptime(text, pattern)
        except ValueError:
            continue
        return parsed.replace(tzinfo=timezone.utc).timestamp()
    return 0.0


def _hot_rank(item: dict) -> float:
    """热度排名得分：互动量为主，发布时间越近加成越高。

    互动量取量级可比的热度值；发布时间以当前时刻为基准折算成小时数，
    24 小时内线性衰减，最高加成不超过热度本身的 20%。
    """
    heat = float(item.get("heat_score") or 0)
    published = _published_timestamp(str(item.get("published_at") or ""))
    if published <= 0:
        age_hours = 24.0
    else:
        age_hours = max(0.0, (datetime.now(timezone.utc).timestamp() - published) / 3600.0)
    freshness = max(0.0, 1.0 - age_hours / 24.0)
    return heat * (1.0 + 0.2 * freshness)
