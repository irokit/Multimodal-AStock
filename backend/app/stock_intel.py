"""Eastmoney A-share announcement adapter and idempotent local store."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx
import requests
from fastapi import HTTPException
from pypdf import PdfReader
from pypdf.errors import PdfReadError


class NoIntelFoundError(RuntimeError):
    """数据源正常响应但该股票没有对应记录，属于正常结果而非故障。"""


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


# 接口层的 source 取值与库中 source 字段的对应关系。
_SOURCE_KEYS = {
    "announcement": "eastmoney_announcement",
    "hot_post": "eastmoney_guba",
    "search": "bocha_search",
}


def _stock_name(stock_code: str) -> str:
    """解析标的名称，用于构造更精确的检索词。

    优先用内置标的表，其次从已入库的公告标题里取「名称:」前缀，
    这样任意 6 位代码都能拿到中文简称。
    """
    from app.market_data import UNIVERSE

    for stock in UNIVERSE:
        if stock.symbol == stock_code:
            return stock.name
    try:
        connection = _connect()
        try:
            row = connection.execute(
                "SELECT title FROM stock_intel WHERE stock_code = ? AND source = 'eastmoney_announcement' "
                "ORDER BY id DESC LIMIT 1",
                (stock_code,),
            ).fetchone()
        finally:
            connection.close()
    except sqlite3.Error:
        return ""
    if not row:
        return ""
    match = re.match(r"([^:：]{2,12})[:：]", str(row["title"] or ""))
    return match.group(1).strip() if match else ""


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
        # PDF 正文用 requests 下载：东财 PDF 站对 httpx 的请求指纹会返回 JS 挑战页
        # （content-type 仍标 application/pdf），requests 则直接返回真实 PDF。
        with requests.Session() as client:
            client.headers.update(self.headers)
            for item in payload.get("data", {}).get("list", []):
                title = str(item.get("title") or item.get("title_ch") or "").strip()
                article_code = str(item.get("art_code") or "")
                if not title or not article_code:
                    continue

                try:
                    pdf_response = client.get(self.pdf_template.format(article_code=article_code), timeout=15)
                    pdf_response.raise_for_status()
                    if "application/pdf" not in pdf_response.headers.get("content-type", ""):
                        continue
                    reader = PdfReader(io.BytesIO(pdf_response.content))
                    raw_content = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
                except (requests.RequestException, PdfReadError, ValueError):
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
    """东方财富股吧热帖。

    列表页改成了前端渲染，帖子数据通过 JSONP 接口下发，
    这里直接取该接口返回的 post_content，不再逐条访问帖子页。
    """

    board_url = "https://guba.eastmoney.com/list,{stock_code}.html"
    post_url = "https://guba.eastmoney.com/news,{stock_code},{post_id}.html"
    list_api = (
        "https://gbcdn.dfcfw.com/gbapi/webarticlelist_api_HighQuality_Articlelist.js"
        "?ps={ps}&p=1&code={stock_code}&callback=quality_content"
    )
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
        "Referer": "https://guba.eastmoney.com/",
    }

    def _load_posts(self, stock_code: str, limit: int) -> list[dict]:
        """调用 JSONP 列表接口并取出帖子数组。"""
        response = httpx.get(
            self.list_api.format(ps=max(limit, 20), stock_code=stock_code),
            headers={**self.headers, "Referer": self.board_url.format(stock_code=stock_code)},
            timeout=20,
            follow_redirects=True,
        )
        response.raise_for_status()
        text = response.text
        start = text.find("(")
        end = text.rfind(")")
        if start < 0 or end <= start:
            raise RuntimeError("东方财富股吧没有返回帖子列表")
        payload = json.loads(text[start + 1:end])
        return [post for post in (payload.get("re") or []) if isinstance(post, dict)]

    @staticmethod
    def _to_item(stock_code: str, post: dict) -> RawIntelItem | None:
        title = clean_text(str(post.get("post_title") or ""))
        content = str(post.get("post_content") or post.get("post_abstract") or "").strip()
        if not title or not content:
            return None
        clean_content = clean_text(content)
        if not clean_content:
            return None
        post_id = str(post.get("post_id") or "")
        user = post.get("post_user") or {}
        nickname = user.get("user_nickname") if isinstance(user, dict) else ""
        return RawIntelItem(
            stock_code=stock_code,
            source="eastmoney_guba",
            title=title,
            raw_content=content,
            clean_content=clean_content,
            url=EastmoneyGubaAdapter.post_url.format(stock_code=stock_code, post_id=post_id),
            published_at=str(post.get("post_publish_time") or post.get("post_display_time") or "")[:16],
            author=clean_text(str(nickname or "")),
            heat_score=int(post.get("post_click_count") or 0)
            + 20 * int(post.get("post_comment_count") or 0),
        )

    def fetch(self, stock_code: str, limit: int = 20) -> list[RawIntelItem]:
        code = normalize_stock_code(stock_code)
        posts = self._load_posts(code, limit)
        items = [self._to_item(code, post) for post in posts]
        items = [item for item in items if item is not None]
        items.sort(key=lambda item: item.heat_score, reverse=True)
        return items[:limit]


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
    if source not in set(_SOURCE_KEYS):
        raise HTTPException(status_code=422, detail=f"source 仅支持 {', '.join(_SOURCE_KEYS)}")
    source_label = {
        "announcement": "东方财富公告",
        "hot_post": "东方财富股吧热帖",
        "search": "博查全网搜索",
    }[source]
    try:
        if source == "announcement":
            items = EastmoneyAnnouncementAdapter().fetch(code, limit)
        elif source == "hot_post":
            items = EastmoneyGubaAdapter().fetch(code, limit)
        else:
            from app.search_api import BochaSearchAdapter

            adapter = BochaSearchAdapter()
            if not adapter.available():
                raise HTTPException(
                    status_code=503,
                    detail="未配置 BOCHA_API_KEY，无法调用博查搜索接口，请在后端 .env 中填写密钥",
                )
            items = adapter.fetch(code, limit, name=_stock_name(code))
        if not items:
            raise NoIntelFoundError(f"{source_label}没有返回可保存的正文")
    except HTTPException:
        raise
    except NoIntelFoundError as error:
        # 该股票在此数据源下没有记录，返回 404 与正常空列表，区别于抓取故障。
        raise HTTPException(status_code=404, detail=str(error)) from error
    except httpx.HTTPStatusError as error:
        raise HTTPException(status_code=502, detail=f"数据源返回 HTTP {error.response.status_code}") from error
    except (httpx.HTTPError, ValueError, RuntimeError) as error:
        raise HTTPException(status_code=502, detail=f"抓取{source_label}失败：{error}") from error

    inserted = 0
    fetched_at = datetime.now(timezone.utc).isoformat()
    connection = _connect()
    try:
        for item in items:
            if item.source == "eastmoney_announcement":
                digest_key = f"{item.stock_code}|{item.title}|{item.published_at[:10]}"
            elif item.source == "bocha_search":
                # 搜索结果的标题与发布时间都可能变动，用链接作为稳定标识去重。
                digest_key = f"{item.source}|{item.url}"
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
    if source != "all" and source not in _SOURCE_KEYS:
        raise HTTPException(status_code=422, detail=f"source 仅支持 all 或 {', '.join(_SOURCE_KEYS)}")
    if sort not in {"time", "hot"}:
        raise HTTPException(status_code=422, detail="sort 仅支持 time 或 hot")
    connection = _connect()
    try:
        source_clause = "" if source == "all" else " AND source = ?"
        params = (code,) if source == "all" else (
            code,
            _SOURCE_KEYS[source],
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
