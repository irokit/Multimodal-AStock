"""Bocha Web Search adapter.

The adapter turns full-web search results into the same RawIntelItem shape as
the Eastmoney adapters, so search hits share one cleaning, dedup and storage
pipeline with announcements and hot posts.
"""
from __future__ import annotations

import os
import re
from datetime import datetime, timezone

import httpx

from app.stock_intel import RawIntelItem, clean_text, normalize_stock_code

BOCHA_ENDPOINT = "https://api.bocha.cn/v1/web-search"

# 检索关键词模板：股票名称 + 关注点，覆盖研报、催化与突发消息。
KEYWORD_TEMPLATES = ("最新 研报 催化", "最新消息 公告 解读", "机构观点 评级 目标价")

# 站点名到股票简称的映射，用于给搜索结果补充作者/来源署名。
_SITE_LABELS = (
    ("cnstock.com", "上海证券报"),
    ("stcn.com", "证券时报"),
    ("cs.com.cn", "中国证券报"),
    ("cls.cn", "财联社"),
    ("yicai.com", "第一财经"),
    ("eastmoney.com", "东方财富"),
    ("sina.com.cn", "新浪财经"),
    ("qq.com", "腾讯财经"),
    ("163.com", "网易财经"),
    ("jiemian.com", "界面新闻"),
    ("thepaper.cn", "澎湃新闻"),
    ("xueqiu.com", "雪球"),
    ("10jqka.com.cn", "同花顺"),
)


class BochaSearchAdapter:
    """Search the public web through the Bocha Web Search API."""

    source = "bocha_search"
    endpoint = BOCHA_ENDPOINT

    def __init__(self, api_key: str | None = None, timeout: float = 30.0) -> None:
        self.api_key = (api_key or os.getenv("BOCHA_API_KEY", "")).strip()
        self.timeout = timeout

    def available(self) -> bool:
        return bool(self.api_key)

    def _query_for(self, stock_code: str, name: str) -> str:
        """构造检索词，股票代码保证唯一性，名称提升召回率。"""
        subject = f"{name} {stock_code}" if name and name != stock_code else stock_code
        return f"{subject} {KEYWORD_TEMPLATES[0]}"

    @staticmethod
    def _published_at(value: str) -> str:
        """把 Bocha 返回的时间统一成 YYYY-MM-DD HH:MM。

        Bocha 的 datePublished 形如 2025-02-23T08:18:30+08:00，dateLastCrawled
        则是被误标成 Z 的 UTC+8 时间，这里优先使用 datePublished。
        """
        text = (value or "").strip()
        if not text:
            return ""
        normalized = text.replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError:
            match = re.match(r"(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2})", text)
            if not match:
                return ""
            year, month, day, hour, minute = (int(part) for part in match.groups())
            try:
                parsed = datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
            except ValueError:
                return ""
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M")

    @staticmethod
    def _site_label(url: str, site_name: str) -> str:
        for domain, label in _SITE_LABELS:
            if domain in url:
                return label
        return site_name.strip()

    def _search(self, query: str, count: int, freshness: str = "noLimit") -> list[dict]:
        response = httpx.post(
            self.endpoint,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "query": query,
                "count": max(1, min(count, 50)),
                "freshness": freshness,
                "summary": True,
            },
            timeout=self.timeout,
        )
        if response.status_code != 200:
            raise RuntimeError(self._explain(response.status_code, response.text))
        payload = response.json()
        if payload.get("code") not in (200, None):
            raise RuntimeError(self._explain(payload.get("code"), str(payload.get("msg") or payload.get("message") or "")))
        pages = (payload.get("data") or {}).get("webPages") or {}
        values = pages.get("value") or []
        return [item for item in values if isinstance(item, dict)]

    @staticmethod
    def _explain(code: object, message: str) -> str:
        """把博查返回的错误码翻译成可操作的中文提示。"""
        text = str(code)
        if text == "403":
            return "博查账户余额或套餐额度不足，请前往 https://open.bochaai.com 充值后重试"
        if text == "401":
            return "BOCHA_API_KEY 无效，请在 backend/.env 中核对密钥"
        if text == "400" and "query" in message.lower():
            return "检索词不合法，请检查股票代码与名称"
        if text == "429":
            return "博查接口调用频率超限，请稍后重试"
        if text == "500":
            return "博查服务暂时不可用，请稍后重试"
        return f"博查返回错误 {text}：{message[:160]}"

    def fetch(self, stock_code: str, limit: int = 20, name: str = "", freshness: str = "noLimit") -> list[RawIntelItem]:
        """检索并返回原始搜索结果记录。"""
        code = normalize_stock_code(stock_code)
        if not self.api_key:
            raise RuntimeError("未配置 BOCHA_API_KEY，无法调用搜索接口")
        query = self._query_for(code, name)
        pages = self._search(query, limit, freshness)
        items: list[RawIntelItem] = []
        seen_urls: set[str] = set()
        for page in pages:
            title = clean_text(str(page.get("name") or ""))
            url = str(page.get("url") or "").strip()
            if not title or not url or url in seen_urls:
                continue
            seen_urls.add(url)
            snippet = str(page.get("snippet") or "")
            summary = str(page.get("summary") or "")
            raw_content = "\n".join(part for part in (snippet, summary) if part).strip()
            if not raw_content:
                continue
            published_at = self._published_at(
                str(page.get("datePublished") or page.get("dateLastCrawled") or "")
            )
            items.append(RawIntelItem(
                stock_code=code,
                source=self.source,
                title=title,
                raw_content=raw_content,
                clean_content=clean_text(raw_content),
                url=url,
                published_at=published_at,
                author=self._site_label(url, str(page.get("siteName") or "")),
                heat_score=0,
            ))
        return items
