from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    data_mode: Literal["sina"]
    timestamp: datetime


class Stock(BaseModel):
    symbol: str
    name: str
    market: str
    exchange: str


class SearchResult(BaseModel):
    items: list[Stock]


class Quote(Stock):
    price: float
    change: float
    change_pct: float
    open: float
    high: float
    low: float
    prev_close: float
    volume: int
    turnover: float | None
    source: Literal["sina", "daily"]
    is_mock: Literal[False] = False
    timestamp: datetime


class Candle(BaseModel):
    time: int | str
    open: float
    high: float
    low: float
    close: float
    volume: int
    ma5: float | None = None
    ma20: float | None = None
    macd: float | None = None
    signal: float | None = None
    rsi14: float | None = None
    # 相对前 20 根 K 线均量的倍数，用于解释异常放量的判定。
    volume_ratio: float | None = None
    # 相对上一根收盘价的涨跌幅（百分数）。
    change_pct: float | None = None
    abnormal_volume: bool = False
    price_limit: Literal["limit_up", "limit_down"] | None = None


class History(BaseModel):
    symbol: str
    range: Literal["1M", "3M", "1Y"]
    points: list[Candle]
    is_mock: Literal[False] = False
    frequency: Literal["daily", "intraday"] = "daily"


class StockIntelFetchRequest(BaseModel):
    query: str
    limit: int = 20
    source: Literal["announcement", "hot_post", "search"] = "announcement"


class StockIntelItem(BaseModel):
    id: int
    stock_code: str
    source: str
    title: str
    raw_content: str
    clean_content: str
    url: str
    published_at: str
    fetched_at: str
    author: str = ""
    heat_score: int = 0


class StockIntelList(BaseModel):
    total: int
    items: list[StockIntelItem]
