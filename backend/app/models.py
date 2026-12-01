from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    data_mode: Literal["akshare", "mock"]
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
    turnover: float
    is_mock: bool
    timestamp: datetime


class Candle(BaseModel):
    time: int | str
    open: float
    high: float
    low: float
    close: float
    volume: int


class History(BaseModel):
    symbol: str
    range: Literal["1M", "3M", "1Y"]
    points: list[Candle]
    is_mock: bool
