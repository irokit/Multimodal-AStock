"""Deterministic mock market data adapter.

All quotes and K-line series are generated locally from the symbol code, so
the service stays available without any outbound network access. The same
symbol always yields the same series, which keeps debugging reproducible.
"""
from datetime import date, datetime, timedelta, timezone
import hashlib
import random

from app.models import Candle, Quote, Stock

UNIVERSE = [
    Stock(symbol="000001", name="上证指数", market="指数", exchange="上交所"),
    Stock(symbol="399001", name="深证成指", market="指数", exchange="深交所"),
    Stock(symbol="000300", name="沪深300", market="指数", exchange="中证指数"),
    Stock(symbol="N225", name="日经225", market="指数", exchange="TSE"),
    Stock(symbol="002910", name="庄园牧场", market="A股", exchange="深交所"),
    Stock(symbol="AAPL", name="Apple Inc.", market="美股", exchange="NASDAQ"),
    Stock(symbol="NVDA", name="NVIDIA Corporation", market="美股", exchange="NASDAQ"),
    Stock(symbol="TSLA", name="Tesla, Inc.", market="美股", exchange="NASDAQ"),
]


def seed_for(symbol: str) -> int:
    return int(hashlib.sha256(symbol.upper().encode()).hexdigest()[:12], 16)


class MarketData:
    """Serves generated quotes and candles for every supported symbol."""

    def __init__(self) -> None:
        self.mode = "mock"

    def _stock(self, symbol: str) -> Stock:
        code = symbol.strip().upper()
        for stock in UNIVERSE:
            if stock.symbol == code:
                return stock
        if code.startswith(("SH", "SZ")) and code[2:] in {stock.symbol for stock in UNIVERSE}:
            for stock in UNIVERSE:
                if stock.symbol == code[2:]:
                    return stock.model_copy(update={"symbol": code})
        market, exchange = ("美股", "NASDAQ") if code.isalpha() else ("A股", "A股")
        return Stock(symbol=code, name=code, market=market, exchange=exchange)

    def search(self, query: str) -> list[Stock]:
        q = query.strip().lower()
        if not q:
            return UNIVERSE[:]
        return [stock for stock in UNIVERSE if q in stock.symbol.lower() or q in stock.name.lower()][:12]

    def _history(self, symbol: str, period: str) -> list[Candle]:
        seed = seed_for(symbol)
        rng = random.Random(seed + {"1M": 10, "3M": 20, "1Y": 30}[period])
        count = {"1M": 30, "3M": 65, "1Y": 90}[period]
        base = {"000001": 3386.79, "399001": 10482.31, "000300": 3940.12, "N225": 38412.0, "002910": 9.84, "AAPL": 232.87, "NVDA": 142.62, "TSLA": 338.11}.get(symbol.upper(), 20 + seed % 10000 / 100)
        previous = base * (0.93 + rng.random() * 0.12)
        today = date.today()
        points = []
        for index in range(count):
            open_price = previous
            close = max(0.01, open_price * (1 + (rng.random() - 0.48) * 0.035))
            spread = open_price * (0.002 + rng.random() * 0.009)
            day = today - timedelta(days=count - 1 - index)
            points.append(Candle(time=day.isoformat(), open=round(open_price, 2), high=round(max(open_price, close) + rng.random() * spread, 2), low=round(min(open_price, close) - rng.random() * spread, 2), close=round(close, 2), volume=int(1_000_000 + rng.random() * 35_000_000)))
            previous = close
        return points

    def history(self, symbol: str, period: str) -> tuple[list[Candle], bool]:
        return self._history(symbol, period), True

    def quote(self, symbol: str) -> Quote:
        stock = self._stock(symbol)
        points = self._history(stock.symbol, "1M")
        previous = points[-2].close
        latest = points[-1]
        change = latest.close - previous
        return Quote(symbol=stock.symbol, name=stock.name, market=stock.market, exchange=stock.exchange, price=latest.close, change=round(change, 2), change_pct=round(change / previous * 100, 2), open=latest.open, high=latest.high, low=latest.low, prev_close=previous, volume=latest.volume, turnover=round(latest.close * latest.volume, 2), is_mock=True, timestamp=datetime.now(timezone.utc))
