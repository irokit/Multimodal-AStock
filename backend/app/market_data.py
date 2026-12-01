"""Mock-first market adapter with optional AKShare integration."""
from datetime import date, datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import hashlib
import random
import threading
import time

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
    def __init__(self, mode: str = "mock"):
        self.mode = mode if mode in {"mock", "akshare"} else "mock"
        self._cache: dict[tuple[str, ...], tuple[float, object]] = {}
        self._lock = threading.RLock()
        self._provider_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="market-provider")

    def _with_timeout(self, fetch):
        future = self._provider_pool.submit(fetch)
        try:
            return future.result(timeout=12)
        except FutureTimeout as error:
            future.cancel()
            raise TimeoutError("market provider request exceeded 12 seconds") from error

    def _cache_result(self, key: tuple[str, ...], fetch):
        now = time.monotonic()
        with self._lock:
            cached = self._cache.get(key)
            if cached and now - cached[0] < 60:
                return cached[1]
        result = fetch()
        with self._lock:
            self._cache[key] = (time.monotonic(), result)
        return result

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

    def _mock_history(self, symbol: str, period: str) -> list[Candle]:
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

    def _akshare_history(self, symbol: str, period: str) -> list[Candle]:
        import akshare as ak
        indexes = {"000001", "399001", "000300"}
        if symbol.upper().isalpha():
            raise RuntimeError("AKShare history is unavailable for this symbol")
        code = symbol.upper().removeprefix("SH").removeprefix("SZ")
        if code in indexes:
            prefix = "sh" if code in {"000001", "000300"} else "sz"
            frame = ak.stock_zh_index_daily_em(symbol=f"{prefix}{code}")
        else:
            frame = ak.stock_zh_a_hist(symbol=code, period="daily", adjust="qfq")
        count = {"1M": 30, "3M": 90, "1Y": 365}[period]
        frame = frame.tail(count)
        date_col, open_col, high_col, low_col, close_col, volume_col = ("date", "open", "high", "low", "close", "volume") if code in indexes else ("日期", "开盘", "最高", "最低", "收盘", "成交量")
        return [Candle(time=str(row[date_col]).replace("/", "-")[:10], open=float(row[open_col]), high=float(row[high_col]), low=float(row[low_col]), close=float(row[close_col]), volume=int(float(row[volume_col]))) for _, row in frame.iterrows()]

    def history(self, symbol: str, period: str) -> tuple[list[Candle], bool]:
        if self.mode == "akshare":
            try:
                result = self._cache_result(("history", symbol.upper(), period), lambda: self._with_timeout(lambda: self._akshare_history(symbol, period)))
                return list(result), False
            except Exception:
                pass
        return self._mock_history(symbol, period), True

    def quote(self, symbol: str) -> Quote:
        if self.mode == "akshare":
            try:
                return self._cache_result(("quote", symbol.upper()), lambda: self._with_timeout(lambda: self._akshare_quote(symbol.upper())))
            except Exception:
                pass
        return self._mock_quote(symbol)

    def _akshare_quote(self, symbol: str) -> Quote:
        import akshare as ak
        code = symbol.removeprefix("SH").removeprefix("SZ")
        indexes = {"000001", "399001", "000300"}
        if code in indexes:
            frame = ak.stock_zh_index_spot_em()
        else:
            frame = ak.stock_zh_a_spot_em()
        row = frame.loc[frame["代码"].astype(str) == code].iloc[0]
        stock = self._stock(symbol)
        return Quote(symbol=stock.symbol, name=str(row["名称"]), market=stock.market, exchange=stock.exchange, price=float(row["最新价"]), change=float(row["涨跌额"]), change_pct=float(row["涨跌幅"]), open=float(row["今开"]), high=float(row["最高"]), low=float(row["最低"]), prev_close=float(row["昨收"]), volume=int(float(row["成交量"])), turnover=float(row["成交额"]), is_mock=False, timestamp=datetime.now(timezone.utc))

    def _mock_quote(self, symbol: str) -> Quote:
        stock = self._stock(symbol)
        points = self._mock_history(stock.symbol, "1M")
        previous = points[-2].close
        latest = points[-1]
        change = latest.close - previous
        return Quote(symbol=stock.symbol, name=stock.name, market=stock.market, exchange=stock.exchange, price=latest.close, change=round(change, 2), change_pct=round(change / previous * 100, 2), open=latest.open, high=latest.high, low=latest.low, prev_close=previous, volume=latest.volume, turnover=round(latest.close * latest.volume, 2), is_mock=True, timestamp=datetime.now(timezone.utc))
