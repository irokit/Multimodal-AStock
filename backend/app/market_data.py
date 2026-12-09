"""Sina A-share quotes and K-line adapter."""
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from time import monotonic
import logging

import pandas as pd
import requests
from fastapi import HTTPException

from app.models import Candle, Quote, Stock

logger = logging.getLogger("stockpulse.market")
UNIVERSE = [
    Stock(symbol="300750", name="宁德时代", market="A股", exchange="深交所"),
    Stock(symbol="002594", name="比亚迪", market="A股", exchange="深交所"),
    Stock(symbol="601318", name="中国平安", market="A股", exchange="上交所"),
    Stock(symbol="600519", name="贵州茅台", market="A股", exchange="上交所"),
    Stock(symbol="000001", name="平安银行", market="A股", exchange="深交所"),
    Stock(symbol="600036", name="招商银行", market="A股", exchange="上交所"),
    Stock(symbol="002910", name="庄园牧场", market="A股", exchange="深交所"),
]


class MarketData:
    def __init__(self) -> None:
        self.mode = "sina"

    @staticmethod
    def _code(symbol: str) -> str:
        code = symbol.strip().upper()
        return code[2:] if code.startswith(("SH", "SZ", "BJ")) else code

    @staticmethod
    def _sina_symbol(code: str) -> str:
        market = "sh" if code.startswith(("5", "6", "9")) else "bj" if code.startswith(("4", "8", "92")) else "sz"
        return market + code

    def search(self, query: str) -> list[Stock]:
        q = query.strip().lower()
        return [stock for stock in UNIVERSE if not q or q in stock.symbol.lower() or q in stock.name.lower()][:12]

    @lru_cache(maxsize=128)
    def _recent_history(self, code: str, period: str, frequency: str, window: int) -> list[Candle]:
        import akshare as ak

        symbol = self._sina_symbol(code)
        if frequency == "intraday":
            frame = ak.stock_zh_a_minute(symbol=symbol, period="5", adjust="")
            frame = frame.tail(240).copy()
            date_column = "day"
        else:
            cutoff = (pd.Timestamp(date.today()) - pd.DateOffset(months={"1M": 1, "3M": 3, "1Y": 12}[period])).date()
            start = (cutoff - timedelta(days=50)).strftime("%Y%m%d")
            frame = ak.stock_zh_a_daily(symbol=symbol, start_date=start, end_date=date.today().strftime("%Y%m%d"), adjust="")
            date_column = "date"
        if frame.empty:
            raise ValueError("新浪行情源未返回数据")
        close = pd.to_numeric(frame["close"], errors="coerce")
        ma5, ma20 = close.rolling(5).mean(), close.rolling(20).mean()
        macd_line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
        signal = macd_line.ewm(span=9, adjust=False).mean()
        delta = close.diff()
        gain, loss = delta.clip(lower=0).rolling(14).mean(), (-delta.clip(upper=0)).rolling(14).mean()
        rsi = (100 * gain / (gain + loss)).mask((gain == 0) & (loss == 0), 50)
        candles = []
        for index, row in frame.reset_index(drop=True).iterrows():
            row_time = pd.Timestamp(row[date_column])
            if frequency == "daily" and row_time.date() < cutoff:
                continue
            volume = float(row["volume"])
            candle_time = int(row_time.tz_localize("Asia/Shanghai").timestamp()) if frequency == "intraday" else row_time.date().isoformat()
            candles.append(Candle(
                time=candle_time, open=float(row["open"]), high=float(row["high"]),
                low=float(row["low"]), close=float(row["close"]), volume=int(volume / 100),
                ma5=float(ma5.iloc[index]) if pd.notna(ma5.iloc[index]) else None,
                ma20=float(ma20.iloc[index]) if pd.notna(ma20.iloc[index]) else None,
                macd=float(macd_line.iloc[index]), signal=float(signal.iloc[index]),
                rsi14=float(rsi.iloc[index]) if pd.notna(rsi.iloc[index]) else None,
            ))
        if not candles:
            raise ValueError("新浪行情源没有所选周期的数据")
        return candles

    def history(self, symbol: str, period: str, frequency: str = "daily") -> tuple[list[Candle], bool]:
        try:
            interval = 45 if frequency == "intraday" else 120
            window = int(monotonic() // interval)
            return self._recent_history(self._code(symbol), period, frequency, window), False
        except Exception as error:
            logger.warning("Sina history unavailable for %s: %s", symbol, error)
            raise HTTPException(503, "新浪行情暂时不可用") from error

    def quote(self, symbol: str) -> Quote:
        code = self._code(symbol)
        if len(code) != 6 or not code.isdigit():
            raise HTTPException(422, "请输入六位 A 股代码")
        stock = next((item for item in UNIVERSE if item.symbol == code), None)
        sina_symbol = self._sina_symbol(code)
        try:
            response = requests.get(
                f"https://hq.sinajs.cn/list={sina_symbol}",
                headers={"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn/"},
                timeout=(5, 12),
            )
            response.raise_for_status()
            payload = response.content.decode("gb18030", errors="replace")
            values = payload.split('="', 1)[1].split('"', 1)[0].split(",")
            if len(values) < 32 or not values[0]:
                raise ValueError("新浪报价响应无有效字段")
            name = stock.name if stock else values[0]
            opening, previous, price = (float(values[i]) for i in (1, 2, 3))
            high, low = float(values[4]), float(values[5])
            volume_shares, turnover = float(values[8]), float(values[9])
            quote_date = values[30]
            quote_time = values[31]
            timestamp = datetime.strptime(f"{quote_date} {quote_time}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone(timedelta(hours=8)))
            if price <= 0 or previous <= 0:
                raise ValueError("新浪报价尚无有效成交价")
            market = "上交所" if sina_symbol.startswith("sh") else "深交所" if sina_symbol.startswith("sz") else "北交所"
            change = price - previous
            return Quote(
                symbol=code, name=name, market="A股", exchange=market, price=price,
                change=round(change, 2), change_pct=round(change / previous * 100, 2),
                open=opening, high=high, low=low, prev_close=previous,
                volume=int(volume_shares / 100), turnover=turnover,
                is_mock=False, source="sina", timestamp=timestamp,
            )
        except Exception as error:
            logger.warning("Sina quote unavailable for %s: %s", code, error)
            try:
                points, _ = self.history(code, "1M")
                if len(points) < 2 or points[-2].close <= 0:
                    raise ValueError("新浪历史报价数据不足")
                previous, latest = points[-2].close, points[-1]
                change = latest.close - previous
                market = "上交所" if sina_symbol.startswith("sh") else "深交所" if sina_symbol.startswith("sz") else "北交所"
                return Quote(
                    symbol=code, name=stock.name if stock else code, market="A股", exchange=market,
                    price=latest.close, change=round(change, 2), change_pct=round(change / previous * 100, 2),
                    open=latest.open, high=latest.high, low=latest.low, prev_close=previous,
                    volume=latest.volume, turnover=None, is_mock=False, source="daily",
                    timestamp=datetime.now(timezone.utc),
                )
            except HTTPException:
                raise
            except Exception as history_error:
                raise HTTPException(503, "新浪报价和历史行情暂时不可用") from history_error
