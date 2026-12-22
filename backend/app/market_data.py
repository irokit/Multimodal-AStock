"""Sina A-share quotes and K-line adapter."""
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from time import monotonic
import logging
import json

import pandas as pd
import requests
from fastapi import HTTPException

from app.models import Candle, Quote, Stock

logger = logging.getLogger("stockpulse.market")
# 异常放量判定：当日量 >= 前 20 日均量的该倍数。
VOLUME_SPIKE_FACTOR = 2.5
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

    @staticmethod
    def _get(url: str, **kwargs) -> requests.Response:
        response = requests.get(url, timeout=(5, 12), **kwargs)
        response.raise_for_status()
        return response

    @lru_cache(maxsize=128)
    def _flow_cached(self, code: str, window: int) -> dict:
        """Estimate stock-specific money flow from recent five-minute bars."""
        import akshare as ak

        bars = ak.stock_zh_a_hist_min_sina(symbol=self._sina_symbol(code), period="5", adjust="")
        if bars.empty:
            raise HTTPException(503, "新浪分钟行情暂不可用")
        recent = bars.tail(48).copy()
        recent["amount"] = pd.to_numeric(recent["amount"], errors="coerce").fillna(0)
        rising = pd.to_numeric(recent["close"]) >= pd.to_numeric(recent["open"])
        inflow = float(recent.loc[rising, "amount"].sum())
        outflow = float(recent.loc[~rising, "amount"].sum())
        return {
            "inflow": round(inflow, 2), "outflow": round(outflow, 2),
            "net": round(inflow - outflow, 2), "window_bars": len(recent),
            "method": "5分钟K线方向估算，非逐笔主动买卖统计",
            "as_of": datetime.now(timezone.utc),
        }

    def flow(self, code: str) -> dict:
        try:
            return self._flow_cached(code, int(monotonic() // 60))
        except Exception as error:
            logger.warning("Sina money flow unavailable for %s: %s", code, error)
            raise HTTPException(503, "新浪资金流估算暂时不可用") from error

    @lru_cache(maxsize=2)
    def _comparison_cached(self, window: int) -> dict:
        quote_symbols = ["sh000001", "sz399001", "sh000300", "sh000016", "sh000688",
                         "sz399006", "sh000905", "sh000852", "sz399005", "sh000010"]
        payload = self._get(
            "https://hq.sinajs.cn/list=" + ",".join(quote_symbols),
            headers={"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn/"},
        ).content.decode("gb18030", errors="replace")
        indices = []
        for line in payload.splitlines():
            if '="' not in line:
                continue
            symbol_key, raw = line.split('="', 1)
            fields = raw.split('"', 1)[0].split(",")
            if len(fields) < 4 or not fields[0]:
                continue
            previous, price = float(fields[2]), float(fields[3])
            indices.append({"symbol": symbol_key.rsplit("_", 1)[-1], "name": fields[0],
                            "price": price, "change_pct": round((price / previous - 1) * 100, 2) if previous else 0})
        sector_text = self._get("http://vip.stock.finance.sina.com.cn/q/view/newSinaHy.php").text
        sector_data = json.loads(sector_text[sector_text.index("{"):sector_text.rfind("}") + 1])
        sectors = []
        for value in sector_data.values():
            fields = value.split(",")
            if len(fields) > 7:
                try:
                    sectors.append({"name": fields[1], "change_pct": round(float(fields[5]), 2), "turnover": float(fields[7])})
                except ValueError:
                    continue
        sectors.sort(key=lambda item: item["change_pct"], reverse=True)
        return {"indices": indices, "sectors": sectors, "as_of": datetime.now(timezone.utc)}

    def comparison(self) -> dict:
        try:
            return self._comparison_cached(int(monotonic() // 180))
        except Exception as error:
            logger.warning("Sina market comparison unavailable: %s", error)
            raise HTTPException(503, "新浪大盘与板块数据暂时不可用") from error

    @lru_cache(maxsize=128)
    def _recent_history(self, code: str, period: str, frequency: str, window: int) -> list[Candle]:
        import akshare as ak

        symbol = self._sina_symbol(code)
        if frequency == "intraday":
            frame = ak.stock_zh_a_hist_min_sina(symbol=symbol, period="5", adjust="")
            frame = frame.tail(240).copy()
            date_column = "day"
        else:
            cutoff = (pd.Timestamp(date.today()) - pd.DateOffset(months={"1M": 1, "3M": 3, "1Y": 12}[period])).date()
            start = (cutoff - timedelta(days=50)).strftime("%Y%m%d")
            frame = ak.stock_zh_a_hist_sina(symbol=symbol, period="daily", start_date=start, end_date=date.today().strftime("%Y%m%d"), adjust="")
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
        previous_close = close.shift(1)
        volume_series = pd.to_numeric(frame["volume"], errors="coerce")
        # 日线用前 20 根 K 线的均量作基准；分钟线用“前几个交易日同一时段”的均量作基准，
        # 否则每天开盘第一根天然放量，会把整段行情都误判成异常。
        if frequency == "daily":
            baseline_volume = volume_series.rolling(20, min_periods=5).mean().shift(1)
        else:
            slot = pd.to_datetime(frame[date_column]).dt.strftime("%H:%M")
            baseline_volume = volume_series.groupby(slot).transform(
                lambda values: values.shift(1).rolling(5, min_periods=2).mean()
            )
        candles = []
        for index, row in frame.reset_index(drop=True).iterrows():
            row_time = pd.Timestamp(row[date_column])
            if frequency == "daily" and row_time.date() < cutoff:
                continue
            volume = float(row["volume"])
            limit_rate = 0.2 if code.startswith(("300", "301", "688", "689")) else 0.3 if code.startswith(("4", "8", "92")) else 0.1
            prior = previous_close.iloc[index]
            avg_volume = baseline_volume.iloc[index]
            price_limit = None
            if pd.notna(prior) and prior > 0:
                if float(row["close"]) >= round(prior * (1 + limit_rate) - 0.011, 2):
                    price_limit = "limit_up"
                elif float(row["close"]) <= round(prior * (1 - limit_rate) + 0.011, 2):
                    price_limit = "limit_down"
            # 量比 = 当日成交量 / 前 20 日均量（不含当日），>= 2.5 视为异常放量。
            volume_ratio = float(volume / avg_volume) if pd.notna(avg_volume) and avg_volume > 0 else None
            abnormal_volume = bool(volume_ratio is not None and volume_ratio >= VOLUME_SPIKE_FACTOR)
            candle_time = int(row_time.tz_localize("Asia/Shanghai").timestamp()) if frequency == "intraday" else row_time.date().isoformat()
            candles.append(Candle(
                time=candle_time, open=float(row["open"]), high=float(row["high"]),
                low=float(row["low"]), close=float(row["close"]), volume=int(volume / 100),
                ma5=float(ma5.iloc[index]) if pd.notna(ma5.iloc[index]) else None,
                ma20=float(ma20.iloc[index]) if pd.notna(ma20.iloc[index]) else None,
                macd=float(macd_line.iloc[index]), signal=float(signal.iloc[index]),
                rsi14=float(rsi.iloc[index]) if pd.notna(rsi.iloc[index]) else None,
                volume_ratio=round(volume_ratio, 2) if volume_ratio is not None else None,
                change_pct=round((float(row["close"]) / float(prior) - 1) * 100, 2) if pd.notna(prior) and prior > 0 else None,
                abnormal_volume=abnormal_volume,
                price_limit=price_limit if frequency == "daily" else None,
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
