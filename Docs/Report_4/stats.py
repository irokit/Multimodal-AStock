"""Extra statistics for Report 4: per-stock event counts over 250 trading days."""
from datetime import date, timedelta
import akshare as ak
import pandas as pd

END = date.today()
STOCKS = {"600519": "贵州茅台", "300750": "宁德时代", "000001": "平安银行", "002594": "比亚迪", "600036": "招商银行"}
rows = []
for code, name in STOCKS.items():
    symbol = ("sh" if code.startswith("6") else "sz") + code
    frame = ak.stock_zh_a_daily(symbol=symbol, start_date=(END - timedelta(days=420)).strftime("%Y%m%d"),
                               end_date=END.strftime("%Y%m%d"), adjust="").tail(250).reset_index(drop=True)
    close = pd.to_numeric(frame["close"])
    volume = pd.to_numeric(frame["volume"])
    ratio = volume / volume.rolling(20, min_periods=5).mean().shift(1)
    prior = close.shift(1)
    rate = 0.2 if code.startswith(("300", "301", "688")) else 0.1
    up = close >= (prior * (1 + rate)).round(2) - 0.011
    down = close <= (prior * (1 - rate)).round(2) + 0.011
    delta = close.diff()
    gain, loss = delta.clip(lower=0).rolling(14).mean(), (-delta.clip(upper=0)).rolling(14).mean()
    rsi = (100 * gain / (gain + loss)).mask((gain == 0) & (loss == 0), 50)
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()
    golden = ((macd > sig) & (macd.shift(1) <= sig.shift(1))).sum()
    rows.append([name, code, len(frame), int((ratio >= 2.5).sum()), round(float(ratio.max()), 2),
                 int(up.sum()), int(down.sum()), int((rsi > 70).sum()), int((rsi < 30).sum()), int(golden),
                 round(float(close.iloc[-1]), 2)])
df = pd.DataFrame(rows, columns=["name", "code", "bars", "spikes", "max_ratio", "limit_up", "limit_down",
                                "rsi_overbought", "rsi_oversold", "macd_golden", "last_close"])
print(df.to_string(index=False))
df.to_csv("stats.csv", index=False, encoding="utf-8-sig")
