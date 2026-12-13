"""Report 4 figures & statistics: pull real A-share daily bars via AkShare and
replicate the backend indicator pipeline (MA/MACD/RSI, volume-ratio spike,
price-limit detection)."""
from datetime import date, timedelta
import json
import sys

import akshare as ak
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

CODE = "600519"
SYMBOL = "sh" + CODE
END = date.today()

frame = ak.stock_zh_a_daily(symbol=SYMBOL, start_date=(END - timedelta(days=420)).strftime("%Y%m%d"),
                           end_date=END.strftime("%Y%m%d"), adjust="")
frame["date"] = pd.to_datetime(frame["date"])
frame = frame.tail(250).reset_index(drop=True)

close = pd.to_numeric(frame["close"])
ma5, ma20 = close.rolling(5).mean(), close.rolling(20).mean()
macd_line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
signal = macd_line.ewm(span=9, adjust=False).mean()
delta = close.diff()
gain, loss = delta.clip(lower=0).rolling(14).mean(), (-delta.clip(upper=0)).rolling(14).mean()
rsi = (100 * gain / (gain + loss)).mask((gain == 0) & (loss == 0), 50)
volume = pd.to_numeric(frame["volume"])
baseline = volume.rolling(20, min_periods=5).mean().shift(1)
ratio = volume / baseline
spike = ratio >= 2.5
prior = close.shift(1)
limit_rate = 0.1
up = close >= (prior * 1.1).round(2) - 0.011
down = close <= (prior * 0.9).round(2) + 0.011

stats = {
    "symbol": CODE, "bars": int(len(frame)),
    "start": frame["date"].iloc[0].date().isoformat(), "end": frame["date"].iloc[-1].date().isoformat(),
    "last_close": float(close.iloc[-1]),
    "rsi_last": round(float(rsi.iloc[-1]), 1),
    "spikes": int(spike.sum()), "limit_up": int(up.sum()), "limit_down": int(down.sum()),
    "max_ratio": round(float(ratio.max()), 2),
    "spike_dates": frame.loc[spike, "date"].dt.date.astype(str).tolist(),
    "limit_dates": frame.loc[up | down, "date"].dt.date.astype(str).tolist(),
}
print(json.dumps(stats, ensure_ascii=False))

# ---- figure 1: K-line + MA5/MA20 + volume + MACD, last 90 bars ----
view = frame.tail(90).reset_index(drop=True)
x = range(len(view))
o, h, l, c = (pd.to_numeric(view[k]) for k in ("open", "high", "low", "close"))
fig = plt.figure(figsize=(10, 7.2))
grid = fig.add_gridspec(3, 1, height_ratios=[3, 1, 1.2], hspace=0.08)
ax1 = fig.add_subplot(grid[0])
for i, (op, hi, lo, cl) in enumerate(zip(o, h, l, c)):
    color = "#f23645" if cl >= op else "#089981"
    ax1.plot([i, i], [lo, hi], color=color, linewidth=0.8)
    ax1.add_patch(plt.Rectangle((i - 0.3, min(op, cl)), 0.6, abs(cl - op) or 0.01,
                               facecolor=color if cl < op else "white", edgecolor=color, linewidth=0.8))
ax1.plot(x, ma5.iloc[-90:].values, color="#f5a623", linewidth=1, label="MA5")
ax1.plot(x, ma20.iloc[-90:].values, color="#2962ff", linewidth=1, label="MA20")
ax1.legend(loc="upper left", fontsize=8, frameon=False)
ax1.set_title(f"{CODE} 贵州茅台 日线（近 90 个交易日，真实行情）", fontsize=11)
ax1.grid(alpha=0.2)
ax2 = fig.add_subplot(grid[1], sharex=ax1)
ax2.bar(x, pd.to_numeric(view["volume"]) / 100, color=["#f23645" if cl >= op else "#089981" for op, cl in zip(o, c)], width=0.7)
ax2.plot(x, pd.to_numeric(baseline).iloc[-90:].values / 100, color="#888", linewidth=0.8, label="20 日均量")
ax2.legend(loc="upper left", fontsize=7, frameon=False)
ax2.set_ylabel("成交量(手)", fontsize=8)
ax2.grid(alpha=0.2)
ax3 = fig.add_subplot(grid[2], sharex=ax1)
macd_view, sig_view = macd_line.iloc[-90:].values, signal.iloc[-90:].values
ax3.bar(x, macd_view - sig_view, color=["#f23645" if v >= 0 else "#089981" for v in macd_view - sig_view], width=0.6)
ax3.plot(x, macd_view, color="#b05ccd", linewidth=0.9, label="MACD")
ax3.plot(x, sig_view, color="#f5a623", linewidth=0.9, label="信号线")
ax3.axhline(0, color="#999", linewidth=0.5)
ax3.legend(loc="upper left", fontsize=7, frameon=False)
ax3.set_ylabel("MACD", fontsize=8)
ax3.grid(alpha=0.2)
ticks = list(range(0, 90, 15))
ax3.set_xticks(ticks)
ax3.set_xticklabels([view["date"].iloc[t].strftime("%m-%d") for t in ticks], fontsize=7)
ax1.tick_params(labelbottom=False)
ax2.tick_params(labelbottom=False)
fig.savefig("fig1_kline.png", dpi=160, bbox_inches="tight")
print("fig1 saved")

# ---- figure 2: abnormal volume ratio over time ----
fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(range(len(frame)), ratio.values, color="#2962ff", linewidth=0.7, label="量比（当日量 / 前 20 日均量）")
ax.axhline(2.5, color="#f5a623", linestyle="--", linewidth=0.9, label="异常放量阈值 2.5×")
idx = [i for i, v in enumerate(spike.values) if v]
ax.scatter(idx, ratio.values[idx], color="#f5a623", s=22, zorder=3)
for i in idx:
    ax.annotate(f"{ratio.iloc[i]:.1f}×", (i, ratio.iloc[i]), textcoords="offset points", xytext=(0, 5), fontsize=7, ha="center")
ax.legend(fontsize=8, frameon=False)
ax.set_title(f"{CODE} 近 {len(frame)} 个交易日量比与异常放量标记", fontsize=11)
ax.grid(alpha=0.2)
step = 25
ax.set_xticks(range(0, len(frame), step))
ax.set_xticklabels([frame["date"].iloc[t].strftime("%y-%m-%d") for t in range(0, len(frame), step)], fontsize=7)
fig.savefig("fig2_volume.png", dpi=160, bbox_inches="tight")
print("fig2 saved")

# ---- figure 3: RSI ----
fig, ax = plt.subplots(figsize=(10, 2.6))
ax.plot(range(len(frame)), rsi.values, color="#b05ccd", linewidth=0.8, label="RSI(14)")
ax.axhline(70, color="#f23645", linestyle="--", linewidth=0.8)
ax.axhline(30, color="#089981", linestyle="--", linewidth=0.8)
ax.fill_between(range(len(frame)), 30, 70, color="#888", alpha=0.06)
ax.set_ylim(0, 100)
ax.legend(fontsize=8, frameon=False)
ax.set_title(f"{CODE} RSI(14)，超买 70 / 超卖 30", fontsize=11)
ax.grid(alpha=0.2)
ax.set_xticks(range(0, len(frame), step))
ax.set_xticklabels([frame["date"].iloc[t].strftime("%y-%m-%d") for t in range(0, len(frame), step)], fontsize=7)
fig.savefig("fig3_rsi.png", dpi=160, bbox_inches="tight")
print("fig3 saved")
