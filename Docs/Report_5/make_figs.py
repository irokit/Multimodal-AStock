"""Report 5 figures: generated strictly from stored experiment artifacts."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RES = ROOT / "kit_runtime" / "results"

FONT_PATH = HERE.parent / "Report_1" / "SimHei.ttf"
CN = FontProperties(fname=str(FONT_PATH)) if FONT_PATH.exists() else FontProperties()
rcParams["axes.unicode_minus"] = False


def _summary(tag):
    return json.loads((RES / tag / "fold0" / "summary.json").read_text())["summary"]["B"]


# ---------------------------------------------------------------- fig 1: pipeline
fig, ax = plt.subplots(figsize=(10.2, 4.0))
ax.set_xlim(0, 12)
ax.set_ylim(0, 4.6)
ax.axis("off")

boxes = [
    (0.3, 2.7, 2.3, 1.45, "场外文本 513,345 条\n公告评论/股吧/新闻/公告/研报", "#fff3e0"),
    (3.2, 2.7, 2.3, 1.45, "严格双锚点 PIT 对齐\n11:30 / 15:00，前向映射", "#e3f2fd"),
    (6.1, 2.7, 2.3, 1.45, "FinBERT 打分 + 事件聚合\n$s_k$ / $S$ / $I$ / $D$ / $A$", "#e8f5e9"),
    (9.0, 2.7, 2.7, 1.45, "指数记忆核 $\\tau=7$d\n横截面秩标准化", "#f3e5f5"),
    (0.3, 0.45, 3.4, 1.45, "盘面数据（Assignment 3）\n100 只 A 股 1d OHLCV\n近 20 日波动 / 量比 / 历史收益", "#eceff1"),
    (4.3, 0.45, 3.6, 1.45, "KiT 流匹配 DiT（284M）\n通道 A: AdaLN 宏观/行业/政策\n通道 B: $U[L_h,5]$ 逐 K 线控制", "#e3f2fd"),
    (8.5, 0.45, 3.2, 1.45, "20 日概率轨迹与综合研判\n12 条路径 / CRPS / 90% 区间\n上涨概率 / 情绪与风险指数", "#fff8e1"),
]
for x, y, w, h, txt, fc in boxes:
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor="#546e7a", linewidth=1.1))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.8,
            fontproperties=CN, color="#263238")

arrows = [
    (2.6, 3.42, 3.15, 3.42), (5.5, 3.42, 6.05, 3.42), (8.4, 3.42, 8.95, 3.42),
    (10.35, 2.65, 10.35, 1.95), (3.7, 1.18, 4.25, 1.18), (7.9, 1.18, 8.45, 1.18),
]
for x0, y0, x1, y1 in arrows:
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color="#455a64", lw=1.3,
                                connectionstyle="arc3,rad=0.0"))
ax.text(6.0, 4.38, "Assignment 2 文本情报  +  Assignment 3 盘面数据  →  Assignment 5 多模态个股研判",
        ha="center", va="center", fontsize=10.5, fontproperties=CN, fontweight="bold", color="#1a237e")
fig.savefig(HERE / "fig1_pipeline.png", dpi=170, bbox_inches="tight", facecolor="white")
plt.close(fig)


# ---------------------------------------------------------------- fig 2: memory kernel
tau_grid = np.linspace(0, 25, 300)
fig, ax = plt.subplots(figsize=(8.6, 3.0))
for tau, col, lab in [(2.0, "#90a4ae", r"$\tau=2$d"), (7.0, "#d32f2f", r"$\tau=7$d"),
                      (14.0, "#1976d2", r"$\tau=14$d"), (30.0, "#388e3c", r"$\tau=30$d")]:
    ax.plot(tau_grid, np.exp(-tau_grid / tau), color=col, linewidth=2.0 if tau == 7 else 1.3,
            label=lab)
ax.axhline(np.exp(-1), color="#d32f2f", linestyle=":", linewidth=1.0)
ax.axvline(7 * np.log(2), color="#d32f2f", linestyle=":", linewidth=1.0)
ax.text(7 * np.log(2) + 0.3, np.exp(-1) + 0.045, r"半衰期 $4.85$d ($\approx$ 10 个锚点)",
        fontsize=8.5, fontproperties=CN, color="#b71c1c")
ax.axhline(0.1, color="#78909c", linestyle="--", linewidth=0.9)
ax.text(17.0, 0.125, r"$w=0.1$：$\tau=7$d 持续 $16.1$d", fontsize=8.3,
        fontproperties=CN, color="#455a64")
ax.set_xlabel(r"滞后时间 $T-t_k$（日）", fontproperties=CN, fontsize=9)
ax.set_ylabel(r"记忆权重 $w_k=\exp(-(T-t_k)/\tau)$", fontproperties=CN, fontsize=9)
ax.set_xlim(0, 25)
ax.set_ylim(0, 1.04)
ax.grid(alpha=0.22)
ax.legend(loc="upper right", frameon=False, fontsize=8.5)
ax.set_title("严格 PIT 指数记忆核：单条文本在多个双锚点上的衰减轨迹",
             fontproperties=CN, fontsize=10.5)
fig.savefig(HERE / "fig2_memory_kernel.png", dpi=170, bbox_inches="tight", facecolor="white")
plt.close(fig)


# ---------------------------------------------------------------- fig 3: delta CRPS forest plot
rows = [
    (r"清洗（最新一条，小样本 91）", "V2_CLEAN_probe", "#78909c"),
    (r"记忆 $\tau=7$d（小样本 91）", "MEM7D_probe", "#90caf9"),
    (r"记忆 $\tau=14$d（小样本 91）", "MEM14D_probe_v2", "#90caf9"),
    (r"记忆 $\tau=30$d（小样本 91）", "MEM30D_probe", "#90caf9"),
    (r"自适应 3d$\to$14d（小样本 91）", "MEM_adapt_long_probe", "#90caf9"),
    (r"记忆 $\tau=7$d（全折 866）", "MEM7D_FULL", "#d32f2f"),
    (r"记忆 $\tau=30$d（全折 866）", "MEM30D_FULL", "#1976d2"),
    (r"自适应 3d$\to$14d（全折 866）", "MEM_ADAPT_LONG_FULL3", "#388e3c"),
]
vals = [(-_summary(t)["delta_crps"]["mean"], -_summary(t)["delta_crps"]["hi"],
         -_summary(t)["delta_crps"]["lo"]) for _, t, _ in rows]

fig, ax = plt.subplots(figsize=(9.2, 4.2))
ypos = np.arange(len(rows))[::-1]
for y, (lab, tag, col), (m, lo, hi) in zip(ypos, rows, vals):
    ax.plot([lo * 1e3, hi * 1e3], [y, y], color=col, linewidth=2.0 if tag == "MEM7D_FULL" else 1.3)
    ax.scatter([m * 1e3], [y], color=col, s=34 if tag == "MEM7D_FULL" else 24, zorder=3)
    ax.text(hi * 1e3 + 0.02, y, f"{m*1e3:+.3f}  [{lo*1e3:+.3f},{hi*1e3:+.3f}]",
            va="center", fontsize=7.6, color="#263238")
ax.axvline(0, color="#455a64", linewidth=1.0, linestyle="--")
ax.set_yticks(ypos)
ax.set_yticklabels([r[0] for r in rows], fontproperties=CN, fontsize=9)
ax.set_xlabel(r"$\Delta\mathrm{CRPS}\times10^3$（受控 $-$ 基线，正值表示改善；按交易日分块 bootstrap 95% CI）",
              fontproperties=CN, fontsize=8.8)
ax.set_xlim(-1.22, 1.00)
ax.grid(axis="x", alpha=0.22)
ax.set_title("不同文本记忆配置的样本外配对 CRPS 对比", fontproperties=CN, fontsize=10.8)
fig.savefig(HERE / "fig3_delta_crps.png", dpi=170, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("figures written to", HERE)
