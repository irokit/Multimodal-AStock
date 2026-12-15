from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def summarize_paths(path_file: str | Path) -> dict:
    """Summarize genuine KiT outputs in an NPZ containing log_rets and cum_close_paths."""
    with np.load(path_file) as data:
        if not {"log_rets", "cum_close_paths"}.issubset(data.files):
            raise ValueError("KiT NPZ must contain log_rets and cum_close_paths")
        log_rets = np.asarray(data["log_rets"], dtype=float)
        close_paths = np.asarray(data["cum_close_paths"], dtype=float)
    if log_rets.ndim != 2 or close_paths.ndim != 2 or len(log_rets) != len(close_paths) or len(log_rets) < 2:
        raise ValueError("KiT arrays must be 2-D, have matching path counts, and include at least two paths")
    path_returns = log_rets.sum(axis=1)
    final_prices = close_paths[:, -1]
    q05, q25, q75, q95 = np.quantile(final_prices, [0.05, 0.25, 0.75, 0.95])
    return {"path_count": int(len(log_rets)), "mu_ret": float(path_returns.mean()),
            "sigma_vol": float(log_rets.std(axis=1, ddof=1).mean()),
            "p_up_kit": float((path_returns > 0).mean()), "q05": float(q05), "q25": float(q25),
            "q75": float(q75), "q95": float(q95), "source": str(path_file), "available": True}


def unavailable(reason: str) -> dict:
    return {"available": False, "reason": reason, "path_count": 0, "mu_ret": None,
            "sigma_vol": None, "p_up_kit": None, "q05": None, "q25": None, "q75": None, "q95": None}


def save_stats(stats: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
