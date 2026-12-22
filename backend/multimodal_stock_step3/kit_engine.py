from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from kit_control.scale_calibration import ScaleCalibrator  # noqa: E402,F401


def _load(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        if not {"log_rets", "cum_close_paths"}.issubset(data.files):
            raise ValueError("KiT NPZ must contain log_rets and cum_close_paths")
        log_rets = np.asarray(data["log_rets"], dtype=float)
        close_paths = np.asarray(data["cum_close_paths"], dtype=float)
    if log_rets.ndim != 2 or close_paths.ndim != 2 or len(log_rets) != len(close_paths) or len(log_rets) < 2:
        raise ValueError("KiT arrays must be 2-D, have matching path counts, and include at least two paths")
    return log_rets, close_paths


def apply_terminal_scale(log_rets: np.ndarray, close_paths: np.ndarray,
                         scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Apply center-preserving terminal scale to cumulative *return* paths.

    ``kit_bridge.convert_kit_npz`` stores ``cum_close_paths`` as ``prev_close *
    exp(cumsum(log_rets))``.  Scaling therefore multiplies each path's entire
    cumulative-return path by the terminal factor, which leaves the median
    terminal return unchanged but widens/narrows the ensemble.

    scale=1.0 returns bit-identical inputs.
    """
    scale = float(scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"scale must be finite and positive, got {scale}")
    if scale == 1.0:
        return log_rets, close_paths
    lr = np.asarray(log_rets, dtype=np.float64)
    prices = np.asarray(close_paths, dtype=np.float64)
    if lr.ndim != 2 or prices.ndim != 2 or prices.shape[0] != lr.shape[0] or prices.shape[1] != lr.shape[1] + 1:
        raise ValueError("close_paths must be [K, Lh+1] and log_rets [K, Lh]")
    terminals = lr.sum(axis=1)
    center = float(np.median(terminals))
    scaled_terminals = center + scale * (terminals - center)
    factor = np.where(np.abs(terminals) > 1e-12, scaled_terminals / terminals, 1.0)
    scaled_lr = lr * factor[:, None]
    anchor = prices[:, :1]
    scaled_prices = np.concatenate(
        [anchor, anchor * np.exp(np.cumsum(scaled_lr, axis=1))], axis=1)
    return scaled_lr, scaled_prices


def distribution_stats(log_rets: np.ndarray, close_paths: np.ndarray) -> dict:
    """Distribution metrics defined in the implementation plan §4.4.

    Uses terminal cumulative log return for CRPS-like score, pointwise 90%
    interval coverage over the path, up-path Brier, and tail quantiles.
    """
    path_returns = log_rets.sum(axis=1)
    finals = close_paths[:, -1]
    q05, q25, q50, q75, q95 = np.quantile(finals, [0.05, 0.25, 0.5, 0.75, 0.95])
    # empirical CRPS of terminal return vs the ensemble median proxy
    med = float(np.median(path_returns))
    crps = float(np.mean(np.abs(path_returns - med)) - 0.5 * np.mean(
        np.abs(path_returns[:, None] - path_returns[None, :])))
    # 90% interval coverage over all horizons using anchor-close path
    lo = np.quantile(close_paths, 0.05, axis=0)
    hi = np.quantile(close_paths, 0.95, axis=0)
    coverage = float(np.mean((close_paths >= lo) & (close_paths <= hi)))
    return {"crps_terminal": crps, "interval90_coverage": coverage,
            "interval90_width_mean": float(np.mean(hi - lo)),
            "final_q50": float(q50), "tail_q05": float(q05), "tail_q95": float(q95),
            "up_brier": float(np.mean(((path_returns > 0).astype(float) - 0.5) ** 2))}


def summarize_paths(path_file: str | Path, scale: float = 1.0) -> dict:
    """Summarize genuine KiT outputs in an NPZ containing log_rets and cum_close_paths."""
    log_rets, close_paths = _load(path_file)
    if scale != 1.0:
        log_rets, close_paths = apply_terminal_scale(log_rets, close_paths, scale)
    path_returns = log_rets.sum(axis=1)
    final_prices = close_paths[:, -1]
    q05, q25, q75, q95 = np.quantile(final_prices, [0.05, 0.25, 0.75, 0.95])
    stats = {"path_count": int(len(log_rets)), "mu_ret": float(path_returns.mean()),
             "sigma_vol": float(log_rets.std(axis=1, ddof=1).mean()),
             "p_up_kit": float((path_returns > 0).mean()), "q05": float(q05), "q25": float(q25),
             "q75": float(q75), "q95": float(q95), "source": str(path_file), "available": True}
    # extra distribution metrics (non-breaking addition)
    stats.update(distribution_stats(log_rets, close_paths))
    # provenance metadata if present
    try:
        with np.load(path_file, allow_pickle=False) as d:
            if "meta" in d.files:
                stats["meta"] = json.loads(str(d["meta"]))
    except Exception:
        pass
    return stats


def unavailable(reason: str) -> dict:
    return {"available": False, "reason": reason, "path_count": 0, "mu_ret": None,
            "sigma_vol": None, "p_up_kit": None, "q05": None, "q25": None,
            "q75": None, "q95": None, "crps_terminal": None,
            "interval90_coverage": None, "interval90_width_mean": None}


def save_stats(stats: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
