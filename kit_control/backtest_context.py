"""Shared PIT window construction and terminal-return helpers for KiT evaluations.

Uses the upstream ``kit_v1.infer.window.prepare_inference_window`` so that
normalisation, calendar conditioning and identity embedding IDs match the
official KiT inference path exactly.  ``terminal_log_returns`` converts sampled
5-channel feature paths into 20-day terminal log returns via the same robust
scale and soft-clip used by ``fit_stats``.

Strict PIT: ``build_window`` truncates history at ``anchor`` (inclusive) and
computes the realised target from the ``Lh`` bars immediately after ``anchor``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from kit_control.paths import ensure_kit_importable

ensure_kit_importable()

from kit_v1.data.normalize import DEFAULT_SOFT_CLIP_C, denormalize, stats_key  # noqa: E402
from kit_v1.infer.window import prepare_inference_window  # noqa: E402

CHANNELS = ("r_gap", "r_body", "r_up", "r_dn", "v")


def _sector_id(instrument: Optional[Dict]) -> int:
    if not isinstance(instrument, dict):
        return 0
    try:
        return int(instrument.get("sector_id", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _inst_id(instrument: Optional[Dict]) -> int:
    if not isinstance(instrument, dict):
        return 0
    try:
        return int(instrument.get("inst_id", 0) or 0)
    except (TypeError, ValueError):
        return 0


def build_window(cfg, args, code: str, anchor: pd.Timestamp, stats: Dict,
                 tdays, instrument: Optional[Dict] = None):
    """Return ``(win, realised, anchor)`` for one PIT 1d window, or ``None``."""
    Lc, Lh = cfg.data.window_for("1d")
    path = Path(args.data_root) / "ashare" / "1d" / f"{code}.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    ts = pd.DatetimeIndex(df["datetime"])
    pos = int(np.searchsorted(ts, pd.Timestamp(anchor)))
    if pos < Lc or pos + Lh >= len(df):
        return None
    # PIT: anchor must be a real bar; target window must lie entirely after it.
    if ts[pos] != pd.Timestamp(anchor):
        return None

    win = prepare_inference_window(
        df.iloc[:pos + 1],
        market="ashare",
        timescale="1d",
        Lc=Lc,
        Lh=Lh,
        stats=stats,
        soft_clip_c=DEFAULT_SOFT_CLIP_C,
        half_life_days=float(getattr(cfg.data, "vol_ema_half_life_days", 5.0)),
        end_ts=pd.Timestamp(anchor),
        sector_id=_sector_id(instrument),
        inst_id=_inst_id(instrument),
        trading_days=tdays,
    )
    close = pd.to_numeric(df["close"]).to_numpy(dtype=np.float64)
    realised = float(np.log(close[pos + Lh] / close[pos]))
    win["anchor"] = pd.Timestamp(anchor)
    return win, realised, pd.Timestamp(anchor)


def terminal_log_returns(paths: torch.Tensor, win: Dict, stats: Dict, cfg) -> np.ndarray:
    """Denormalise sampled [K, Lh, 5] paths and return terminal log returns [K]."""
    arr = paths.detach().cpu().numpy() if isinstance(paths, torch.Tensor) else np.asarray(paths)
    if arr.ndim != 3 or arr.shape[-1] != len(CHANNELS):
        raise ValueError(f"paths must be [K, Lh, 5], got {arr.shape}")
    scale = np.array([float(stats[stats_key("ashare", "1d", ch)]) for ch in CHANNELS],
                     dtype=np.float64)
    denorm = np.empty_like(arr, dtype=np.float64)
    for j, s in enumerate(scale):
        denorm[..., j] = denormalize(arr[..., j], float(s), c=DEFAULT_SOFT_CLIP_C)
    cum = np.cumsum(np.maximum(denorm[:, :, 0], 0.0) + denorm[:, :, 1], axis=1)
    return cum[:, -1]
