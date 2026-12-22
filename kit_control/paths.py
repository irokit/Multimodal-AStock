"""Single place that resolves every path used by ``kit_control``.

Layout (all overridable by environment variables)::

    <repo>/third_party/KiT        KiT source (git submodule, pinned commit)
    <repo>/kit_control           this package
    <repo>/kit_runtime/          generated, git-ignored
        ckpt/                    KiT weights (HuggingFace: Lucifer744/KiT_model)
        data/                    market data (HuggingFace: Lucifer744/KiT_data_demo)
            context/             our context tables (regenerable, see fetch_context)
        results/                 backtest / smoke outputs
        context_adapter.pt       trained adapter checkpoint

Environment variables (all optional):

``KIT_SRC``        KiT source root        default ``<repo>/third_party/KiT``
``KIT_RUNTIME``    runtime root           default ``<repo>/kit_runtime``
``KIT_CKPT``       weights directory      default ``$KIT_RUNTIME/ckpt``
``KIT_DATA``       market data directory  default ``$KIT_RUNTIME/data``
``KIT_CONTEXT``    context tables         default ``$KIT_DATA/context``
``KIT_RESULTS``    experiment outputs     default ``$KIT_RUNTIME/results``
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name, "").strip()
    return Path(value).expanduser().resolve() if value else default


KIT_SRC = _env_path("KIT_SRC", REPO_ROOT / "third_party" / "KiT")
RUNTIME = _env_path("KIT_RUNTIME", REPO_ROOT / "kit_runtime")
CKPT_DIR = _env_path("KIT_CKPT", RUNTIME / "ckpt")
DATA_DIR = _env_path("KIT_DATA", RUNTIME / "data")
CONTEXT_DIR = _env_path("KIT_CONTEXT", DATA_DIR / "context")
RESULTS_DIR = _env_path("KIT_RESULTS", RUNTIME / "results")

MAIN_CKPT = CKPT_DIR / "step_market_284M" / "step_market_284M.pt"
ADAPTER_CKPT = RUNTIME / "context_adapter.pt"


def ensure_kit_importable() -> Path:
    """Put the KiT source root on ``sys.path`` so ``import kit_v1`` works."""
    if not KIT_SRC.exists():
        raise SystemExit(
            f"KiT source not found at {KIT_SRC}.\n"
            "Run: git submodule update --init --recursive")
    if str(KIT_SRC) not in sys.path:
        sys.path.insert(0, str(KIT_SRC))
    return KIT_SRC


def ensure_dirs() -> None:
    for path in (RUNTIME, CKPT_DIR, DATA_DIR, CONTEXT_DIR, RESULTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
