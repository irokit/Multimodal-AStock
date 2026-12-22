"""Endogenous market-context control for KiT (Report 5).

KiT itself lives in ``third_party/KiT`` (git submodule, pinned commit) and is
imported as ``kit_v1``.  Everything in this package is *our* code: the context
adapter, the per-bar / ODE control channels, the context data sources, and the
training / backtest entry points.  Paths are resolved in :mod:`kit_control.paths`.
"""

__version__ = "0.1.0"
