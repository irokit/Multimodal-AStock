#!/usr/bin/env python
"""Strict point-in-time query over the five market-context tables.

Every context table in ``data/context/`` carries an ``available_at`` timestamp:
the earliest moment the information could be known.  A snapshot at anchor ``T``
may only use records with ``available_at <= T`` (``merge_asof`` backward, exact
matches allowed).  Records that are not yet available are never read -- there is
no "nearest future row" fallback.

Group schema (must match ``ContextSpec.DEFAULT_GROUP_DIMS``)::

    macro    [4]: pmi_mfg_z, ppi_yoy_z, m2_yoy_z, lpr_1y_z
    industry [4]: ind_r1, ind_r5, ind_r20, ind_breadth
    policy   [5]: log1p of monetary / fiscal / industry / regulatory / geopolitical counts
    sentiment[3]: s_mean, s_std, s_p90   (cross-sectional stock-news tone)
    research_industry[4]: r_tone, r_dispersion, r_coverage, quality (slow consensus)

Each query returns ``features`` [20], ``mask`` [5] (1 = available),
``age`` [5] (days since the record became available) and ``quality`` [5].
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

if __package__ in (None, ""):  # run as a script: put the repo root on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kit_control.paths import (ADAPTER_CKPT, CKPT_DIR, CONTEXT_DIR, DATA_DIR,
                               MAIN_CKPT, RESULTS_DIR, RUNTIME, ensure_kit_importable)
ensure_kit_importable()

from kit_control.model.context_adapter import CONTEXT_GROUPS, ContextSpec  # noqa: E402

DAY_NS = 86_400 * 10**9

# group -> (file, [(column, output name)], quality column)
GROUP_TABLE: Dict[str, Tuple[str, List[Tuple[str, str]], str]] = {
    "macro": ("macro.parquet",
              [("pmi_mfg_z", "pmi_mfg_z"), ("ppi_yoy_z", "ppi_yoy_z"),
               ("m2_yoy_z", "m2_yoy_z"), ("lpr_1y_z", "lpr_1y_z")], "quality"),
    "industry": ("industry.parquet",
                 [("ind_r1", "ind_r1"), ("ind_r5", "ind_r5"),
                  ("ind_r20", "ind_r20"), ("ind_breadth", "ind_breadth")], "quality"),
    "policy": ("policy.parquet",
               [("cat_monetary", "cat_monetary"), ("cat_fiscal", "cat_fiscal"),
                ("cat_industry", "cat_industry"), ("cat_regulatory", "cat_regulatory"),
                ("cat_geopolitical", "cat_geopolitical")], "quality"),
    "sentiment": ("sentiment.parquet",
                  [("s_mean", "s_mean"), ("s_std", "s_std"), ("s_p90", "s_p90")], "quality"),
    "research_industry": ("research_industry.parquet",
                  [("r_tone_delta", "r_tone_delta"),
                   ("r_dispersion_delta", "r_dispersion_delta"),
                   ("r_coverage_surprise", "r_coverage_surprise"),
                   ("quality", "r_quality")], "quality"),
}

# policy counts are raw event counts; squash them like the other groups
_LOG_SQUASH_GROUPS = {"policy"}


class PitContext:
    """Point-in-time lookup of the four context groups at an arbitrary anchor.

    ``groups`` restricts which groups are loaded; excluded groups are always
    reported as unavailable (mask 0, zero features) so the 16-dim schema stays
    unchanged and old adapter checkpoints remain loadable.
    """

    def __init__(self, context_dir: Path, verbose: bool = False,
                 groups: Optional[Sequence[str]] = None,
                 spec: Optional[ContextSpec] = None):
        self.context_dir = Path(context_dir)
        self.spec = spec if spec is not None else ContextSpec()
        active = set(self.spec.active_groups)
        if isinstance(groups, str):
            groups = [g.strip() for g in groups.split(",") if g.strip()]
        self.groups = None if groups is None else {g for g in groups if g in active}
        self.tables: Dict[str, dict] = {}
        for group, (filename, columns, quality_col) in GROUP_TABLE.items():
            if group not in active:
                continue
            if self.groups is not None and group not in self.groups:
                continue
            path = self.context_dir / filename
            if not path.exists():
                if verbose:
                    print(f"[pit] missing {path} -> group {group} always masked")
                continue
            df = pd.read_parquet(path)
            avail = pd.to_datetime(df["available_at"], errors="coerce")
            keep = avail.notna()
            df, avail = df.loc[keep].copy(), avail[keep]
            feats = np.zeros((len(df), len(columns)), dtype=np.float32)
            for j, (src, _) in enumerate(columns):
                if src not in df.columns:
                    raise KeyError(f"{filename} lacks column {src}")
                values = pd.to_numeric(df[src], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                if group in _LOG_SQUASH_GROUPS:
                    values = np.log1p(np.maximum(values, 0.0))
                feats[:, j] = values.astype(np.float32)
            order = np.argsort(avail.to_numpy(dtype="datetime64[ns]"))
            quality = (pd.to_numeric(df[quality_col], errors="coerce").fillna(1.0)
                       .clip(0, 1).to_numpy(dtype=np.float32) if quality_col in df else
                       np.ones(len(df), dtype=np.float32))
            self.tables[group] = {
                "ts": avail.to_numpy(dtype="datetime64[ns]")[order].astype("int64"),
                "features": feats[order],
                "quality": quality[order],
                "feature_names": [dst for _, dst in columns],
                "n": int(len(df)),
            }
        if spec is not None:
            self.spec = spec
        else:
            self.spec = ContextSpec(
                group_dims={g: len(self.tables[g]["feature_names"]) if g in self.tables else 0
                            for g in CONTEXT_GROUPS},
                feature_names={g: t["feature_names"] for g, t in self.tables.items()})

    # ------------------------------------------------------------------ query
    def query(self, anchor) -> Dict[str, np.ndarray]:
        """Return features/mask/age/quality for one anchor (never reads the future)."""
        anchor_ns = int(pd.Timestamp(anchor).value)
        n_groups = len(self.spec.active_groups)
        mask = np.zeros(n_groups, dtype=np.float32)
        age = np.zeros(n_groups, dtype=np.float32)
        quality = np.zeros(n_groups, dtype=np.float32)
        features = np.zeros(self.spec.total_dim, dtype=np.float32)
        slices = self.spec.slices()
        for gi, group in enumerate(self.spec.active_groups):
            table = self.tables.get(group)
            if table is None:
                continue
            pos = int(np.searchsorted(table["ts"], anchor_ns, side="right")) - 1
            if pos < 0:                      # nothing published yet at this anchor
                continue
            available_ns = int(table["ts"][pos])
            if available_ns > anchor_ns:     # defensive; searchsorted already guarantees
                raise AssertionError("future context leaked into the anchor")
            features[slices[group]] = table["features"][pos]
            mask[gi] = 1.0
            age[gi] = float((anchor_ns - available_ns) / DAY_NS)
            quality[gi] = float(table["quality"][pos])
        return {"features": features, "mask": mask, "age": age, "quality": quality}

    def available_at_of(self, group: str, anchor) -> Optional[pd.Timestamp]:
        """Timestamp of the record a query would use (for audits/tests)."""
        table = self.tables.get(group)
        if table is None:
            return None
        pos = int(np.searchsorted(table["ts"], int(pd.Timestamp(anchor).value), side="right")) - 1
        if pos < 0:
            return None
        return pd.Timestamp(int(table["ts"][pos]))

    def coverage(self, anchors: List) -> dict:
        out = {g: 0 for g in self.spec.active_groups}
        for a in anchors:
            m = self.query(a)["mask"]
            for gi, g in enumerate(self.spec.active_groups):
                out[g] += int(m[gi])
        n = max(1, len(anchors))
        return {g: round(v / n, 3) for g, v in out.items()}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="PIT context coverage probe")
    ap.add_argument("--context-dir", type=Path, default=CONTEXT_DIR)
    ap.add_argument("--anchors", default="2025-01-06,2025-06-02,2026-01-05,2026-03-09,2026-12-15")
    args = ap.parse_args()
    pit = PitContext(args.context_dir, verbose=True)
    rows = []
    for a in args.anchors.split(","):
        q = pit.query(pd.Timestamp(a) + pd.Timedelta(hours=15))
        rows.append({"anchor": a, "mask": q["mask"].tolist(),
                     "age": np.round(q["age"], 1).tolist(),
                     "features": np.round(q["features"], 3).tolist()})
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
