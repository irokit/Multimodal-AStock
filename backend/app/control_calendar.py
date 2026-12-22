"""Aggregate endogenous-control data availability by calendar date.

The endpoint powers a dashboard calendar card showing where data exists for the
three Step-4 control stages:

* A: macro / industry / policy context
* B: per-stock sentiment, scored raw texts and sources
* C: derived event control table, represented here by the daily aggregated
  sentiment signal (CFG/ODE reuse the same event table and add no raw source)

All reads are local Parquet snapshots; dates are point-in-time anchor dates.
"""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from fastapi import HTTPException

try:
    from app.paths import DATA_DIR, CONTEXT_DIR
except ImportError:  # direct script usage
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from kit_control.paths import DATA_DIR, CONTEXT_DIR


def _daily_counts(path: Path, date_col: str, value: int = 1) -> Dict[str, int]:
    if not path.exists():
        return {}
    frame = pd.read_parquet(path, columns=[date_col])
    stamps = pd.to_datetime(frame[date_col], errors="coerce").dt.normalize()
    counts = stamps.value_counts()
    return {stamp.strftime("%Y-%m-%d"): int(value * n) for stamp, n in counts.items()}


def _merge(target: Dict[str, int], source: Dict[str, int]) -> None:
    for day, count in source.items():
        target[day] = target.get(day, 0) + count


def build_calendar_payload() -> Dict[str, Any]:
    context = Path(CONTEXT_DIR)
    series: Dict[str, Dict[str, int]] = {
        "macro": _daily_counts(context / "macro.parquet", "anchor_date"),
        "industry": _daily_counts(context / "industry.parquet", "anchor_date"),
        "policy": _daily_counts(context / "policy.parquet", "date"),
        "sentiment_daily": _daily_counts(context / "sentiment.parquet", "anchor_date"),
        "sentiment_per_stock": _daily_counts(context / "sentiment_per_stock.parquet", "anchor"),
        "sentiment_texts": _daily_counts(context / "sentiment_texts_scored.parquet", "published_at"),
        "sentiment_texts_no_ann": _daily_counts(context / "sentiment_texts_scored_before_announcements.parquet", "published_at"),
        "sentiment_per_stock_no_ann": _daily_counts(context / "sentiment_per_stock_before_announcements.parquet", "anchor"),
    }

    # Raw-text source breakdown for tooltips / stacked distribution.
    sources: Dict[str, Dict[str, int]] = {}
    texts_path = context / "sentiment_texts_scored.parquet"
    if texts_path.exists():
        raw = pd.read_parquet(texts_path, columns=["published_at", "source"])
        raw["day"] = pd.to_datetime(raw["published_at"], errors="coerce").dt.normalize()
        for source, group in raw.groupby("source"):
            sources[str(source)] = {
                day.strftime("%Y-%m-%d"): int(n)
                for day, n in group["day"].value_counts().items()
                if pd.notna(day)
            }
    no_ann_path = context / "sentiment_texts_scored_before_announcements.parquet"
    if no_ann_path.exists():
        raw = pd.read_parquet(no_ann_path, columns=["published_at", "source"])
        raw["day"] = pd.to_datetime(raw["published_at"], errors="coerce").dt.normalize()
        for source, group in raw.groupby("source"):
            key = f"no_ann:{source}"
            sources[key] = {
                day.strftime("%Y-%m-%d"): int(n)
                for day, n in group["day"].value_counts().items()
                if pd.notna(day)
            }
    # SQLite intel store is a small, live B-stage raw-material cache (currently
    # announcement / guba / web-search rows for dashboard inspection only).
    db_path = Path(__file__).resolve().parents[1] / "data" / "stock_intel.db"
    if db_path.exists():
        try:
            connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            try:
                rows = connection.execute(
                    "SELECT published_at, source FROM stock_intel WHERE published_at IS NOT NULL"
                ).fetchall()
            finally:
                connection.close()
            intel: Dict[str, int] = {}
            for published_at, source in rows:
                day = str(published_at)[:10]
                daily = intel.setdefault(day, 0)
                intel[day] = daily + 1
                key = f"intel:{source}"
                sources[key] = sources.get(key, {})
                sources[key][day] = sources[key].get(day, 0) + 1
            if intel:
                series["intel_store"] = intel
        except sqlite3.Error:
            pass

    stage_a: Dict[str, int] = {}
    for key in ("macro", "industry", "policy"):
        _merge(stage_a, series[key])
    stage_b: Dict[str, int] = {}
    _merge(stage_b, series["sentiment_daily"])
    _merge(stage_b, series["sentiment_per_stock"])
    stage_c: Dict[str, int] = {}
    _merge(stage_c, series["sentiment_daily"])

    def _summary(days: Dict[str, int]) -> Dict[str, Any]:
        years: Dict[str, int] = {}
        months: Dict[str, int] = {}
        for day, count in days.items():
            years[day[:4]] = years.get(day[:4], 0) + count
            months[day[:7]] = months.get(day[:7], 0) + count
        values = list(days.values())
        return {
            "days": len(days),
            "total": int(sum(values)),
            "peak": int(max(values)) if values else 0,
            "first": min(days) if days else None,
            "last": max(days) if days else None,
            "years": dict(sorted(years.items())),
            "months": dict(sorted(months.items())),
        }

    return {
        "updated_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
        "stages": {"A": stage_a, "B": stage_b, "C": stage_c},
        "series": series,
        "sources": sources,
        "summary": {
            "stages": {name: _summary(days) for name, days in
                       (("A", stage_a), ("B", stage_b), ("C", stage_c))},
            "series": {name: _summary(days) for name, days in series.items()},
            "sources": {name: _summary(days) for name, days in sources.items()},
        },
    }


def calendar_endpoint() -> Dict[str, Any]:
    try:
        return build_calendar_payload()
    except Exception as error:  # noqa: BLE001 - surface data errors to API layer
        raise HTTPException(status_code=500, detail=f"无法读取内生控制数据分布：{error}") from error

TEXT_SCORE_COLUMNS = [
    "stock_code", "published_at", "anchor", "title", "text", "source", "url",
    "p_pos", "p_neu", "p_neg", "s_k",
]


DETAIL_TABLES = {
    "macro": ("macro.parquet", "anchor_date"),
    "industry": ("industry.parquet", "anchor_date"),
    "policy": ("policy.parquet", "date"),
    "sentiment_daily": ("sentiment.parquet", "anchor_date"),
    "sentiment_per_stock": ("sentiment_per_stock.parquet", "anchor"),
    "sentiment_texts": ("sentiment_texts_scored.parquet", "anchor"),
    "sentiment_texts_no_ann": ("sentiment_texts_scored_before_announcements.parquet", "anchor"),
    "sentiment_per_stock_no_ann": ("sentiment_per_stock_before_announcements.parquet", "anchor"),
}

DETAIL_COLUMNS = {
    "macro": ["anchor_date", "available_at", "pmi_mfg_z", "pmi_mfg_chg", "ppi_yoy_z", "ppi_yoy_chg", "m2_yoy_z", "m2_yoy_chg", "social_financing_z", "social_financing_chg", "lpr_1y_z", "lpr_1y_chg", "quality"],
    "industry": ["anchor_date", "available_at", "ind_r1", "ind_r5", "ind_r20", "ind_vol20", "ind_breadth", "ind_dispersion", "n_industries", "quality"],
    "policy": ["date", "anchor_date", "available_at", "n_events", "confidence", "cat_monetary", "cat_fiscal", "cat_industry", "cat_regulatory", "cat_geopolitical", "source"],
    "sentiment_daily": ["anchor_date", "available_at", "s_mean", "s_std", "s_p10", "s_p50", "s_p90", "n_stocks", "n_news", "quality", "source"],
    "sentiment_per_stock": ["stock_code", "anchor", "S", "n_news", "disagreement", "title"],
    "sentiment_texts": TEXT_SCORE_COLUMNS,
    "sentiment_texts_no_ann": TEXT_SCORE_COLUMNS,
    "sentiment_per_stock_no_ann": ["stock_code", "anchor", "S", "n_news", "disagreement"],
}


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return None if pd.isna(value) else round(value, 6)
    if isinstance(value, (date, datetime, pd.Timestamp)):
        return str(value)[:19]
    return str(value)


def _json_records(frame: pd.DataFrame) -> List[Dict[str, Any]]:
    return [{key: _json_safe(value) for key, value in row.items()} for row in frame.to_dict("records")]


def build_day_detail(day: str, stage: str = "all") -> Dict[str, Any]:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
        raise HTTPException(status_code=422, detail="date must be YYYY-MM-DD")
    try:
        date.fromisoformat(day)
    except ValueError as error:
        raise HTTPException(status_code=422, detail="invalid calendar date") from error
    stage_keys: Dict[str, List[str]] = {
        "A": ["macro", "industry", "policy"],
        "B": ["sentiment_daily", "sentiment_per_stock", "sentiment_texts", "sentiment_texts_no_ann", "sentiment_per_stock_no_ann", "intel_store"],
        "C": ["sentiment_daily"],
        "all": list(DETAIL_TABLES) + ["intel_store"],
    }
    if stage not in stage_keys:
        raise HTTPException(status_code=422, detail="stage must be A/B/C/all")

    groups: Dict[str, Any] = {}
    context = Path(CONTEXT_DIR)
    for key in stage_keys[stage]:
        if key == "intel_store":
            db_path = Path(__file__).resolve().parents[1] / "data" / "stock_intel.db"
            if not db_path.exists():
                continue
            try:
                connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
                try:
                    rows = connection.execute(
                        "SELECT stock_code, source, title, url, published_at, heat_score "
                        "FROM stock_intel WHERE substr(published_at,1,10)=? ORDER BY published_at",
                        (day,),
                    ).fetchall()
                finally:
                    connection.close()
            except sqlite3.Error:
                continue
            items = [dict(zip(["stock_code", "source", "title", "url", "published_at", "heat_score"], row)) for row in rows]
            if items:
                groups[key] = {"count": len(items), "items": items}
            continue

        table, date_col = DETAIL_TABLES[key]
        path = context / table
        if not path.exists():
            continue
        columns = DETAIL_COLUMNS.get(key, [])
        frame = pd.read_parquet(path, columns=columns)
        stamps = pd.to_datetime(frame[date_col], errors="coerce")
        selected = frame[stamps.dt.strftime("%Y-%m-%d").eq(day)].copy()
        if selected.empty:
            continue
        selected = selected.sort_values(date_col).head(200)
        groups[key] = {"count": int(len(selected)), "items": _json_records(selected)}

    return {
        "date": day,
        "stage": stage,
        "total": sum(int(group["count"]) for group in groups.values()),
        "truncated": any(int(group["count"]) >= 200 for group in groups.values()),
        "groups": groups,
    }


def day_detail_endpoint(day: str, stage: str = "all") -> Dict[str, Any]:
    try:
        return build_day_detail(day, stage)
    except HTTPException:
        raise
    except Exception as error:  # noqa: BLE001 - surface data errors to API layer
        raise HTTPException(status_code=500, detail=f"无法读取当日数据明细：{error}") from error


def build_text_trace(day: str, stock_code: str, anchor: str | None = None, limit: int = 50) -> Dict[str, Any]:
    """Return raw texts and FinBERT probabilities behind a per-stock S value."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
        raise HTTPException(status_code=422, detail="date must be YYYY-MM-DD")
    if not re.fullmatch(r"\d{6}", stock_code):
        raise HTTPException(status_code=422, detail="stock_code must be 6 digits")
    context = Path(CONTEXT_DIR)
    traces: List[Dict[str, Any]] = []
    corpus_path = context / "sentiment_texts_scored.parquet"
    if corpus_path.exists():
        frame = pd.read_parquet(corpus_path, columns=TEXT_SCORE_COLUMNS)
        stamps = pd.to_datetime(frame["anchor"], errors="coerce").dt.strftime("%Y-%m-%d")
        selected = frame[(stamps == day) & (frame["stock_code"] == stock_code)]
        if anchor:
            selected = selected[pd.to_datetime(selected["anchor"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S") == anchor]
        selected = selected.sort_values("published_at").head(limit)
        traces.extend(_json_records(selected))
    return {
        "date": day,
        "stock_code": stock_code,
        "anchor": anchor,
        "count": len(traces),
        "formula": {
            "s_k": "p_pos - p_neg",
            "S": "mean(s_k) over all texts in this stock-day anchor",
            "disagreement": "sample std(s_k) over all texts in this stock-day anchor",
        },
        "items": traces,
    }


def text_trace_endpoint(day: str, stock_code: str, anchor: str | None = None, limit: int = 50) -> Dict[str, Any]:
    try:
        return build_text_trace(day, stock_code, anchor, limit)
    except HTTPException:
        raise
    except Exception as error:  # noqa: BLE001 - surface data errors to API layer
        raise HTTPException(status_code=500, detail=f"无法读取文本情绪溯源：{error}") from error
