from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

SHANGHAI = ZoneInfo("Asia/Shanghai")


def parse_published_at(value: str | None) -> pd.Timestamp | None:
    if not value:
        return None
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(parsed):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize(SHANGHAI)
    else:
        parsed = parsed.tz_convert(SHANGHAI)
    # A date without a clock time is treated conservatively as unavailable.
    if len(value.strip()) <= 10:
        return None
    return parsed


def filter_aligned_news(items: list[dict], anchor: datetime | pd.Timestamp,
                        lookback_days: int = 10, lambda_per_hour: float = 0.01) -> list[dict]:
    cutoff = pd.Timestamp(anchor)
    cutoff = cutoff.tz_localize(SHANGHAI) if cutoff.tzinfo is None else cutoff.tz_convert(SHANGHAI)
    eligible = []
    for item in items:
        published = parse_published_at(item.get("published_at"))
        if published is None or published > cutoff or published < cutoff - pd.Timedelta(days=lookback_days):
            continue
        age_hours = max(0.0, (cutoff - published).total_seconds() / 3600)
        eligible.append({**item, "pub_time": published.isoformat(), "age_hours": age_hours,
                         "age_weight": float(__import__("math").exp(-lambda_per_hour * age_hours))})
    return eligible


def alignment_self_test() -> dict:
    anchor = pd.Timestamp("2026-12-15 11:30", tz=SHANGHAI)
    cases = [
        ("2026-12-14 19:40", True), ("2026-12-15 09:00", True),
        ("2026-12-15 12:00", False), ("2026-12-15 16:00", False),
        ("2026-12-14", False),
    ]
    results = []
    for published, expected in cases:
        kept = bool(filter_aligned_news([{"published_at": published}], anchor, lookback_days=10))
        results.append({"published_at": published, "expected": expected, "actual": kept, "passed": kept == expected})
    return {"passed": all(row["passed"] for row in results), "cases": results}
