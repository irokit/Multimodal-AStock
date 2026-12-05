"""Scheduled background fetching for the off-exchange intelligence pipeline.

The scheduler walks a watch list of stock codes and refreshes every enabled
source on a fixed interval. Results land in the same SQLite table as manual
fetches, so the front end reads them without any extra plumbing.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone

from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import HTTPException

from app.stock_intel import fetch_and_store

logger = logging.getLogger("stockpulse.scheduler")

# 默认关注列表，可在环境变量里用逗号分隔覆盖。
DEFAULT_WATCHLIST = ("600519", "300750", "000001", "002594")
# 默认启用的数据源，搜索源依赖博查密钥，未配置时会被自动跳过。
DEFAULT_SOURCES = ("announcement", "hot_post", "search")
_scheduler: BackgroundScheduler | None = None
_last_runs: list[dict] = []


def watchlist() -> tuple[str, ...]:
    raw = os.getenv("INTEL_WATCHLIST", "").strip()
    if not raw:
        return DEFAULT_WATCHLIST
    codes = tuple(part.strip() for part in raw.split(",") if part.strip())
    return codes or DEFAULT_WATCHLIST


def enabled_sources() -> tuple[str, ...]:
    raw = os.getenv("INTEL_SOURCES", "").strip()
    if not raw:
        return DEFAULT_SOURCES
    sources = tuple(part.strip() for part in raw.split(",") if part.strip())
    return sources or DEFAULT_SOURCES


def interval_minutes() -> int:
    try:
        value = int(os.getenv("INTEL_INTERVAL_MINUTES", "30"))
    except ValueError:
        return 30
    return max(value, 1)


def run_once() -> list[dict]:
    """对关注列表跑一轮全源抓取，返回每只股票的结果摘要。"""
    results: list[dict] = []
    for code in watchlist():
        for source in enabled_sources():
            try:
                outcome = fetch_and_store(code, 20, source)
                results.append({"code": code, "source": source, "status": "ok", **outcome})
            except HTTPException as error:
                # 404 表示该股票在此数据源下没有记录，属于正常情况。
                status = "empty" if error.status_code == 404 else "error"
                detail = error.detail if status == "empty" else str(error.detail)
                results.append({"code": code, "source": source, "status": status, "detail": detail})
                if status == "error":
                    logger.warning("抓取 %s / %s 失败：%s", code, source, error.detail)
            except Exception as error:  # noqa: BLE001 - 单个源失败不应中断整轮任务
                results.append({"code": code, "source": source, "status": "error", "detail": str(error)})
                logger.warning("抓取 %s / %s 失败：%s", code, source, error)
    _last_runs.clear()
    _last_runs.extend(results)
    return results


def status() -> dict:
    """供前端展示调度器当前状态。"""
    return {
        "running": _scheduler is not None and _scheduler.running,
        "interval_minutes": interval_minutes(),
        "watchlist": list(watchlist()),
        "sources": list(enabled_sources()),
        "last_run_at": datetime.now(timezone.utc).isoformat() if _last_runs else "",
        "last_results": list(_last_runs[-20:]),
    }


def start() -> BackgroundScheduler:
    """启动后台调度器，已启动时直接返回现有实例。"""
    global _scheduler
    if _scheduler is not None and _scheduler.running:
        return _scheduler
    _scheduler = BackgroundScheduler(timezone="Asia/Shanghai")
    _scheduler.add_job(
        run_once,
        trigger="interval",
        minutes=interval_minutes(),
        id="intel_refresh",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    _scheduler.start()
    logger.info("场外信息定时抓取已启动，间隔 %d 分钟，关注 %s", interval_minutes(), ", ".join(watchlist()))
    return _scheduler


def shutdown() -> None:
    global _scheduler
    if _scheduler is not None and _scheduler.running:
        _scheduler.shutdown(wait=False)
    _scheduler = None
