from datetime import datetime, timezone
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from app.market_data import MarketData
from app.control_calendar import calendar_endpoint, day_detail_endpoint, text_trace_endpoint
from app.models import Health, History, Quote, SearchResult, StockIntelFetchRequest, StockIntelList
from app.stock_intel import fetch_and_store, list_stock_intel

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
market_data = MarketData()
app = FastAPI(title="StockPulse API", version="1.0.0", description="A-share market data and technical indicators.")
origins = [value.strip() for value in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if value.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])


@app.on_event("startup")
def start_scheduler() -> None:
    """启动后台定时抓取，可通过环境变量关闭。"""
    if os.getenv("INTEL_SCHEDULER_ENABLED", "1").lower() in {"0", "false", "off"}:
        return
    try:
        from app import scheduler

        scheduler.start()
    except Exception as error:  # noqa: BLE001 - 调度器异常不应阻断服务启动
        import logging

        logging.getLogger("stockpulse.scheduler").warning("定时抓取启动失败：%s", error)


@app.on_event("shutdown")
def stop_scheduler() -> None:
    try:
        from app import scheduler

        scheduler.shutdown()
    except Exception:  # noqa: BLE001 - 关闭阶段忽略异常
        pass


@app.get("/api/v1/health", response_model=Health, tags=["system"])
def health():
    return Health(data_mode=market_data.mode, timestamp=datetime.now(timezone.utc))


@app.get("/api/v1/stocks/search", response_model=SearchResult, tags=["stocks"])
def search(q: str = Query(default="", max_length=80)):
    return SearchResult(items=market_data.search(q))


@app.get("/api/v1/stocks/{symbol}/quote", response_model=Quote, tags=["stocks"])
def quote(symbol: str):
    if not symbol.strip() or len(symbol) > 24:
        raise HTTPException(status_code=422, detail="symbol must contain 1 to 24 characters")
    return market_data.quote(symbol)


@app.get("/api/v1/stocks/{symbol}/history", response_model=History, tags=["stocks"])
def history(symbol: str, range: str = Query(default="1M", pattern="^(1M|3M|1Y)$"), frequency: str = Query(default="daily", pattern="^(daily|intraday)$")):
    if not symbol.strip() or len(symbol) > 24:
        raise HTTPException(status_code=422, detail="symbol must contain 1 to 24 characters")
    points, is_mock = market_data.history(symbol, range, frequency)
    return History(symbol=symbol.upper(), range=range, points=points, is_mock=is_mock, frequency=frequency)


@app.get("/api/v1/stocks/{symbol}/flow", tags=["stocks"])
def stock_flow(symbol: str):
    if not symbol.strip() or len(symbol) > 24:
        raise HTTPException(status_code=422, detail="symbol must contain 1 to 24 characters")
    return market_data.flow(market_data._code(symbol))


@app.get("/api/v1/market/comparison", tags=["market"])
def market_comparison():
    return market_data.comparison()


@app.get("/api/v1/control-calendar", tags=["market"])
def control_calendar():
    """A/B/C 三阶段内生控制数据的按日分布（本地 PIT 快照）。"""
    return calendar_endpoint()


@app.get("/api/v1/control-calendar/{day}", tags=["market"])
def control_calendar_day(day: str, stage: str = Query(default="all", pattern="^(A|B|C|all)$")):
    """某个日历日期在指定 A/B/C 阶段下的实际记录明细。"""
    return day_detail_endpoint(day, stage)


@app.get("/api/v1/control-calendar/{day}/text-trace", tags=["market"])
def control_calendar_text_trace(day: str, stock_code: str = Query(min_length=6, max_length=6), anchor: str | None = Query(default=None), limit: int = Query(default=50, ge=1, le=200)):
    """查看某个个股情绪 S 背后的原文与 FinBERT 概率。"""
    return text_trace_endpoint(day, stock_code, anchor, limit)


@app.get("/api/v1/intel/scheduler", tags=["A-share intel"])
def scheduler_status():
    """返回定时抓取任务的当前状态与最近一轮结果。"""
    from app import scheduler

    return scheduler.status()


@app.post("/api/v1/intel/fetch", tags=["A-share intel"])
def fetch_intel(request: StockIntelFetchRequest):
    if not 1 <= request.limit <= 50:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 50")
    return fetch_and_store(request.query, request.limit, request.source)


@app.get("/api/v1/intel", response_model=StockIntelList, tags=["A-share intel"])
def get_intel(
    query: str = Query(min_length=1, max_length=24),
    source: str = Query(default="all", pattern="^(all|announcement|hot_post|search)$"),
    sort: str = Query(default="time", pattern="^(time|hot)$"),
    limit: int = Query(default=50, ge=1, le=100),
):
    return list_stock_intel(query, limit, source, sort)
