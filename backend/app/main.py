from datetime import datetime, timezone
import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from app.market_data import MarketData
from app.models import Health, History, Quote, SearchResult, StockIntelFetchRequest, StockIntelList
from app.stock_intel import fetch_and_store, list_stock_intel

load_dotenv()
market_data = MarketData()
app = FastAPI(title="StockPulse API", version="1.0.0", description="Stock and index dashboard backed by deterministic mock data.")
origins = [value.strip() for value in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if value.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])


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
def history(symbol: str, range: str = Query(default="1M", pattern="^(1M|3M|1Y)$")):
    if not symbol.strip() or len(symbol) > 24:
        raise HTTPException(status_code=422, detail="symbol must contain 1 to 24 characters")
    points, is_mock = market_data.history(symbol, range)
    return History(symbol=symbol.upper(), range=range, points=points, is_mock=is_mock)


@app.post("/api/v1/intel/fetch", tags=["A-share intel"])
def fetch_intel(request: StockIntelFetchRequest):
    if not 1 <= request.limit <= 50:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 50")
    return fetch_and_store(request.query, request.limit, request.source)


@app.get("/api/v1/intel", response_model=StockIntelList, tags=["A-share intel"])
def get_intel(
    query: str = Query(min_length=1, max_length=24),
    source: str = Query(default="all", pattern="^(all|announcement|hot_post)$"),
    sort: str = Query(default="time", pattern="^(time|hot)$"),
    limit: int = Query(default=50, ge=1, le=100),
):
    return list_stock_intel(query, limit, source, sort)
