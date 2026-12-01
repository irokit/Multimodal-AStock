from datetime import datetime, timezone
import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from app.market_data import MarketData
from app.models import Health, History, Quote, SearchResult

load_dotenv()
mode = os.getenv("DATA_SOURCE", "mock").lower()
market_data = MarketData(mode)
app = FastAPI(title="StockPulse API", version="1.0.0", description="Stock and index quotes with deterministic mock fallback.")
origins = [value.strip() for value in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if value.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET"], allow_headers=["*"])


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
