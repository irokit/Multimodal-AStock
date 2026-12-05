# Stock Pulse API 契约

API 前缀：`/api/v1`。所有响应均为 UTF-8 JSON；行情数值使用 JSON number。FastAPI 会在 `/docs` 提供交互式 OpenAPI 文档。

## `GET /api/v1/health`

```json
{"status":"ok","data_mode":"mock","timestamp":"2026-11-25T03:00:00Z"}
```

## `GET /api/v1/stocks/search?q={query}`

`q` 支持内置代码和名称的大小写不敏感子串检索；留空时返回内置标的。未知代码仍可直接请求报价与历史数据。

```json
{"items":[{"symbol":"002910","name":"庄园牧场","market":"A股","exchange":"深交所"}]}
```

## `GET /api/v1/stocks/{symbol}/quote`

```json
{
  "symbol":"000001","name":"上证指数","market":"指数","exchange":"上交所",
  "price":3386.79,"change":12.5,"change_pct":0.37,"open":3370.0,"high":3390.0,
  "low":3360.0,"prev_close":3374.29,"volume":1200000,"turnover":12500000000,
  "is_mock":true,"timestamp":"2026-11-25T03:00:00Z"
}
```

`is_mock` 标记数据是否为本地生成的模拟行情，当前实现恒为 `true`。

## `GET /api/v1/stocks/{symbol}/history?range=1M|3M|1Y`

默认 `range=1M`。历史点为按时间升序排列的 `YYYY-MM-DD` 日期字符串，可直接传给 Lightweight Charts。可选周期为 `1M`、`3M`、`1Y`。

```json
{
  "symbol":"000001","range":"3M","is_mock":true,
  "points":[{"time":"2026-11-25","open":3370.0,"high":3390.0,"low":3360.0,"close":3386.79,"volume":1200000}]
}
```

非法周期返回 HTTP 422；任意非空代码均可请求，Mock 适配器会按代码生成确定性演示走势。

## `GET /api/v1/intel?query={code}&source={source}&sort={sort}&limit={limit}`

查询已入库的场外信息。`source` 可取 `all`、`announcement`、`hot_post`、`search`，默认 `all`；`sort` 可取 `time`、`hot`，默认 `time`；`limit` 取值 1 到 100。

```json
{
  "total": 2,
  "items": [
    {
      "id": 186,
      "stock_code": "600519",
      "source": "eastmoney_announcement",
      "title": "贵州茅台:贵州茅台2026年中期利润分配方案公告",
      "raw_content": "证券代码：600519 证券简称：贵州茅台 ...",
      "clean_content": "证券代码：600519 证券简称：贵州茅台 ...",
      "url": "https://data.eastmoney.com/notices/detail/600519/AN2026.html",
      "published_at": "2026-11-27 17:35",
      "fetched_at": "2026-12-05T12:15:56.692837+00:00",
      "author": "",
      "heat_score": 0
    }
  ]
}
```

`raw_content` 与 `clean_content` 同时保留，前者用于核对原始响应，后者用于展示。非法 `source` 或 `sort` 返回 HTTP 422。

## `POST /api/v1/intel/fetch`

抓取并入库。请求体为 `query`、`limit`、`source`，`source` 取值同上但不含 `all`。

```json
{ "query": "600519", "source": "announcement", "limit": 20 }
```

```json
{ "query": "600519", "fetched": 20, "inserted": 20, "skipped": 0 }
```

`inserted` 为本次新增条数，`skipped` 为命中去重规则而跳过的条数。重复调用同一组合时 `inserted` 为 0。

未配置 `BOCHA_API_KEY` 时请求 `search` 源返回 HTTP 503；目标股票在对应数据源没有记录时返回 HTTP 404。

## `GET /api/v1/intel/scheduler`

返回后台定时抓取任务的状态。

```json
{
  "running": true,
  "interval_minutes": 30,
  "watchlist": ["600519", "300750", "000001", "002594"],
  "sources": ["announcement", "hot_post", "search"],
  "last_run_at": "2026-12-05T12:00:00+00:00",
  "last_results": [{ "code": "600519", "source": "announcement", "status": "ok", "fetched": 20, "inserted": 3, "skipped": 17 }]
}
```
