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

`is_mock` 在使用 Mock 或实时提供方回退时为 `true`，连接到真实提供方成功时为 `false`。

## `GET /api/v1/stocks/{symbol}/history?range=1M|3M|1Y`

默认 `range=1M`。历史点为按时间升序排列的 `YYYY-MM-DD` 日期字符串，可直接传给 Lightweight Charts。可选周期为 `1M`、`3M`、`1Y`。

```json
{
  "symbol":"000001","range":"3M","is_mock":true,
  "points":[{"time":"2026-11-25","open":3370.0,"high":3390.0,"low":3360.0,"close":3386.79,"volume":1200000}]
}
```

非法周期返回 HTTP 422；任意非空代码均可请求，Mock 适配器会按代码生成确定性演示走势。
