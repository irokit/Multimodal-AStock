export type Stock = { symbol: string; name: string; market: string; exchange: string }
export type Quote = Stock & { price: number; change: number; change_pct: number; open: number; high: number; low: number; prev_close: number; volume: number; turnover: number | null; source: "sina" | "daily"; timestamp: string }
export type Point = { time: number | string; open: number; high: number; low: number; close: number; volume: number; ma5?: number; ma20?: number; macd?: number; signal?: number; rsi14?: number; volume_ratio?: number | null; change_pct?: number | null; abnormal_volume?: boolean; price_limit?: 'limit_up' | 'limit_down' | null }
export type MarketFlow = { inflow: number; outflow: number; net: number; window_bars: number; method: string; as_of: string }
export type MarketComparison = {
  indices: { symbol: string; name: string; price: number; change_pct: number }[]
  sectors: { name: string; change_pct: number; turnover: number }[]
  as_of: string
}
export type Period = '1M' | '3M' | '1Y'
export type StockIntelItem = { id: number; stock_code: string; source: string; title: string; raw_content: string; clean_content: string; url: string; published_at: string; fetched_at: string; author: string; heat_score: number }
export type IntelKind = 'announcement' | 'hot_post' | 'search'
export type IntelSort = 'time' | 'hot'
const base = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '')

async function get<T>(path: string): Promise<T> {
  const response = await fetch(`${base}${path}`, { signal: AbortSignal.timeout(25_000) })
  if (!response.ok) throw new Error(`行情接口返回 ${response.status}`)
  return await response.json() as T
}

export const api = {
  search: (q: string) => get<{ items: Stock[] }>(`/api/v1/stocks/search?q=${encodeURIComponent(q)}`),
  quote: (symbol: string) => get<Quote>(`/api/v1/stocks/${encodeURIComponent(symbol)}/quote`),
  history: (symbol: string, period: Period, frequency: 'daily' | 'intraday' = 'daily') => get<{ points: Point[]; is_mock: boolean; frequency: string }>(`/api/v1/stocks/${encodeURIComponent(symbol)}/history?range=${period}&frequency=${frequency}`),
  flow: (symbol: string) => get<MarketFlow>(`/api/v1/stocks/${encodeURIComponent(symbol)}/flow`),
  comparison: () => get<MarketComparison>('/api/v1/market/comparison'),
  intel: (query: string, source: IntelKind, sort: IntelSort = 'time') => get<{ total: number; items: StockIntelItem[] }>(`/api/v1/intel?query=${encodeURIComponent(query)}&source=${source}&sort=${sort}`),
  async fetchIntel(query: string, source: IntelKind) {
    const response = await fetch(`${base}/api/v1/intel/fetch`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ query, source, limit: 20 }) })
    if (!response.ok) {
      const detail = await response.json().catch(() => null) as { detail?: string } | null
      const error = new Error(detail?.detail ?? `资讯接口返回 ${response.status}`) as Error & { status?: number }
      // 404 表示该股票在此数据源下没有记录，属于正常结果。
      error.status = response.status
      throw error
    }
    return await response.json() as { query: string; fetched: number; inserted: number; skipped: number }
  },
}
