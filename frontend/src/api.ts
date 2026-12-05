export type Stock = { symbol: string; name: string; market: string; exchange: string }
export type Quote = Stock & { price: number; change: number; change_pct: number; open: number; high: number; low: number; prev_close: number; volume: number; turnover: number; is_mock: boolean; timestamp: string }
export type Point = { time: number | string; open: number; high: number; low: number; close: number; volume: number }
export type Period = '1M' | '3M' | '1Y'
export type StockIntelItem = { id: number; stock_code: string; source: string; title: string; raw_content: string; clean_content: string; url: string; published_at: string; fetched_at: string; author: string; heat_score: number }
export type IntelSort = 'time' | 'hot'
const base = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '')

async function get<T>(path: string): Promise<T> {
  const response = await fetch(`${base}${path}`)
  if (!response.ok) throw new Error(`行情接口返回 ${response.status}`)
  return await response.json() as T
}

export const api = {
  search: (q: string) => get<{ items: Stock[] }>(`/api/v1/stocks/search?q=${encodeURIComponent(q)}`),
  quote: (symbol: string) => get<Quote>(`/api/v1/stocks/${encodeURIComponent(symbol)}/quote`),
  history: (symbol: string, period: Period) => get<{ points: Point[]; is_mock: boolean }>(`/api/v1/stocks/${encodeURIComponent(symbol)}/history?range=${period}`),
  intel: (query: string, source: 'announcement' | 'hot_post', sort: IntelSort = 'time') => get<{ total: number; items: StockIntelItem[] }>(`/api/v1/intel?query=${encodeURIComponent(query)}&source=${source}&sort=${sort}`),
  async fetchIntel(query: string, source: 'announcement' | 'hot_post') {
    const response = await fetch(`${base}/api/v1/intel/fetch`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ query, source, limit: 20 }) })
    if (!response.ok) {
      const detail = await response.json().catch(() => null) as { detail?: string } | null
      throw new Error(detail?.detail ?? `资讯接口返回 ${response.status}`)
    }
    return await response.json() as { query: string; fetched: number; inserted: number; skipped: number }
  },
}
