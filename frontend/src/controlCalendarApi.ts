export type ControlStage = 'A' | 'B' | 'C'
export type ControlCalendarPayload = {
  updated_at: string
  stages: Record<ControlStage, Record<string, number>>
  series: Record<string, Record<string, number>>
  sources: Record<string, Record<string, number>>
  summary: {
    stages: Record<ControlStage, { days: number; total: number; peak: number; first: string | null; last: string | null; years: Record<string, number>; months: Record<string, number> }>
    series: Record<string, { days: number; total: number; peak: number; first: string | null; last: string | null; years: Record<string, number>; months: Record<string, number> }>
    sources: Record<string, { days: number; total: number; peak: number; first: string | null; last: string | null; years: Record<string, number>; months: Record<string, number> }>
  }
}

export type ControlDayDetail = {
  date: string
  stage: ControlStage | 'all'
  total: number
  truncated: boolean
  groups: Record<string, { count: number; items: Record<string, string | number | boolean | null>[] }>
}

const base = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '')

export async function fetchControlCalendar(signal?: AbortSignal): Promise<ControlCalendarPayload> {
  const response = await fetch(`${base}/api/v1/control-calendar`, { signal })
  if (!response.ok) throw new Error(`数据日历接口返回 ${response.status}`)
  return await response.json() as ControlCalendarPayload
}

export async function fetchControlDayDetail(day: string, stage: ControlStage, signal?: AbortSignal): Promise<ControlDayDetail> {
  const response = await fetch(`${base}/api/v1/control-calendar/${day}?stage=${stage}`, { signal })
  if (!response.ok) throw new Error(`当日明细接口返回 ${response.status}`)
  return await response.json() as ControlDayDetail
}

export type ControlTextTrace = {
  date: string
  stock_code: string
  anchor: string | null
  count: number
  formula: Record<string, string>
  items: Record<string, string | number | boolean | null>[]
}

export async function fetchControlTextTrace(day: string, stockCode: string, anchor?: string, signal?: AbortSignal): Promise<ControlTextTrace> {
  const params = new URLSearchParams({ stock_code: stockCode })
  if (anchor) params.set('anchor', anchor)
  const response = await fetch(`${base}/api/v1/control-calendar/${day}/text-trace?${params}`, { signal })
  if (!response.ok) throw new Error(`文本情绪溯源接口返回 ${response.status}`)
  return await response.json() as ControlTextTrace
}
