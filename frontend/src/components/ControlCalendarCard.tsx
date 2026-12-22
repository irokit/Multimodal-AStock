import { useEffect, useMemo, useState } from 'react'
import { createPortal } from 'react-dom'
import { fetchControlCalendar, fetchControlDayDetail, fetchControlTextTrace, type ControlStage, type ControlCalendarPayload, type ControlDayDetail, type ControlTextTrace } from '../controlCalendarApi'

const STAGE_META: Record<ControlStage, { title: string; subtitle: string; keys: string[] }> = {
  A: { title: 'A · AdaLN 宏观上下文', subtitle: '宏观 / 行业 / 政策', keys: ['macro', 'industry', 'policy'] },
  B: { title: 'B · 逐根事件嵌入', subtitle: '个股新闻 / 公告 / 研报', keys: ['sentiment_daily', 'sentiment_per_stock', 'sentiment_texts'] },
  C: { title: 'C · CFG / ODE 控制表', subtitle: '由个股情绪聚合的 [20,5] 控制表', keys: ['sentiment_daily'] },
}

const SERIES_LABEL: Record<string, string> = {
  macro: '宏观指标',
  industry: '行业指标',
  policy: '政策事件',
  sentiment_daily: '全市场情绪汇总',
  sentiment_per_stock: '个股情绪',
  sentiment_texts: '原始文本（含公告）',
  sentiment_texts_no_ann: '原始文本（纯新闻/研报）',
  sentiment_per_stock_no_ann: '个股情绪（纯新闻/研报）',
  intel_store: '实时资讯缓存',
  'eastmoney_announcement': '东方财富公告',
  'eastmoney_news': '东方财富新闻',
  'eastmoney_research': '东方财富研报',
  'no_ann:eastmoney_news': '纯新闻',
  'no_ann:eastmoney_research': '纯研报',
  'intel:eastmoney_announcement': '缓存公告',
  'intel:eastmoney_guba': '缓存股吧热帖',
  'intel:bocha_search': '缓存全网搜索',
}

const DETAIL_LABEL: Record<string, string> = {
  stock_code: '股票代码', published_at: '发布时间', anchor: 'PIT 锚点', anchor_date: '锚定日期',
  available_at: '可用时间', title: '标题', source: '来源', s_k: '情绪分', S: '个股情绪',
  n_news: '新闻数', disagreement: '分歧度', s_mean: '均值情绪', s_std: '情绪标准差',
  s_p10: '10% 分位', s_p50: '中位数', s_p90: '90% 分位', n_stocks: '股票数',
  quality: '质量', ind_r1: '1日收益', ind_r5: '5日收益', ind_r20: '20日收益',
  ind_vol20: '20日波动', ind_breadth: '广度', ind_dispersion: '离散度', n_industries: '行业数',
  n_events: '政策事件数', confidence: '置信度', cat_monetary: '货币', cat_fiscal: '财政',
  cat_industry: '产业', cat_regulatory: '监管', cat_geopolitical: '地缘',
  pmi_mfg_z: 'PMI', pmi_mfg_chg: 'PMI 变化', ppi_yoy_z: 'PPI', ppi_yoy_chg: 'PPI 变化',
  m2_yoy_z: 'M2', m2_yoy_chg: 'M2 变化', social_financing_z: '社融',
  social_financing_chg: '社融变化', lpr_1y_z: 'LPR', lpr_1y_chg: 'LPR 变化',
  url: '链接', heat_score: '热度', p_pos: 'P(正面)', p_neu: 'P(中性)', p_neg: 'P(负面)',
  text: '原文', content_hash: '内容哈希',
}

const WEEKDAYS = ['一', '二', '三', '四', '五', '六', '日']
const iso = (year: number, month: number, day: number) =>
  `${year}-${String(month + 1).padStart(2, '0')}-${String(day).padStart(2, '0')}`

function monthDays(year: number, month: number) {
  const first = new Date(year, month, 1)
  const offset = (first.getDay() + 6) % 7
  const total = new Date(year, month + 1, 0).getDate()
  return { offset, cells: [...Array(offset).fill(null), ...Array.from({ length: total }, (_, i) => i + 1)] }
}

type CellData = { count: number; series: Record<string, number> }

export function ControlCalendarCard() {
  const [payload, setPayload] = useState<ControlCalendarPayload | null>(null)
  const [error, setError] = useState('')
  const [stage, setStage] = useState<ControlStage>('B')
  const [year, setYear] = useState(2026)
  const [month, setMonth] = useState(11)
  const [selected, setSelected] = useState<string | null>(null)
  const [detail, setDetail] = useState<ControlDayDetail | null>(null)
  const [detailLoading, setDetailLoading] = useState(false)
  const [detailError, setDetailError] = useState('')
  const [trace, setTrace] = useState<ControlTextTrace | null>(null)
  const [traceLoading, setTraceLoading] = useState(false)
  const [traceError, setTraceError] = useState('')
  const [expandedRow, setExpandedRow] = useState<string | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    fetchControlCalendar(controller.signal)
      .then(data => { setPayload(data); setError(''); const latest = data.summary.stages.B.last; if (latest) { setYear(Number(latest.slice(0, 4))); setMonth(Number(latest.slice(5, 7)) - 1) } })
      .catch(reason => { if (reason?.name !== 'AbortError') setError(reason instanceof Error ? reason.message : '加载失败') })
    return () => controller.abort()
  }, [])

  useEffect(() => {
    if (!selected) return
    const controller = new AbortController()
    setDetail(null)
    setDetailError('')
    setTrace(null)
    setTraceError('')
    setExpandedRow(null)
    setDetailLoading(true)
    fetchControlDayDetail(selected, stage, controller.signal)
      .then(setDetail)
      .catch(reason => { if (reason?.name !== 'AbortError') setDetailError(reason instanceof Error ? reason.message : '加载失败') })
      .finally(() => { if (!controller.signal.aborted) setDetailLoading(false) })
    return () => controller.abort()
  }, [selected, stage])

  const toggleTrace = (rowKey: string, stockCode: string, anchor?: string) => {
    if (expandedRow === rowKey) {
      setExpandedRow(null)
      setTrace(null)
      setTraceError('')
      return
    }
    if (!selected) return
    const controller = new AbortController()
    setExpandedRow(rowKey)
    setTrace(null)
    setTraceError('')
    setTraceLoading(true)
    fetchControlTextTrace(selected, stockCode, anchor, controller.signal)
      .then(setTrace)
      .catch(reason => { if (reason?.name !== 'AbortError') setTraceError(reason instanceof Error ? reason.message : '加载失败') })
      .finally(() => { if (!controller.signal.aborted) setTraceLoading(false) })
  }

  useEffect(() => {
    if (!selected) return
    const close = (event: KeyboardEvent) => { if (event.key === 'Escape') setSelected(null) }
    document.addEventListener('keydown', close)
    return () => document.removeEventListener('keydown', close)
  }, [selected])

  const metric = useMemo(() => {
    if (!payload) return {} as Record<string, CellData>
    const map: Record<string, CellData> = {}
    const keys = STAGE_META[stage].keys
    for (const key of keys) {
      for (const [day, count] of Object.entries(payload.series[key] ?? {})) {
        map[day] ??= { count: 0, series: {} }
        map[day].count += count
        map[day].series[key] = count
      }
    }
    return map
  }, [payload, stage])

  const { offset, cells } = useMemo(() => monthDays(year, month), [year, month])
  const years = useMemo(() => {
    if (!payload) return []
    return Object.keys(payload.summary.stages[stage].years).map(Number).sort((a, b) => b - a)
  }, [payload, stage])
  const peak = Math.max(1, ...Object.values(metric).map(item => item.count))
  const monthTotal = cells.reduce((sum, day) => sum + (day ? metric[iso(year, month, day)]?.count ?? 0 : 0), 0)

  const shade = (count: number) => {
    if (!count) return 'empty'
    const level = Math.min(4, Math.max(1, Math.ceil((count / peak) * 4)))
    return `level-${level}`
  }

  return <section className="calendar-card">
    <header className="calendar-header">
      <div><h2>KiT 内生控制数据日历</h2><p>按 PIT 锚定日期标注 A / B / C 三阶段可用数据，点击日期查看原始记录</p></div>
      {payload && <span className="calendar-updated">更新于 {new Date(payload.updated_at).toLocaleString('zh-CN', { hour12: false })}</span>}
    </header>
    <div className="calendar-tabs" role="tablist" aria-label="控制阶段">
      {(Object.keys(STAGE_META) as ControlStage[]).map(key => <button key={key} role="tab" aria-selected={stage === key} className={stage === key ? 'current' : ''} onClick={() => { setStage(key); setSelected(null) }}>{STAGE_META[key].title}</button>)}
    </div>
    <div className="calendar-toolbar">
      <label>年份 <select value={year} onChange={event => { setYear(Number(event.target.value)); setSelected(null) }}>{years.map(item => <option key={item} value={item}>{item}</option>)}</select></label>
      <label>月份 <select value={month} onChange={event => { setMonth(Number(event.target.value)); setSelected(null) }}>{Array.from({ length: 12 }, (_, i) => <option key={i} value={i}>{i + 1} 月</option>)}</select></label>
      <span className="calendar-month-total">{STAGE_META[stage].subtitle} · 本月 {monthTotal.toLocaleString('zh-CN')} 条记录</span>
      <div className="calendar-legend"><span>少</span>{[1, 2, 3, 4].map(level => <i key={level} className={`legend-${level}`} />)}<span>多</span></div>
    </div>
    <div className="calendar-grid weekday-row">{WEEKDAYS.map(day => <span key={day}>{day}</span>)}</div>
    <div className="calendar-grid">
      {Array.from({ length: offset }, (_, i) => <span className="calendar-blank" key={`blank-${i}`} />)}
      {cells.map(day => {
        if (!day) return null
        const date = iso(year, month, day)
        const item = metric[date]
        return <button key={date} type="button" className={`calendar-day ${shade(item?.count ?? 0)} ${selected === date ? 'selected' : ''}`} title={`${date}：${item?.count ?? 0} 条，点击查看明细`} onClick={() => setSelected(date)}>
          <span className="calendar-day-number">{day}</span><em className="calendar-day-count">{item ? item.count : ''}</em>
        </button>
      })}
    </div>
    <footer className="calendar-footer">
      {error ? <span className="calendar-error">{error}</span> : !payload ? <span>正在加载数据分布…</span> : <span>{payload.summary.stages[stage].first} 至 {payload.summary.stages[stage].last} · 共 {payload.summary.stages[stage].days} 个数据日 / {payload.summary.stages[stage].total.toLocaleString('zh-CN')} 条记录</span>}
    </footer>
    {selected && createPortal(<div className="calendar-modal-backdrop" role="presentation" onClick={() => setSelected(null)}>
      <div className="calendar-modal" role="dialog" aria-modal="true" aria-label={`${selected} 数据明细`} onClick={event => event.stopPropagation()}>
        <header className="calendar-modal-header">
          <div><h3>{selected} 数据明细</h3><p>{STAGE_META[stage].title} · {detail ? `${detail.total.toLocaleString('zh-CN')} 条记录${detail.truncated ? '（每组最多显示 200 条）' : ''}` : '正在加载…'}</p></div>
          <button type="button" onClick={() => setSelected(null)} aria-label="关闭明细">×</button>
        </header>
        <div className="calendar-modal-body">
          {detailLoading && <p className="calendar-modal-placeholder">正在读取当日记录…</p>}
          {detailError && <p className="calendar-error">{detailError}</p>}
          {!detailLoading && detail && Object.keys(detail.groups).length === 0 && <p className="calendar-modal-placeholder">当日无可用数据。</p>}
          {!detailLoading && detail && Object.entries(detail.groups).map(([key, group]) => <section className="calendar-detail-group" key={key}>
            <h4>{SERIES_LABEL[key] ?? key} <span>{group.count.toLocaleString('zh-CN')} 条</span></h4>
            <div className="calendar-detail-list">
              {group.items.map((item, index) => {
                const rowKey = `${key}-${index}`
                const traceable = key === 'sentiment_texts' || key === 'sentiment_per_stock' || key === 'sentiment_per_stock_no_ann'
                return <div className={`calendar-detail-item ${traceable ? 'traceable' : ''}`} key={rowKey}>
                  <div className="calendar-detail-row" role={traceable ? 'button' : undefined} tabIndex={traceable ? 0 : undefined} aria-expanded={traceable ? expandedRow === rowKey : undefined} onClick={traceable ? () => toggleTrace(rowKey, String(item.stock_code), String(item.anchor ?? '')) : undefined} onKeyDown={traceable ? event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); toggleTrace(rowKey, String(item.stock_code), String(item.anchor ?? '')) } } : undefined}>
                    {Object.entries(item).filter(([field, value]) => !['text', 'p_pos', 'p_neu', 'p_neg'].includes(field) && value !== null && value !== '').map(([field, value]) => <span key={field}><i>{DETAIL_LABEL[field] ?? field}</i><b>{field === 'url' ? <a href={String(value)} target="_blank" rel="noreferrer" onClick={event => event.stopPropagation()}>查看原文</a> : String(value)}</b></span>)}
                    {traceable && <span className="calendar-row-toggle">{expandedRow === rowKey ? '收起原文 ▲' : '展开原文 ▼'}</span>}
                  </div>
                  {traceable && expandedRow === rowKey && <div className="calendar-inline-trace" onClick={event => event.stopPropagation()}>
                    {traceLoading && <p className="calendar-modal-placeholder">正在读取逐条原文…</p>}
                    {traceError && <p className="calendar-error">{traceError}</p>}
                    {!traceLoading && trace && <>
                      <p className="calendar-trace-formula">s_k = {trace.formula.s_k}；S = {trace.formula.S}；disagreement = {trace.formula.disagreement}</p>
                      <div className="calendar-detail-list">
                        {trace.items.map((traceItem, traceIndex) => <div className="calendar-trace-item" key={`trace-${traceIndex}`}>
                          <div className="calendar-trace-meta">
                            <span>{String(traceItem.published_at ?? '')}</span><span>{String(traceItem.source ?? '')}</span>
                            <span>P+ {String(traceItem.p_pos ?? '')} / PN {String(traceItem.p_neu ?? '')} / P- {String(traceItem.p_neg ?? '')}</span>
                            <span>s_k <b>{String(traceItem.s_k ?? '')}</b></span>
                            {traceItem.url ? <a href={String(traceItem.url)} target="_blank" rel="noreferrer">查看原文</a> : null}
                          </div>
                          <strong>{String(traceItem.title ?? '')}</strong>
                          <p>{String(traceItem.text ?? '')}</p>
                        </div>)}
                      </div>
                    </>}
                  </div>}
                </div>
              })}
            </div>
          </section>)}
        </div>
      </div>
    </div>, document.body)}
  </section>
}
