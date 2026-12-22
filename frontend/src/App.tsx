import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react'
import { createPortal } from 'react-dom'
import { api, type IntelKind, type MarketComparison, type MarketFlow, type Period, type Point, type Quote, type Stock } from './api'
import { useTheme } from './context/ThemeContext'
import { MainChart } from './components/MainChart'
import { StockIntelPanel } from './components/StockIntelPanel'
import { ControlCalendarCard } from './components/ControlCalendarCard'

const initialSymbol = '600519'
const initialWatchStocks = [
  { symbol: '600519', name: '贵州茅台' },
  { symbol: '000001', name: '平安银行' },
  { symbol: '600036', name: '招商银行' },
  { symbol: '300750', name: '宁德时代' },
  { symbol: '002594', name: '比亚迪' },
  { symbol: '601318', name: '中国平安' },
]
type WatchStock = { symbol: string; name: string; pinned?: boolean }
const periodOptions: Period[] = ['1M', '3M', '1Y']
const format = (value: number | undefined, digits = 2) => value == null ? "—" : value.toLocaleString('zh-CN', { minimumFractionDigits: digits, maximumFractionDigits: digits })
const compact = (value?: number | null) => value == null ? "—" : value >= 1e8 ? `${(value / 1e8).toFixed(2)} 亿` : value.toLocaleString('zh-CN')

const PinIcon = () => <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 13V3M8 3 4 7M8 3l4 4" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" /></svg>
const RemoveIcon = () => <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4.5 4.5l7 7M11.5 4.5l-7 7" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" /></svg>

/** 标题旁的问号按钮：点击展开/收起说明文字。说明框渲染到 body，不受卡片尺寸与 overflow 裁剪。 */
function InfoTip({ label, children }: { label: string; children: React.ReactNode }) {
  const [open, setOpen] = useState(false)
  const [position, setPosition] = useState<{ top: number; left: number } | null>(null)
  const box = useRef<HTMLSpanElement>(null)
  const tip = useRef<HTMLSpanElement>(null)
  const button = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    if (!open) return
    const close = (event: MouseEvent) => {
      const target = event.target as Node
      if (!box.current?.contains(target) && !tip.current?.contains(target)) setOpen(false)
    }
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [open])
  const toggle = () => {
    if (!open && button.current) {
      const rect = button.current.getBoundingClientRect()
      const width = Math.min(320, window.innerWidth - 16)
      setPosition({ top: rect.bottom + 6, left: Math.max(8, Math.min(rect.left, window.innerWidth - width - 8)) })
    }
    setOpen(value => !value)
  }
  return <span className="info-tip" ref={box}>
    <button ref={button} type="button" className="info-tip-button" aria-expanded={open} aria-label={`${label}说明`} title={label} onClick={toggle}>?</button>
    {open && position && createPortal(<span ref={tip} role="note" className="info-tip-body" style={{ top: position.top, left: position.left }}>{children}</span>, document.body)}
  </span>
}

export default function App() {
  const { theme, toggleTheme } = useTheme()
  const [symbol, setSymbol] = useState(initialSymbol)
  const [input, setInput] = useState(initialSymbol)
  const [quote, setQuote] = useState<Quote | null>(null)
  const [history, setHistory] = useState<Point[]>([])
  const [period, setPeriod] = useState<Period>('3M')
  const [frequency, setFrequency] = useState<'daily' | 'intraday'>('daily')
  const [asCandles, setAsCandles] = useState(true)
  const [hovered, setHovered] = useState<Point | null>(null)
  const [focusTime, setFocusTime] = useState<string | null>(null)
  const [watchStocks, setWatchStocks] = useState<WatchStock[]>(initialWatchStocks)
  const [watchQuotes, setWatchQuotes] = useState<Partial<Record<string, Quote>>>({})
  const [marketFlow, setMarketFlow] = useState<MarketFlow | null>(null)
  const [comparison, setComparison] = useState<MarketComparison | null>(null)
  const [flowError, setFlowError] = useState('')
  const [comparisonError, setComparisonError] = useState('')
  const [comparisonTab, setComparisonTab] = useState<'indices' | 'sectors'>('indices')
  const [suggestions, setSuggestions] = useState<Stock[]>([])
  const [busy, setBusy] = useState(true)
  const [error, setError] = useState('')
  const [quoteStale, setQuoteStale] = useState(false)
  const [updatedAt, setUpdatedAt] = useState<number | null>(null)
  const [clock, setClock] = useState(new Date())
  const [openIntel, setOpenIntel] = useState<IntelKind | null>(null)
  const searchBox = useRef<HTMLDivElement>(null)

  const request = useRef(0)
  const pending = useRef(false)
  const activeKey = useRef('')
  const activeSymbol = useRef('')
  const historyCache = useRef(new Map<string, { points: Point[]; updatedAt: number }>())
  const quoteCache = useRef(new Map<string, Quote>())
  const load = useCallback(async (nextSymbol: string, nextPeriod: Period, nextFrequency: 'daily' | 'intraday' = 'daily', background = false, force = false) => {
    const code = nextSymbol.trim().toUpperCase()
    if (!code) return
    const key = `${code}/${nextPeriod}/${nextFrequency}`
    const cached = historyCache.current.get(key)
    const changed = activeKey.current !== key
    if (!changed && (pending.current || (!background && !force && cached && Date.now() - cached.updatedAt < 30_000))) return
    const id = ++request.current
    pending.current = true
    if (changed) {
      activeKey.current = key
      setSymbol(code); setInput(code); setPeriod(nextPeriod); setFrequency(nextFrequency); setHovered(null); setFocusTime(null); setSuggestions([])
      setHistory(cached?.points ?? [])
      setUpdatedAt(cached?.updatedAt ?? null)
      setError('')
    }
    if (activeSymbol.current !== code) {
      activeSymbol.current = code
      setQuote(quoteCache.current.get(code) ?? null)
      setQuoteStale(quoteCache.current.has(code))
    }
    setBusy(!cached)
    const quoteRequest = api.quote(code).then(value => {
      if (id !== request.current) return
      quoteCache.current.set(code, value)
      setQuote(value)
      setQuoteStale(false)
      setWatchQuotes(current => ({ ...current, [value.symbol]: value }))
    }).catch(() => { if (id === request.current) setQuoteStale(true) })
    try {
      const nextHistory = await api.history(code, nextPeriod, nextFrequency)
      if (id === request.current) {
        const at = Date.now()
        const previous = historyCache.current.get(key)?.points
        const points = previous && JSON.stringify(previous) === JSON.stringify(nextHistory.points) ? previous : nextHistory.points
        historyCache.current.set(key, { points, updatedAt: at })
        if (points !== previous) setHovered(null)
        setHistory(points)
        setUpdatedAt(at)
        setError('')
      }
    } catch (reason) {
      if (id === request.current) setError(reason instanceof Error ? reason.message : '行情暂时不可用')
    } finally {
      if (id === request.current) setBusy(false)
      await quoteRequest
      if (id === request.current) pending.current = false
    }
  }, [])

  useEffect(() => { void load(initialSymbol, '3M') }, [load])
  useEffect(() => {
    let active = true
    setMarketFlow(null)
    setFlowError('')
    api.flow(symbol).then(result => { if (active) { setMarketFlow(result); setFlowError('') } }).catch(reason => {
      if (active) setFlowError(reason instanceof Error ? reason.message : '资金流数据暂不可用')
    })
    return () => { active = false }
  }, [symbol])
  useEffect(() => {
    let active = true
    const refreshComparison = () => api.comparison().then(result => {
      if (active) { setComparison(result); setComparisonError('') }
    }).catch(reason => {
      if (active) setComparisonError(reason instanceof Error ? reason.message : '大盘与板块数据暂不可用')
    })
    void refreshComparison()
    const timer = window.setInterval(refreshComparison, 180_000)
    return () => { active = false; window.clearInterval(timer) }
  }, [])
  useEffect(() => {
    const refresh = () => {
      if (document.visibilityState === 'visible') void load(symbol, period, frequency, true)
    }
    const timer = window.setInterval(refresh, frequency === 'intraday' ? 60_000 : 180_000)
    return () => window.clearInterval(timer)
  }, [symbol, period, frequency, load])
  useEffect(() => { const timer = window.setInterval(() => setClock(new Date()), 1000); return () => window.clearInterval(timer) }, [])
  useEffect(() => {
    // 搜索框里就是当前已加载的完整代码时（例如点击自选股或选中搜索结果后），不再弹出候选框。
    if (!input.trim() || input.trim().toUpperCase() === symbol) { setSuggestions([]); return }
    const timer = window.setTimeout(() => api.search(input).then(result => setSuggestions(result.items)).catch(() => setSuggestions([])), 200)
    return () => window.clearTimeout(timer)
  }, [input, symbol])
  useEffect(() => {
    const close = (event: MouseEvent) => { if (!searchBox.current?.contains(event.target as Node)) setSuggestions([]) }
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [])

  const submitSearch = (event: FormEvent) => { event.preventDefault(); void load(input, period) }
  const chooseStock = (stock: Stock) => {
    // 从搜索结果选中后，除了加载行情，也把它加入自选（已在自选里则只加载，不重复添加）。
    setWatchStocks(current => current.some(item => item.symbol === stock.symbol) ? current : [{ symbol: stock.symbol, name: stock.name }, ...current])
    setSuggestions([])
    void load(stock.symbol, period)
  }
  // 点击自选股时只更新搜索框里的编号，并收起下拉框，不触发一次完整搜索。
  const selectWatchStock = (stock: WatchStock) => {
    setInput(stock.symbol)
    setSuggestions([])
    void load(stock.symbol, period, frequency)
  }
  const pinWatchStock = (symbol: string) => setWatchStocks(current => current.map(item => item.symbol === symbol ? { ...item, pinned: !item.pinned } : item))
  // 展示顺序：置顶的在前，同一组内按股票代码从小到大排列。
  const orderedWatchStocks = [...watchStocks].sort((a, b) => Number(Boolean(b.pinned)) - Number(Boolean(a.pinned)) || a.symbol.localeCompare(b.symbol))
  const removeWatchStock = (symbol: string) => {
    setWatchStocks(current => current.filter(item => item.symbol !== symbol))
    setWatchQuotes(current => { const next = { ...current }; delete next[symbol]; return next })
  }
  const selectEvent = (point: Point) => { setFocusTime(String(point.time)); setHovered(point) }
  const pointLabel = (time: Point['time']) => typeof time === 'number'
    ? new Date(time * 1000).toLocaleString('zh-CN', { timeZone: 'Asia/Shanghai', hour12: false, month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' })
    : time
  const activePoint = hovered ?? history.at(-1)
  const quoteColor = quote && quote.change >= 0 ? 'up' : 'down'

  return <div className="app-frame">
    <header className="topnav">
      <a className="brand" href="#top"><span className="brand-symbol">S</span><span>Stock<span>Pulse</span></span></a>
      <div className="search-area" ref={searchBox}>
        <form className="search-pill" onSubmit={submitSearch}>
          <span className="search-glyph">⌕</span>
          <input value={input} onChange={event => setInput(event.target.value)} placeholder="输入 A 股代码" aria-label="搜索股票代码" />
          <kbd>K</kbd>
        </form>
        {suggestions.length > 0 && <div className="search-results">{suggestions.map(stock => <button key={stock.symbol} onClick={() => chooseStock(stock)} type="button"><span><b>{stock.symbol}</b><small>{stock.name}</small></span><em>{stock.market}</em></button>)}</div>}
      </div>
      <div className="nav-right"><button className="theme-toggle" onClick={toggleTheme} aria-label="切换主题">{theme === 'light' ? '☾' : '☼'}</button><span className="clock">{clock.toLocaleTimeString('zh-CN', { hour12: false })}</span></div>
    </header>
    <main className="dashboard" id="top">
      <div className="page-heading"><h1>行情分析</h1><div className="market-date">{clock.toLocaleDateString('zh-CN')}<span className="realtime-tag"><i />{quote ? (quote.source === 'daily' ? '最近日线报价' : '新浪实时行情') : error ? '行情暂不可用' : busy ? '行情连接中' : '报价暂不可用'}</span></div></div>
      <section className="main-grid">
        <article className="primary-panel">
          <div className="instrument-title"><div className="ticker-badge">{quote?.symbol.slice(0, 1) ?? '股'}</div><div><h2>{quote?.name ?? symbol} <small>{quote?.symbol ?? symbol}</small></h2><p>{quote?.exchange ?? 'A 股'} · {quote?.market ?? 'A 股'}</p></div></div>
          <div className="main-quote"><strong className={quoteColor}>{quote ? format(quote.price) : '—'}</strong><span className={`change-pill ${quoteColor}`}>{quote && quote.change >= 0 ? '+' : ''}{quote ? `${format(quote.change)} (${format(quote.change_pct)}%)` : '—'}</span></div>
          <div className="chart-toolbar">
            <div className="period-tabs">{periodOptions.map(item => <button key={item} className={period === item ? 'selected' : ''} onClick={() => void load(symbol, item)}>{item}</button>)}</div>
            <div className="chart-type"><button className={frequency === 'daily' ? 'selected' : ''} onClick={() => void load(symbol, period, 'daily')}>日线</button><button className={frequency === 'intraday' ? 'selected' : ''} onClick={() => void load(symbol, period, 'intraday')}>5 分钟</button><button className={asCandles ? 'selected' : ''} onClick={() => setAsCandles(true)}>K 线</button><button className={!asCandles ? 'selected' : ''} onClick={() => setAsCandles(false)}>面积</button></div>
          </div>
          <div className="chart-readout"><span>{activePoint?.time ?? '—'}</span><span>开 <b>{format(activePoint?.open)}</b></span><span>高 <b>{format(activePoint?.high)}</b></span><span>低 <b>{format(activePoint?.low)}</b></span><span>收 <b className={quoteColor}>{format(activePoint?.close)}</b></span></div>
          {busy && <div className="chart-state"><span className="spinner" />正在同步行情…</div>}
          {error && <div className="chart-state error-state">{history.length ? '刷新失败，正在显示上次取得的行情' : error} <button onClick={() => void load(symbol, period, frequency, false, true)}>重试</button></div>}
          {updatedAt !== null && <div className="chart-foot"><span>K 线最后获取时间 {new Date(updatedAt).toLocaleTimeString('zh-CN')}</span>{quote && quoteStale && <span>报价暂未更新</span>}</div>}
          <MainChart points={history} period={period} candles={asCandles} theme={theme} onHover={setHovered} focusTime={focusTime} />
          <div className="chart-foot"><span>{activePoint && '真实行情'}</span><span>MA5 {activePoint?.ma5?.toFixed(2) ?? '—'} / MA20 {activePoint?.ma20?.toFixed(2) ?? '—'}</span><span>MACD {activePoint?.macd?.toFixed(3) ?? '—'}</span><span>RSI(14) {activePoint?.rsi14?.toFixed(1) ?? '—'}</span><span>成交量 {compact(activePoint?.volume)} 手</span>{activePoint?.volume_ratio != null && <span className={activePoint.abnormal_volume ? 'alert' : ''}>量比 {activePoint.volume_ratio.toFixed(1)}×</span>}{activePoint?.price_limit && <span className={activePoint.price_limit === 'limit_up' ? 'up' : 'down'}>{activePoint.price_limit === 'limit_up' ? '涨停' : '跌停'}</span>}</div>
          <div className="quote-strip"><div><span>今开</span><b>{format(quote?.open)}</b></div><div><span>昨收</span><b>{format(quote?.prev_close)}</b></div><div><span>最高</span><b>{format(quote?.high)}</b></div><div><span>最低</span><b>{format(quote?.low)}</b></div><div><span>成交额</span><b>{compact(quote?.turnover)}</b></div></div>
        </article>
        <aside className="watch-panel">
          <div className="panel-heading"><h2>自选行情</h2></div>
          <div className="watch-list" tabIndex={0} aria-label="自选行情列表，可滚动">{orderedWatchStocks.map(stock => {
            const item = watchQuotes[stock.symbol]
            return <div className={`watch-row ${stock.pinned ? 'pinned' : ''} ${symbol === stock.symbol ? 'current' : ''}`} key={stock.symbol}>
              <button type="button" className="watch-main" aria-pressed={symbol === stock.symbol} onClick={() => selectWatchStock(stock)}>
                <span className="watch-identity"><span><b>{stock.name}</b><small>{stock.symbol}</small></span></span>
                <span className="watch-price">{format(item?.price)}</span>
                <span className={`watch-change ${item ? (item.change_pct >= 0 ? 'up' : 'down') : ''}`}>{item ? `${format(item.change_pct)}%` : '—'}</span>
              </button>
              <span className="watch-actions">
                <button type="button" className={`watch-action ${stock.pinned ? 'active' : ''}`} onClick={() => pinWatchStock(stock.symbol)} aria-pressed={Boolean(stock.pinned)} aria-label={`${stock.pinned ? '取消置顶' : '置顶'} ${stock.name}`} title={stock.pinned ? '取消置顶' : '置顶'}><PinIcon /></button>
                <button type="button" className="watch-action danger" onClick={() => removeWatchStock(stock.symbol)} aria-label={`移除 ${stock.name}`} title="移除"><RemoveIcon /></button>
              </span>
            </div>
          })}</div>
          <section className="side-comparison">
            <header className="comparison-heading">
              <h2>
                <button type="button" className={comparisonTab === 'indices' ? 'current' : ''} onClick={() => setComparisonTab('indices')}>大盘指数</button>
                <span aria-hidden="true">/</span>
                <button type="button" className={comparisonTab === 'sectors' ? 'current' : ''} onClick={() => setComparisonTab('sectors')}>行业板块</button>
              </h2>
            </header>
            <div className="comparison-columns">
              <span>{comparisonTab === 'indices' ? '指数' : '板块'}</span>
              <span className="comparison-column-label">
                {comparisonTab === 'indices' ? '点位' : '成交额'}
                {comparisonTab === 'indices' && <InfoTip label="点位">指数点位是指数按成分股价格加权计算出的数值，反映该指数对应股票组合的整体价格水平；点位本身不是涨跌幅，需与上一交易日收盘点位比较才能得出当日涨跌幅。</InfoTip>}
              </span>
              <span>涨跌幅</span>
            </div>
            <div className="comparison-list" tabIndex={0} aria-label={comparisonTab === 'indices' ? '大盘指数列表，可滚动' : '行业板块列表，可滚动'}>
              {comparisonTab === 'indices'
                ? comparison && [...comparison.indices].sort((a, b) => b.change_pct - a.change_pct).map(item => <div key={item.symbol}><span>{item.name}</span><b>{format(item.price)}</b><em className={item.change_pct >= 0 ? 'up' : 'down'}>{item.change_pct > 0 ? '+' : ''}{format(item.change_pct)}%</em></div>)
                : comparison?.sectors.map(item => <div key={item.name}><span>{item.name}</span><b>{compact(item.turnover)}</b><em className={item.change_pct >= 0 ? 'up' : 'down'}>{item.change_pct > 0 ? '+' : ''}{format(item.change_pct)}%</em></div>)}
            </div>
            {!comparison && <p className="panel-placeholder">{comparisonError || '正在加载数据…'}</p>}
          </section>
        </aside>
      </section>
      <section className="analytics-grid">
        <article className="analytics-panel">
          <header><h2>资金流向估算</h2><InfoTip label="资金流向估算">最近 {marketFlow?.window_bars ?? '—'} 根 5 分钟线（一个交易日）按红绿方向估算，{marketFlow?.method ?? '非逐笔主动买卖统计'}。</InfoTip></header>
          <div className="flow-summary">
            <div><span>估算流入</span><b className="up">{marketFlow ? compact(marketFlow.inflow) : '—'}</b></div>
            <div><span>估算流出</span><b className="down">{marketFlow ? compact(marketFlow.outflow) : '—'}</b></div>
            <div><span>净额</span><b className={marketFlow ? (marketFlow.net >= 0 ? 'up' : 'down') : ''}>{marketFlow ? compact(marketFlow.net) : '—'}</b></div>
          </div>
          {flowError && <p className="panel-placeholder">{flowError}</p>}
        </article>
        <article className="analytics-panel event-summary">
          <header className="event-heading"><h2>K 线异动标记</h2><InfoTip label="K 线异动标记">收盘触及涨跌停价（按板块 10%/20%/30% 限幅，仅日线）记为涨跌停；当日成交量≥前 20 根 K 线均量 2.5 倍（量比）记为异常放量，日线与 5 分钟线均适用。</InfoTip></header>
          <div className="event-list" tabIndex={0} aria-label="K 线异动列表，可滚动">{history.filter(point => point.abnormal_volume || point.price_limit).slice(-8).map(point => {
            const kind = point.price_limit === 'limit_up' ? '涨停' : point.price_limit === 'limit_down' ? '跌停' : '异常放量'
            const tone = point.price_limit === 'limit_up' ? 'up' : point.price_limit === 'limit_down' ? 'down' : 'alert'
            return <button type="button" key={String(point.time)} className={`event-chip ${tone}`} onClick={() => selectEvent(point)}>
              <span>{pointLabel(point.time)}</span><b>{kind}</b>
              {point.volume_ratio != null && <em>量比 {point.volume_ratio.toFixed(1)}×</em>}
              {point.change_pct != null && <em>{point.change_pct > 0 ? '+' : ''}{point.change_pct.toFixed(2)}%</em>}
            </button>
          })}{history.length > 0 && !history.some(point => point.abnormal_volume || point.price_limit) && <p>当前周期未检测到异常放量或涨跌停。</p>}</div>
        </article>
      </section>
      <ControlCalendarCard />
      <section className="intel-major-section"><header className="intel-major-heading"><div><h2>个股资讯</h2></div><p>公告、讨论与全网资讯</p></header><div className="intel-entry-grid">{(['announcement', 'hot_post', 'search'] as IntelKind[]).map(kind => <div className="intel-entry-card" key={kind}><button className="intel-entry-button" onClick={() => setOpenIntel(openIntel === kind ? null : kind)}><span className="intel-entry-copy"><strong>{kind === 'announcement' ? '个股公告' : kind === 'hot_post' ? '股吧热帖' : '全网搜索'}</strong><small>查看相关市场信息</small></span><span className="intel-entry-action">{openIntel === kind ? '收起' : '查看'}</span></button></div>)}</div>{openIntel && <StockIntelPanel kind={openIntel} initialCode={/^\d{6}$/.test(symbol) ? symbol : '600519'} />}</section>
      <footer className="page-footer"><span>StockPulse · A 股行情与技术指标</span><span>数据用于界面展示与研究</span></footer>
    </main>
  </div>
}
