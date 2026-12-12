import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react'
import { api, type IntelKind, type MarketComparison, type MarketFlow, type Period, type Point, type Quote, type Stock } from './api'
import { useTheme } from './context/ThemeContext'
import { MainChart } from './components/MainChart'
import { StockIntelPanel } from './components/StockIntelPanel'

const initialSymbol = '600519'
const watchStocks = [
  { symbol: '600519', name: '贵州茅台' },
  { symbol: '000001', name: '平安银行' },
  { symbol: '600036', name: '招商银行' },
  { symbol: '300750', name: '宁德时代' },
  { symbol: '002594', name: '比亚迪' },
  { symbol: '601318', name: '中国平安' },
]
const periodOptions: Period[] = ['1M', '3M', '1Y']
const format = (value: number | undefined, digits = 2) => value == null ? "—" : value.toLocaleString('zh-CN', { minimumFractionDigits: digits, maximumFractionDigits: digits })
const compact = (value?: number | null) => value == null ? "—" : value >= 1e8 ? `${(value / 1e8).toFixed(2)} 亿` : value.toLocaleString('zh-CN')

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
      setSymbol(code); setInput(code); setPeriod(nextPeriod); setFrequency(nextFrequency); setHovered(null); setSuggestions([])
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
      if (watchStocks.some(stock => stock.symbol === value.symbol)) {
        setWatchQuotes(current => ({ ...current, [value.symbol]: value }))
      }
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
    if (!input.trim()) { setSuggestions([]); return }
    const timer = window.setTimeout(() => api.search(input).then(result => setSuggestions(result.items)).catch(() => setSuggestions([])), 200)
    return () => window.clearTimeout(timer)
  }, [input])
  useEffect(() => {
    const close = (event: MouseEvent) => { if (!searchBox.current?.contains(event.target as Node)) setSuggestions([]) }
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [])

  const submitSearch = (event: FormEvent) => { event.preventDefault(); void load(input, period) }
  const chooseStock = (stock: Stock) => { void load(stock.symbol, period) }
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
          <MainChart points={history} period={period} candles={asCandles} theme={theme} onHover={setHovered} />
          <div className="chart-foot"><span>{activePoint && '真实行情'}</span><span>MA5 {activePoint?.ma5?.toFixed(2) ?? '—'} / MA20 {activePoint?.ma20?.toFixed(2) ?? '—'}</span><span>MACD {activePoint?.macd?.toFixed(3) ?? '—'}</span><span>RSI(14) {activePoint?.rsi14?.toFixed(1) ?? '—'}</span><span>成交量 {compact(activePoint?.volume)} 手</span></div>
          <div className="quote-strip"><div><span>今开</span><b>{format(quote?.open)}</b></div><div><span>昨收</span><b>{format(quote?.prev_close)}</b></div><div><span>最高</span><b>{format(quote?.high)}</b></div><div><span>最低</span><b>{format(quote?.low)}</b></div><div><span>成交额</span><b>{compact(quote?.turnover)}</b></div></div>
        </article>
        <aside className="watch-panel">
          <div className="panel-heading"><h2>自选行情</h2></div>
          <div className="watch-list">{watchStocks.map(stock => {
            const item = watchQuotes[stock.symbol]
            return <button type="button" className={`watch-row ${symbol === stock.symbol ? 'current' : ''}`} key={stock.symbol}
              aria-pressed={symbol === stock.symbol} onClick={() => void load(stock.symbol, period, frequency)}>
              <span className="watch-identity"><span><b>{stock.name}</b><small>{stock.symbol}</small></span></span>
              <span className="watch-price">{format(item?.price)}</span>
              <span className={`watch-change ${item ? (item.change_pct >= 0 ? 'up' : 'down') : ''}`}>{item ? `${format(item.change_pct)}%` : '—'}</span>
            </button>
          })}</div>
        </aside>
      </section>
      <section className="analytics-grid">
        <article className="analytics-panel">
          <header><h2>资金流向估算</h2><span>最近 {marketFlow?.window_bars ?? '—'} 根 5 分钟线</span></header>
          <div className="flow-summary">
            <div><span>估算流入</span><b className="up">{marketFlow ? compact(marketFlow.inflow) : '—'}</b></div>
            <div><span>估算流出</span><b className="down">{marketFlow ? compact(marketFlow.outflow) : '—'}</b></div>
            <div><span>净额</span><b className={marketFlow ? (marketFlow.net >= 0 ? 'up' : 'down') : ''}>{marketFlow ? compact(marketFlow.net) : '—'}</b></div>
          </div>
          <p className="panel-placeholder">{marketFlow?.method ?? (flowError || '正在加载数据…')}</p>
        </article>
        <article className="analytics-panel">
          <header className="comparison-heading">
            <h2>
              <button type="button" className={comparisonTab === 'indices' ? 'current' : ''} onClick={() => setComparisonTab('indices')}>大盘指数</button>
              <span aria-hidden="true">/</span>
              <button type="button" className={comparisonTab === 'sectors' ? 'current' : ''} onClick={() => setComparisonTab('sectors')}>行业板块</button>
            </h2>
           </header>
          <div className="comparison-list">
            {comparisonTab === 'indices'
              ? comparison && [...comparison.indices].sort((a, b) => b.change_pct - a.change_pct).slice(0, 10).map(item => <div key={item.symbol}><span>{item.name}</span><b>{format(item.price)}</b><em className={item.change_pct >= 0 ? 'up' : 'down'}>{item.change_pct > 0 ? '+' : ''}{format(item.change_pct)}%</em></div>)
              : comparison?.sectors.slice(0, 10).map(item => <div key={item.name}><span>{item.name}</span><b>行业</b><em className={item.change_pct >= 0 ? 'up' : 'down'}>{item.change_pct > 0 ? '+' : ''}{format(item.change_pct)}%</em></div>)}
          </div>
          {!comparison && <p className="panel-placeholder">{comparisonError || '正在加载数据…'}</p>}
        </article>
      </section>
      <section className="event-summary">
        <h2>K 线异动标记</h2>
        {frequency !== 'daily' ? <p>异常放量与涨跌停标记仅用于日线。</p> : <div>{history.filter(point => point.abnormal_volume || point.price_limit).slice(-8).map(point =>
          <span key={String(point.time)}>{point.time} · {point.price_limit === 'limit_up' ? '涨停' : point.price_limit === 'limit_down' ? '跌停' : '异常放量'}</span>
        )}{history.length > 0 && !history.some(point => point.abnormal_volume || point.price_limit) && <p>当前周期未检测到异常放量或涨跌停。</p>}</div>}
      </section>
      <section className="intel-major-section"><header className="intel-major-heading"><div><h2>个股资讯</h2></div><p>公告、讨论与全网资讯</p></header><div className="intel-entry-grid">{(['announcement', 'hot_post', 'search'] as IntelKind[]).map(kind => <div className="intel-entry-card" key={kind}><button className="intel-entry-button" onClick={() => setOpenIntel(openIntel === kind ? null : kind)}><span className="intel-entry-copy"><strong>{kind === 'announcement' ? '个股公告' : kind === 'hot_post' ? '股吧热帖' : '全网搜索'}</strong><small>查看相关市场信息</small></span><span className="intel-entry-action">{openIntel === kind ? '收起' : '查看'}</span></button></div>)}</div>{openIntel && <StockIntelPanel kind={openIntel} initialCode={/^\d{6}$/.test(symbol) ? symbol : '600519'} />}</section>
      <footer className="page-footer"><span>StockPulse · A 股行情与技术指标</span><span>数据用于界面展示与研究</span></footer>
    </main>
  </div>
}
