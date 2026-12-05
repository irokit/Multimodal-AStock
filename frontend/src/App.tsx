import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react'
import { api, type IntelKind, type Period, type Point, type Quote, type Stock } from './api'
import { useTheme } from './context/ThemeContext'
import { MainChart } from './components/MainChart'
import { Sparkline } from './components/Sparkline'
import { StockIntelPanel } from './components/StockIntelPanel'

const initialSymbol = '000001'
const watchSymbols = ['399001', '000300', 'N225', 'AAPL', 'NVDA']
const periodOptions: Period[] = ['1M', '3M', '1Y']
const flowValues = [74, 68, 76, 64, 58, 62, 54, 50, 58, 46, 49, 42, 39, 44, 36, 31, 38, 27, 30, 21]
const yieldValues = [3.92, 3.9, 3.89, 3.87, 3.85, 3.86, 3.84, 3.82, 3.83, 3.81, 3.78, 3.79, 3.77, 3.75, 3.76]
const format = (value: number, digits = 2) => value.toLocaleString('zh-CN', { minimumFractionDigits: digits, maximumFractionDigits: digits })
const compact = (value: number) => value >= 1e8 ? `${(value / 1e8).toFixed(2)} 亿` : value.toLocaleString('zh-CN')

export default function App() {
  const { theme, toggleTheme } = useTheme()
  const [symbol, setSymbol] = useState(initialSymbol)
  const [input, setInput] = useState(initialSymbol)
  const [quote, setQuote] = useState<Quote | null>(null)
  const [history, setHistory] = useState<Point[]>([])
  const [period, setPeriod] = useState<Period>('3M')
  const [asCandles, setAsCandles] = useState(false)
  const [hovered, setHovered] = useState<Point | null>(null)
  const [stocks, setStocks] = useState<Stock[]>([])
  const [watchQuotes, setWatchQuotes] = useState<Quote[]>([])
  const [suggestions, setSuggestions] = useState<Stock[]>([])
  const [busy, setBusy] = useState(true)
  const [error, setError] = useState('')
  const [clock, setClock] = useState(new Date())
  const [openIntel, setOpenIntel] = useState<IntelKind | null>(null)
  const searchBox = useRef<HTMLDivElement>(null)
  const searchInput = useRef<HTMLInputElement>(null)

  const load = useCallback(async (nextSymbol: string, nextPeriod: Period) => {
    const code = nextSymbol.trim().toUpperCase()
    if (!code) return
    setSymbol(code); setInput(code); setPeriod(nextPeriod); setBusy(true); setError(''); setHovered(null); setSuggestions([])
    try {
      const [nextQuote, nextHistory] = await Promise.all([api.quote(code), api.history(code, nextPeriod)])
      setQuote(nextQuote); setHistory(nextHistory.points)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '行情暂时不可用')
    } finally { setBusy(false) }
  }, [])

  useEffect(() => { void load(initialSymbol, '3M') }, [load])
  useEffect(() => {
    Promise.all(watchSymbols.map(code => api.quote(code).catch(() => null)))
      .then(results => setWatchQuotes(results.filter((value): value is Quote => value !== null)))
    api.search('').then(result => setStocks(result.items)).catch(() => setStocks([]))
  }, [])
  useEffect(() => { const timer = window.setInterval(() => setClock(new Date()), 1000); return () => window.clearInterval(timer) }, [])
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') { event.preventDefault(); searchInput.current?.focus(); searchInput.current?.select() }
      if (event.key === 'Escape') { setSuggestions([]); searchInput.current?.blur() }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])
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

  const submitSearch = (event: FormEvent) => { event.preventDefault(); void load(input, '3M') }
  const focusSearchToAdd = () => { setInput(''); setSuggestions(stocks); searchInput.current?.focus() }
  const chooseStock = (stock: Stock) => { void load(stock.symbol, '3M') }
  const changePeriod = (value: Period) => { void load(symbol, value) }
  const closeValue = hovered?.close ?? history.at(-1)?.close
  const quoteColor = quote && quote.change >= 0 ? 'up' : 'down'
  const chartDate = hovered?.time ?? history.at(-1)?.time

  return <div className="app-frame">
    <header className="topnav">
      <a className="brand" href="#top"><span className="brand-symbol">S</span><span>Stock<span>Pulse</span></span></a>
      <div className="search-area" ref={searchBox}>
        <form className="search-pill" onSubmit={submitSearch}>
          <span className="search-glyph">⌕</span>
          <input ref={searchInput} value={input} onChange={event => setInput(event.target.value)} onFocus={() => { if (input) api.search(input).then(result => setSuggestions(result.items)).catch(() => {}) }} placeholder="搜索代码或名称" aria-label="搜索股票代码或名称" />
          <kbd><span>⌘</span>K</kbd>
        </form>
        {suggestions.length > 0 && <div className="search-results">{suggestions.map(stock => <button key={stock.symbol} onClick={() => chooseStock(stock)} type="button"><span><b>{stock.symbol}</b><small>{stock.name}</small></span><em>{stock.market}</em></button>)}</div>}
      </div>
      <div className="nav-right"><button className="theme-toggle" onClick={toggleTheme} aria-label={`切换到${theme === 'light' ? '暗色' : '浅色'}主题`} title="切换主题">{theme === 'light' ? '☾' : '☼'}</button><span className="clock">{clock.toLocaleTimeString('zh-CN', { hour12: false })}</span></div>
    </header>

    <main className="dashboard" id="top">
      <div className="page-heading"><h1>市场概览</h1><div className="market-date">{clock.toLocaleDateString('zh-CN', { year: 'numeric', month: 'long', day: 'numeric' })}<span className="realtime-tag"><i />{quote ? '行情已连接' : '行情连接中'}</span></div></div>

      <section className="main-grid">
        <article className="primary-panel">
          <div className="instrument-title"><div className="ticker-badge">{quote?.symbol.slice(0, 1) ?? '指'}</div><div><h2>{quote?.name ?? '上证指数'} <small>{quote?.symbol ?? initialSymbol}</small></h2><p>{quote?.exchange ?? '上交所'} <span>·</span> {quote?.market ?? '指数'} <span>·</span> 演示数据</p></div></div>
          <div className="main-quote"><strong className={quoteColor}>{quote ? format(quote.price) : '—'}</strong><span className={`change-pill ${quoteColor}`}>{quote && quote.change >= 0 ? '+' : ''}{format(quote?.change ?? 0)} <b>({quote && quote.change_pct >= 0 ? '+' : ''}{format(quote?.change_pct ?? 0)}%)</b></span></div>
          <div className="chart-toolbar"><div className="period-tabs">{periodOptions.map(item => <button key={item} className={period === item ? 'selected' : ''} onClick={() => changePeriod(item)}>{item}</button>)}</div><div className="chart-type"><button className={!asCandles ? 'selected' : ''} onClick={() => setAsCandles(false)}>面积</button><button className={asCandles ? 'selected' : ''} onClick={() => setAsCandles(true)}>K 线</button></div></div>
          <div className="chart-readout"><span>{chartDate ? typeof chartDate === 'number' ? new Date(chartDate * 1000).toLocaleDateString('zh-CN') : chartDate : '—'}</span><span>开 <b>{hovered ? format(hovered.open) : format(quote?.open ?? 0)}</b></span><span>高 <b>{hovered ? format(hovered.high) : format(quote?.high ?? 0)}</b></span><span>低 <b>{hovered ? format(hovered.low) : format(quote?.low ?? 0)}</b></span><span>收 <b className={quoteColor}>{closeValue ? format(closeValue) : '—'}</b></span></div>
          {busy && <div className="chart-state"><span className="spinner" />正在同步行情…</div>}{error && <div className="chart-state error-state">{error} <button onClick={() => void load(symbol, period)}>重试</button></div>}
          <MainChart points={history} period={period} candles={asCandles} theme={theme} onHover={setHovered} />
          <div className="chart-foot"><span>成交量 <b>{compact(quote?.volume ?? 0)}</b></span><span>更新时间 {quote ? new Date(quote.timestamp).toLocaleTimeString('zh-CN', { hour12: false }) : '—'}</span></div>
          <div className="quote-strip"><div><span>今开</span><b>{format(quote?.open ?? 0)}</b></div><div><span>昨收</span><b>{format(quote?.prev_close ?? 0)}</b></div><div><span>最高</span><b className="up">{format(quote?.high ?? 0)}</b></div><div><span>最低</span><b className="down">{format(quote?.low ?? 0)}</b></div><div><span>成交额</span><b>{compact(quote?.turnover ?? 0)}</b></div></div>
        </article>

        <aside className="watch-panel">
          <div className="panel-heading"><h2>自选与指数</h2></div>
          <div className="watch-columns"><span>名称</span><span>最新价</span><span>涨跌幅</span></div>
          <div className="watch-list">{watchQuotes.length ? watchQuotes.map(item => <button className={`watch-row ${item.symbol === symbol ? 'current' : ''}`} key={item.symbol} onClick={() => chooseStock(item)}><span className="watch-identity"><i className="round-ticker">{item.symbol.slice(0, 1)}</i><span><b>{item.name}</b><small>{item.symbol}</small></span></span><span className="watch-price">{format(item.price)}</span><span className={`watch-change ${item.change_pct >= 0 ? 'up' : 'down'}`}>{item.change_pct >= 0 ? '+' : ''}{format(item.change_pct)}%</span></button>) : stocks.slice(0, 5).map(item => <button className="watch-row" key={item.symbol} onClick={() => chooseStock(item)}><span className="watch-identity"><i className="round-ticker">{item.symbol.slice(0, 1)}</i><span><b>{item.name}</b><small>{item.symbol}</small></span></span><span className="watch-price">—</span><span className="watch-change">—</span></button>)}</div>
          <div className="watch-footer"><span className="status-dot" />演示行情数据<button onClick={focusSearchToAdd}>＋ 搜索标的</button></div>
          <div className="side-market"><div className="side-market-head"><h3>大宗商品</h3></div><div className="commodity-row"><span><i className="commodity-icon gold">Au</i>黄金现货</span><b>2,341.80</b><em className="up">+0.42%</em></div><div className="commodity-row"><span><i className="commodity-icon oil">O</i>WTI 原油</span><b>78.26</b><em className="down">−0.31%</em></div></div>
        </aside>
      </section>

      <section className="macro-grid">
        <article className="macro-panel"><div className="macro-heading"><h3>市场资金流</h3><span className="macro-period">今日 · 估算</span></div><div className="macro-value-row"><strong className="down">−128.6<span>亿</span></strong><span className="down">主力净流出</span></div><Sparkline values={flowValues} color="#f23645" fill /><div className="flow-bar-label"><span>资金构成</span><span>净流向</span></div><div className="flow-bar"><i /><i /><i /></div><div className="flow-legend"><span><i className="flow-in" />超大单 <b>−48.2亿</b></span><span><i className="flow-mid" />大单 <b>−80.4亿</b></span></div></article>
        <article className="macro-panel"><div className="macro-heading"><h3>核心指数</h3><span className="macro-period">市场概览</span></div><div className="index-micro-row"><span><b>上证指数</b></span><Sparkline values={[42,45,41,52,49,55,53,60,57,68,64,71]} color="#089981" /><strong className="up">+0.82%</strong></div><div className="index-micro-row"><span><b>日经 225</b></span><Sparkline values={[65,58,61,55,52,57,48,44,48,39,42,34]} color="#f23645" /><strong className="down">−0.36%</strong></div><div className="index-micro-row"><span><b>沪深 300</b></span><Sparkline values={[35,39,37,44,41,50,48,55,52,60,57,66]} color="#089981" /><strong className="up">+0.54%</strong></div></article>
        <article className="macro-panel yield-panel"><div className="macro-heading"><h3>债券收益率</h3><span className="macro-period">国债 · 10 年</span></div><div className="yield-reading"><strong>3.76<span>%</span></strong><span className="down">−0.04 <small>今日</small></span></div><Sparkline values={yieldValues} color="#2962ff" fill /><div className="bond-list"><div><span>中国国债 10 年</span><b>3.76%</b><em className="down">−4bp</em></div><div><span>美国国债 10 年</span><b>4.28%</b><em className="up">+2bp</em></div></div></article>
      </section>
      <section className="intel-major-section" aria-labelledby="intel-major-title">
        <header className="intel-major-heading">
          <div><h2 id="intel-major-title">场外信息</h2></div>
          <p>上市公司公告、投资者讨论与全网资讯检索</p>
        </header>
        <div className="intel-entry-grid">
        <div className="intel-entry-card">
          <button
            className="intel-entry-button"
            type="button"
            aria-expanded={openIntel === 'announcement'}
            aria-controls="stock-intel-details"
            onClick={() => setOpenIntel(value => value === 'announcement' ? null : 'announcement')}
          >
            <span className="intel-entry-icon" aria-hidden="true">公</span>
            <span className="intel-entry-copy"><strong>个股公告情报</strong><small>东方财富上市公司公告</small></span>
            <span className="intel-entry-action">{openIntel === 'announcement' ? '收起详情' : '查看详情'}<span aria-hidden="true">{openIntel === 'announcement' ? '−' : '＋'}</span></span>
          </button>
        </div>
        <div className="intel-entry-card">
          <button
            className="intel-entry-button"
            type="button"
            aria-expanded={openIntel === 'hot_post'}
            aria-controls="stock-intel-details"
            onClick={() => setOpenIntel(value => value === 'hot_post' ? null : 'hot_post')}
          >
            <span className="intel-entry-icon hot-post-icon" aria-hidden="true">帖</span>
            <span className="intel-entry-copy"><strong>股吧热帖</strong><small>东方财富股吧</small></span>
            <span className="intel-entry-action">{openIntel === 'hot_post' ? '收起详情' : '查看详情'}<span aria-hidden="true">{openIntel === 'hot_post' ? '−' : '＋'}</span></span>
          </button>
        </div>
        <div className="intel-entry-card">
          <button
            className="intel-entry-button"
            type="button"
            aria-expanded={openIntel === 'search'}
            aria-controls="stock-intel-details"
            onClick={() => setOpenIntel(value => value === 'search' ? null : 'search')}
          >
            <span className="intel-entry-icon search-icon" aria-hidden="true">搜</span>
            <span className="intel-entry-copy"><strong>全网搜索热点</strong><small>博查 Web Search · 研报与机构观点</small></span>
            <span className="intel-entry-action">{openIntel === 'search' ? '收起详情' : '查看详情'}<span aria-hidden="true">{openIntel === 'search' ? '−' : '＋'}</span></span>
          </button>
        </div>
        </div>
        {openIntel && <div id="stock-intel-details"><StockIntelPanel kind={openIntel} initialCode={/^\d{6}$/.test(symbol) && !['000001', '399001', '000300'].includes(symbol) ? symbol : '600519'} /></div>}
      </section>
      <footer className="page-footer"><span>StockPulse <i>·</i> 以清晰的视角观察市场</span><span>市场数据仅用于界面展示与研究</span></footer>
    </main>
  </div>
}
