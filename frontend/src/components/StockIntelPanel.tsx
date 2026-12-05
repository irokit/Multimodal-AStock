import { useEffect, useState, type FormEvent } from 'react'
import { api, type IntelKind, type IntelSort, type StockIntelItem } from '../api'

type Props = { initialCode: string; kind: IntelKind }

const KIND_META: Record<IntelKind, { title: string; label: string; action: string; description: string; empty: string; busy: string; eyebrow: string }> = {
  announcement: {
    title: '个股公告情报',
    label: '东方财富公告',
    action: '抓取公告',
    description: '抓取上市公司公告，保留原文并清理格式与固定声明。',
    empty: '暂无已存公告，输入 6 位 A 股代码后抓取。',
    busy: '正在连接东方财富公告源…',
    eyebrow: 'EASTMONEY · A-SHARE',
  },
  hot_post: {
    title: '股吧热帖',
    label: '东方财富股吧热帖',
    action: '抓取热帖',
    description: '抓取个股股吧热帖正文，可按发布时间或互动热度排序，并清理网页标记与重复文本。',
    empty: '暂无已存热帖，输入 6 位 A 股代码后抓取。',
    busy: '正在连接东方财富股吧源…',
    eyebrow: 'EASTMONEY · A-SHARE',
  },
  search: {
    title: '全网搜索热点',
    label: '博查全网搜索',
    action: '搜索全网',
    description: '通过博查搜索接口检索该股的全网资讯，覆盖研报、机构观点与突发消息，补充单一财经站点的盲区。',
    empty: '暂无已存搜索结果，输入 6 位 A 股代码后搜索。',
    busy: '正在检索全网资讯…',
    eyebrow: 'BOCHA · WEB SEARCH',
  },
}

export function StockIntelPanel({ initialCode, kind }: Props) {
  const [query, setQuery] = useState(initialCode)
  const [items, setItems] = useState<StockIntelItem[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')
  const [rawIds, setRawIds] = useState<Set<number>>(new Set())
  const [sort, setSort] = useState<IntelSort>('time')

  const load = async (code: string, order: IntelSort) => {
    try {
      const result = await api.intel(code, kind, order)
      setItems(result.items)
      setError('')
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '读取失败')
    }
  }

  useEffect(() => {
    setQuery(initialCode)
    void load(initialCode, sort)
  }, [initialCode, kind])

  useEffect(() => {
    if (!query.trim()) return
    void load(query.trim().toUpperCase(), sort)
  }, [sort])

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    const code = query.trim().toUpperCase()
    if (!code) return
    setBusy(true)
    setError('')
    setMessage('')
    try {
      const result = await api.fetchIntel(code, kind)
      await load(result.query, sort)
      setMessage(`抓取 ${result.fetched} 条，新增 ${result.inserted} 条，重复跳过 ${result.skipped} 条`)
    } catch (reason) {
      const status = (reason as { status?: number } | null)?.status
      if (status === 404) {
        // 该股票在此数据源下没有记录，按中性提示处理而不是报错。
        setMessage('该股票在此数据源下暂无记录')
        await load(code, sort)
      } else {
        setError(reason instanceof Error ? reason.message : '抓取失败')
      }
    } finally {
      setBusy(false)
    }
  }

  const toggleRaw = (id: number) => {
    setRawIds(current => {
      const next = new Set(current)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  const isHotPost = kind === 'hot_post'
  const meta = KIND_META[kind]
  const sortOptions: { value: IntelSort; label: string }[] = isHotPost
    ? [{ value: 'time', label: '按时间' }, { value: 'hot', label: '按热度' }]
    : [{ value: 'time', label: '按时间' }]

  return <section className="stock-intel-section" aria-labelledby="intel-title">
      <header className="intel-header">
        <div><span className="intel-eyebrow">{meta.eyebrow}</span><h2 id="intel-title">{meta.title}</h2></div>
        <span className="intel-source-mark">{meta.label}</span>
      </header>
      <p className="intel-description">{meta.description}</p>
      <form className="intel-search" onSubmit={submit}>
        <label htmlFor="intel-code">A 股代码</label>
        <input id="intel-code" value={query} onChange={event => setQuery(event.target.value)} placeholder="例如 600519" maxLength={12} />
        <button type="submit" className="intel-fetch" disabled={busy}>{busy ? '抓取中…' : meta.action}</button>
        {sortOptions.length > 1 && <div className="intel-sort-wrap">
          <div className="intel-sort" role="group" aria-label="排序方式">
            {sortOptions.map(option => <button
              key={option.value}
              type="button"
              className={sort === option.value ? 'selected' : ''}
              aria-pressed={sort === option.value}
              onClick={() => setSort(option.value)}
            >{option.label}</button>)}
          </div>
        </div>}
      </form>
      {(message || error) && <p className={`intel-feedback ${error ? 'error' : ''}`} role="status">{error || message}</p>}
      <div className="intel-list">
        {items.map(item => <article className="intel-item" key={item.id}>
          <div className="intel-item-meta">
            <span>{item.stock_code}</span>
            {item.author && <span>{item.author}</span>}
            <span>{item.published_at || '时间未知'}</span>
            {isHotPost && <span>热度 {item.heat_score.toLocaleString('zh-CN')}</span>}
            <span>{meta.label}</span>
          </div>
          <h3><a href={item.url} target="_blank" rel="noreferrer">{item.title}</a></h3>
          <div className="intel-content-head">
            <span>{rawIds.has(item.id) ? '原始响应' : '清洗文本'}</span>
            <button type="button" onClick={() => toggleRaw(item.id)}>{rawIds.has(item.id) ? '查看清洗文本' : '查看原始数据'}</button>
          </div>
          <pre className="intel-content">{rawIds.has(item.id) ? item.raw_content : item.clean_content}</pre>
        </article>)}
        {!items.length && !busy && !error && <div className="intel-empty">{meta.empty}</div>}
        {busy && !items.length && <div className="intel-empty">{meta.busy}</div>}
      </div>
      <footer className="intel-footer">来源：{meta.label} · 原始响应以文本安全展示</footer>
  </section>
}
