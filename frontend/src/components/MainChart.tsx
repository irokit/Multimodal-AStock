import { useEffect, useRef } from 'react'
import { AreaSeries, CandlestickSeries, ColorType, createChart, createSeriesMarkers, HistogramSeries, LineSeries, type IChartApi, type SeriesMarker, type Time } from 'lightweight-charts'
import type { Period, Point } from '../api'
import type { Theme } from '../context/ThemeContext'

const up = '#089981'
const down = '#f23645'
const alert = '#f5a623'

/** 成交量柱：异常放量用实色高亮，普通量保持淡色，涨跌方向仍用红绿区分。 */
function volumeColor(point: Point) {
  const trend = point.close >= point.open ? up : down
  return point.abnormal_volume ? trend : `${trend}26`
}

export function MainChart({ points, period, candles, theme, onHover, focusTime }: { points: Point[]; period: Period; candles: boolean; theme: Theme; onHover: (point: Point | null) => void; focusTime?: string | null }) {
  const container = useRef<HTMLDivElement>(null)
  const chart = useRef<IChartApi | null>(null)
  useEffect(() => {
    if (!container.current) return
    const dark = theme === 'dark'
    const colors = dark
      ? { bg: '#131722', text: '#868993', grid: '#1e222d', border: '#2a2e39' }
      : { bg: '#ffffff', text: '#5d6270', grid: '#f0f1f5', border: '#e0e3eb' }
    const instance = createChart(container.current, {
      width: container.current.clientWidth, height: 420,
      layout: { background: { type: ColorType.Solid, color: colors.bg }, textColor: colors.text, fontFamily: 'Inter, -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif', fontSize: 11 },
      grid: { vertLines: { color: colors.grid }, horzLines: { color: colors.grid } },
      rightPriceScale: { borderColor: colors.border, scaleMargins: { top: .12, bottom: .2 } },
      localization: { timeFormatter: (time: Time) => typeof time === 'number' ? new Date(time * 1000).toLocaleString('zh-CN', { timeZone: 'Asia/Shanghai', hour12: false }) : String(time) },
      timeScale: { borderColor: colors.border, timeVisible: typeof points[0]?.time === 'number', rightOffset: 3,
        tickMarkFormatter: (time: Time) => typeof time === 'number' ? new Date(time * 1000).toLocaleTimeString('zh-CN', { timeZone: 'Asia/Shanghai', hour: '2-digit', minute: '2-digit', hour12: false }) : String(time) },
      crosshair: { vertLine: { color: '#8b909c', width: 1, style: 2, labelBackgroundColor: dark ? '#2a2e39' : '#5d6270' }, horzLine: { color: '#8b909c', width: 1, style: 2, labelBackgroundColor: dark ? '#2a2e39' : '#5d6270' } },
    })
    chart.current = instance
    if (candles) {
      const candleSeries = instance.addSeries(CandlestickSeries, { upColor: up, downColor: down, borderVisible: false, wickUpColor: up, wickDownColor: down })
      candleSeries.setData(points.map(p => ({ time: p.time as Time, open: p.open, high: p.high, low: p.low, close: p.close })))
      // 价格轴标记：涨跌停用箭头，异常放量在 K 线实体上加琥珀色圆点。
      createSeriesMarkers(candleSeries, points.flatMap<SeriesMarker<Time>>(point => {
        const markers: SeriesMarker<Time>[] = []
        if (point.price_limit === 'limit_up') markers.push({ time: point.time as Time, position: 'belowBar', shape: 'arrowUp', color: up, text: '涨停', size: 1.6 })
        if (point.price_limit === 'limit_down') markers.push({ time: point.time as Time, position: 'aboveBar', shape: 'arrowDown', color: down, text: '跌停', size: 1.6 })
        if (point.abnormal_volume) markers.push({ time: point.time as Time, position: 'inBar', shape: 'circle', color: alert, size: 1.2 })
        return markers
      }), { zOrder: 'top' })
      instance.addSeries(LineSeries, { color: '#f5a623', lineWidth: 1, title: 'MA5' }).setData(points.filter(p => p.ma5 != null).map(p => ({ time: p.time as Time, value: p.ma5! })))
      instance.addSeries(LineSeries, { color: '#2962ff', lineWidth: 1, title: 'MA20' }).setData(points.filter(p => p.ma20 != null).map(p => ({ time: p.time as Time, value: p.ma20! })))
    } else {
      instance.addSeries(AreaSeries, { lineColor: up, topColor: '#08998135', bottomColor: '#08998100', lineWidth: 2, priceLineVisible: false })
        .setData(points.map(p => ({ time: p.time as Time, value: p.close })))
    }
    const volume = instance.addSeries(HistogramSeries, { priceScaleId: '', priceFormat: { type: 'volume' }, lastValueVisible: false, priceLineVisible: false })
    volume.setData(points.map(p => ({ time: p.time as Time, value: p.volume, color: volumeColor(p) })))
    // 成交量轴上直接标出异常放量及其量比，读者不用回头对照价格。
    createSeriesMarkers(volume, points.filter(p => p.abnormal_volume).map(point => ({
      time: point.time as Time, position: 'aboveBar' as const, shape: 'circle' as const, color: '#f5a623', size: 1,
      text: point.volume_ratio != null ? `${point.volume_ratio.toFixed(1)}×` : '异量',
    }) as SeriesMarker<Time>), { zOrder: 'top' })
    instance.priceScale('').applyOptions({ scaleMargins: { top: .84, bottom: 0 } })
    if (points.some(point => point.macd != null)) {
      const macd = instance.addSeries(LineSeries, { color: '#b05ccd', lineWidth: 1, title: 'MACD', priceLineVisible: false }, 1)
      const signal = instance.addSeries(LineSeries, { color: '#f5a623', lineWidth: 1, title: '信号线', priceLineVisible: false }, 1)
      macd.setData(points.flatMap(point => point.macd == null ? [] : [{ time: point.time as Time, value: point.macd }]))
      signal.setData(points.flatMap(point => point.signal == null ? [] : [{ time: point.time as Time, value: point.signal }]))
      instance.panes()[1].setHeight(110)
    }
    instance.timeScale().fitContent()
    const crosshair = (event: Parameters<typeof instance.subscribeCrosshairMove>[0] extends (arg: infer T) => void ? T : never) => {
      if (event.time == null) { onHover(null); return }
      const key = typeof event.time === 'object' ? `${event.time.year}-${String(event.time.month).padStart(2, '0')}-${String(event.time.day).padStart(2, '0')}` : String(event.time)
      onHover(points.find(point => String(point.time) === key) ?? null)
    }
    instance.subscribeCrosshairMove(crosshair)
    const observer = new ResizeObserver(entries => { const width = entries[0]?.contentRect.width; if (width) instance.applyOptions({ width }) })
    observer.observe(container.current)
    return () => { observer.disconnect(); instance.unsubscribeCrosshairMove(crosshair); instance.remove(); chart.current = null }
  }, [points, period, candles, theme, onHover])
  useEffect(() => {
    const instance = chart.current
    if (!instance) return
    const dark = theme === 'dark'
    const bg = dark ? '#131722' : '#ffffff'
    const text = dark ? '#868993' : '#5d6270'
    const grid = dark ? '#1e222d' : '#f0f1f5'
    const border = dark ? '#2a2e39' : '#e0e3eb'
    instance.applyOptions({
      layout: { background: { type: ColorType.Solid, color: bg }, textColor: text },
      grid: { vertLines: { color: grid }, horzLines: { color: grid } },
      rightPriceScale: { borderColor: border }, timeScale: { borderColor: border },
      crosshair: { vertLine: { labelBackgroundColor: dark ? '#2a2e39' : '#5d6270' }, horzLine: { labelBackgroundColor: dark ? '#2a2e39' : '#5d6270' } },
    })
  }, [theme])
  // 点击异动列表时把图滚到该 K 线附近，让标记位置一眼可见。
  // 这里只调整可见区间，不用十字光标 API：后者会反向触发 crosshair 事件并覆盖当前读数。
  useEffect(() => {
    const instance = chart.current
    if (!instance || !focusTime) return
    const index = points.findIndex(point => String(point.time) === focusTime)
    if (index < 0) return
    const span = 30
    try {
      instance.timeScale().setVisibleLogicalRange({ from: Math.max(0, index - span), to: Math.min(points.length + 2, index + span) })
    } catch { /* 图表已重建时忽略 */ }
  }, [focusTime, points])
  return <div className="main-chart" ref={container} />
}
