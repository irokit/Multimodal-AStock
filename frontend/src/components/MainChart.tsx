import { useEffect, useRef } from 'react'
import { AreaSeries, CandlestickSeries, ColorType, createChart, HistogramSeries, type IChartApi, type Time } from 'lightweight-charts'
import type { Period, Point } from '../api'
import type { Theme } from '../context/ThemeContext'

export function MainChart({ points, period, candles, theme, onHover }: { points: Point[]; period: Period; candles: boolean; theme: Theme; onHover: (point: Point | null) => void }) {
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
      timeScale: { borderColor: colors.border, timeVisible: false, rightOffset: 3 },
      crosshair: { vertLine: { color: '#8b909c', width: 1, style: 2, labelBackgroundColor: dark ? '#2a2e39' : '#5d6270' }, horzLine: { color: '#8b909c', width: 1, style: 2, labelBackgroundColor: dark ? '#2a2e39' : '#5d6270' } },
    })
    chart.current = instance
    if (candles) {
      instance.addSeries(CandlestickSeries, { upColor: '#089981', downColor: '#f23645', borderVisible: false, wickUpColor: '#089981', wickDownColor: '#f23645' })
        .setData(points.map(p => ({ time: p.time as Time, open: p.open, high: p.high, low: p.low, close: p.close })))
    } else {
      instance.addSeries(AreaSeries, { lineColor: '#089981', topColor: '#08998135', bottomColor: '#08998100', lineWidth: 2, priceLineVisible: false })
        .setData(points.map(p => ({ time: p.time as Time, value: p.close })))
    }
    const volume = instance.addSeries(HistogramSeries, { priceScaleId: '', priceFormat: { type: 'volume' }, lastValueVisible: false, priceLineVisible: false })
    volume.setData(points.map(p => ({ time: p.time as Time, value: p.volume, color: `${p.close >= p.open ? '#089981' : '#f23645'}26` })))
    instance.priceScale('').applyOptions({ scaleMargins: { top: .84, bottom: 0 } })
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
  return <div className="main-chart" ref={container} />
}
