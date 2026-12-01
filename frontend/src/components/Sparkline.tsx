export function Sparkline({ values, color, fill = false }: { values: number[]; color: string; fill?: boolean }) {
  const width = 220, height = 54, pad = 3
  const min = Math.min(...values), max = Math.max(...values), span = max - min || 1
  const coordinates = values.map((value, index) => `${pad + index * (width - pad * 2) / (values.length - 1)},${height - pad - (value - min) / span * (height - pad * 2)}`)
  const path = `M ${coordinates.join(' L ')}`
  return <svg className="sparkline" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden="true">
    {fill && <path d={`${path} L ${width - pad},${height} L ${pad},${height} Z`} fill={color} opacity=".11" />}
    <path d={path} fill="none" stroke={color} strokeWidth="2" vectorEffect="non-scaling-stroke" />
  </svg>
}
