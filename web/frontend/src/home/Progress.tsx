import { cn } from '../lib/utils'
import type { Summary } from '../types'

/** 확정(초록) · 제외(빨강) · 경계(주황) · 남음(빈칸) */
export function ProgressBar({ s, className }: { s: Summary; className?: string }) {
  const pct = (n: number) => `${s.n ? (n / s.n) * 100 : 0}%`
  return (
    <div className={cn('flex h-1.5 overflow-hidden rounded-full bg-line', className)} title={`확정 ${s.ok} · 제외 ${s.reject}${s.discuss ? ` · 경계 ${s.discuss}` : ''} · 남음 ${s.pending}`}>
      <div className="bg-ok" style={{ width: pct(s.ok) }} />
      <div className="bg-err/80" style={{ width: pct(s.reject) }} />
      <div className="bg-warn" style={{ width: pct(s.discuss ?? 0) }} />
    </div>
  )
}
