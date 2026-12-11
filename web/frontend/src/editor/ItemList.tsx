import { CheckSquare, ChevronDown, Search, Square, Star, X } from 'lucide-react'
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { toast } from 'sonner'
import { api, type BulkAction } from '../api'
import { confirmDialog } from '../components/confirm'
import { Spinner } from '../components/ui'
import { cn, stemTail } from '../lib/utils'
import { SRC_LABEL, STATUS_DOT, STATUS_HINT, STATUS_LABEL, STATUSES, useStore, visibleStems, type SortKey } from '../store'
import type { Status } from '../types'
import { flushEditor, openStem } from './nav'

const ROW_H = 50

export function ItemList({ onAutoLabel }: { onAutoLabel: (stems: string[]) => void }) {
  const pid = useStore((s) => s.pid)!
  const imgRev = useStore((s) => s.imgRev)
  const order = useStore((s) => s.order)
  const rows = useStore((s) => s.rows)
  const filters = useStore((s) => s.filters)
  const setFilters = useStore((s) => s.setFilters)
  const selected = useStore((s) => s.selected)
  const setSelected = useStore((s) => s.setSelected)
  const anchor = useStore((s) => s.anchor)
  const current = useStore((s) => s.current)
  const viewers = useStore((s) => s.viewers)
  const busy = useStore((s) => s.busy)
  const user = useStore((s) => s.user)
  const [q, setQ] = useState(filters.q)
  useEffect(() => { const t = setTimeout(() => { if (q !== filters.q) setFilters({ q }) }, 200); return () => clearTimeout(t) }, [q]) // eslint-disable-line react-hooks/exhaustive-deps

  const list = useMemo(() => visibleStems({ order, rows, filters, user }), [order, rows, filters, user])
  const counts = useMemo(() => {
    const c = { all: 0, pending: 0, ok: 0, reject: 0, discuss: 0, r: 0, a: 0, o: 0, ex: 0 }
    const codes = new Map<string, number>()
    for (const r of rows.values()) {
      c.all++
      c[r.status]++
      c[r.src]++
      c.ex += r.ex ? 1 : 0
      codes.set(r.code, (codes.get(r.code) ?? 0) + 1)
    }
    return { ...c, codes: [...codes.entries()].sort((a, b) => a[0].localeCompare(b[0])) }
  }, [rows])
  const viewerOf = useMemo(() => {
    const m = new Map<string, string[]>()
    for (const [u, s] of Object.entries(viewers)) if (s && u !== user) m.set(s, [...(m.get(s) ?? []), u])
    return m
  }, [viewers, user])

  // 가상 목록: 보이는 줄만 그린다 (수만 장도 가볍게)
  const box = useRef<HTMLDivElement>(null)
  const [scroll, setScroll] = useState(0)
  const [hgt, setHgt] = useState(600)
  useLayoutEffect(() => {
    const el = box.current
    if (!el) return
    const ro = new ResizeObserver(() => setHgt(el.clientHeight))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  // 지금 이미지가 목록 밖에 있으면 보이게
  useEffect(() => {
    const el = box.current
    if (!el || !current) return
    const k = list.indexOf(current)
    if (k < 0) return
    const top = k * ROW_H
    if (top < el.scrollTop) el.scrollTop = top - ROW_H
    else if (top + ROW_H > el.scrollTop + el.clientHeight) el.scrollTop = top - el.clientHeight + ROW_H * 2
  }, [current, list])
  const start = Math.max(0, Math.floor(scroll / ROW_H) - 6)
  const end = Math.min(list.length, Math.ceil((scroll + hgt) / ROW_H) + 6)

  const click = (e: React.MouseEvent, stem: string) => {
    if (e.shiftKey && anchor) {
      const a = list.indexOf(anchor), b = list.indexOf(stem)
      if (a >= 0 && b >= 0) {
        const s = new Set(selected)
        for (let k = Math.min(a, b); k <= Math.max(a, b); k++) s.add(list[k])
        setSelected(s)
        return
      }
    }
    if (e.ctrlKey || e.metaKey) {
      const s = new Set(selected)
      if (s.has(stem)) s.delete(stem)
      else s.add(stem)
      setSelected(s, stem)
      return
    }
    setSelected(new Set(), stem)
    openStem(stem)
  }
  const toggle = (stem: string) => {
    const s = new Set(selected)
    if (s.has(stem)) s.delete(stem)
    else s.add(stem)
    setSelected(s, stem)
  }

  const sel = [...selected].filter((s) => rows.has(s))
  const bulk = async (action: BulkAction, value?: string, label?: string, confirm?: string) => {
    if (!sel.length) return
    if (confirm && !(await confirmDialog({ title: label ?? '일괄 작업', body: <>{sel.length.toLocaleString('ko-KR')}장{confirm}</>, confirm: '진행', danger: action === 'clear_auto' }))) return
    if (!(await flushEditor())) return
    try {
      const r = await api.bulk(pid, sel, action, value)
      useStore.getState().mergeRows(r.rows)
      let msg = `${label ?? action}: ${r.result.changed.toLocaleString('ko-KR')}장 변경`
      if (r.result.no_class && Object.keys(r.result.no_class as object).length) msg += ` (클래스 목록에 없는 코드 ${Object.values(r.result.no_class as Record<string, number>).reduce((a, b) => a + b, 0)}장 건너뜀)`
      toast.success(msg)
      if (current && sel.includes(current) && ['code_class', 'clear_auto'].includes(action)) openStem(current)
    } catch (e) { toast.error((e as Error).message) }
  }
  const [more, setMore] = useState(false)

  return (
    <div className="flex w-[300px] shrink-0 flex-col border-r border-line bg-panel">
      {/* 필터 */}
      <div className="flex flex-col gap-1.5 border-b border-line p-2">
        <div className="relative">
          <Search className="absolute top-1/2 left-2 size-3.5 -translate-y-1/2 text-faint" />
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="이름 · 제품코드 · 메모 검색"
            className="h-7 w-full rounded-md border border-line bg-bg pr-6 pl-7 text-xs outline-none focus:border-accent" />
          {q && <button type="button" onClick={() => setQ('')} className="absolute top-1/2 right-1.5 -translate-y-1/2 text-faint hover:text-fg"><X className="size-3" /></button>}
        </div>
        <div className="flex flex-wrap gap-1">
          {(['all', ...STATUSES] as const).map((s) => (
            <FChip key={s} on={filters.status === s} onClick={() => setFilters({ status: s })} n={s === 'all' ? counts.all : counts[s]}
              dot={s === 'all' ? undefined : s === 'pending' ? 'bg-faint' : STATUS_DOT[s]} title={s === 'all' ? undefined : STATUS_HINT[s]}>
              {s === 'all' ? '전체' : STATUS_LABEL[s]}
            </FChip>
          ))}
        </div>
        <div className="flex flex-wrap gap-1">
          {(['all', 'r', 'a', 'o'] as const).map((s) => (
            <FChip key={s} on={filters.src === s} onClick={() => setFilters({ src: s })} n={s === 'all' ? undefined : counts[s]}>{s === 'all' ? '라벨 전부' : SRC_LABEL[s]}</FChip>
          ))}
          <FChip on={filters.ex === 'yes'} onClick={() => setFilters({ ex: filters.ex === 'yes' ? 'all' : 'yes' })} n={counts.ex}><Star className="size-3" />대표</FChip>
          <FChip on={filters.mine} onClick={() => setFilters({ mine: !filters.mine })}>내가 고친 것</FChip>
        </div>
        <div className="flex gap-1">
          <select value={filters.code} onChange={(e) => setFilters({ code: e.target.value })} className="h-6 min-w-0 flex-1 rounded border border-line bg-bg px-1 font-mono text-[11px]">
            <option value="">제품코드 전체 ({counts.codes.length})</option>
            {counts.codes.map(([c, n]) => <option key={c} value={c}>{c || '(없음)'} · {n}</option>)}
          </select>
          <select value={filters.sort} onChange={(e) => setFilters({ sort: e.target.value as SortKey })} className="h-6 rounded border border-line bg-bg px-1 text-[11px]" title="정렬">
            <option value="order">원래 순서</option>
            <option value="code">제품코드</option>
            <option value="updated">최근 고친 것</option>
            <option value="diff">자동: 원본과 차이 큰 것</option>
            <option value="score">자동: 점수 낮은 것</option>
          </select>
        </div>
        <div className="flex items-center gap-2 text-[11px] text-faint">
          <span>{list.length.toLocaleString('ko-KR')}장 보임</span>
          <button type="button" className="ml-auto hover:text-fg" onClick={() => setSelected(new Set(list), null)}>보이는 것 모두 선택</button>
        </div>
      </div>

      {/* 선택 일괄 작업 */}
      {sel.length > 0 && (
        <div className="flex flex-col gap-1 border-b border-line bg-accent-soft/50 p-2">
          <div className="flex items-center gap-1.5 text-[11px]">
            <span className="font-semibold text-accent">{sel.length.toLocaleString('ko-KR')}장 선택</span>
            <button type="button" className="ml-auto text-muted hover:text-fg" onClick={() => setSelected(new Set(), null)}>선택 해제</button>
          </div>
          <div className="flex flex-wrap gap-1">
            <BBtn onClick={() => void bulk('status', 'ok', '일괄 확정', '을 확정으로 바꿀까요?')}>확정</BBtn>
            <BBtn onClick={() => void bulk('status', 'reject', '일괄 제외', '을 제외로 바꿀까요?')}>제외</BBtn>
            <BBtn onClick={() => void bulk('status', 'discuss', '일괄 경계', '을 경계(클래스 논의 필요)로 바꿀까요?')}>경계</BBtn>
            <BBtn onClick={() => void bulk('status', 'pending', '미검수로', '을 미검수로 되돌릴까요?')}>미검수</BBtn>
            <BBtn onClick={() => onAutoLabel(sel)} tone="accent">자동 라벨…</BBtn>
            <BBtn onClick={() => setMore(!more)}>더 <ChevronDown className="size-3" /></BBtn>
          </div>
          {more && (
            <div className="flex flex-wrap gap-1">
              <BBtn onClick={async () => {
                const v = window.prompt(`${sel.length}장의 제품코드를 무엇으로 바꿀까요?`)
                if (v && v.trim()) void bulk('code', v.trim(), '제품코드 변경')
              }}>제품코드 변경</BBtn>
              <BBtn onClick={() => void bulk('code_reset', undefined, '제품코드 원래대로', '의 제품코드를 원래대로 되돌릴까요?')}>코드 원래대로</BBtn>
              <BBtn onClick={() => void bulk('code_class', 'to_code', '클래스 → 제품코드', '의 모든 인스턴스 클래스를 각 이미지의 제품코드로 바꿀까요? 편집본으로 저장됩니다.')}>클래스→코드</BBtn>
              <BBtn onClick={() => void bulk('code_class', 'keep_code', '제품코드 마스크만', '에서 제품코드 클래스 마스크만 남길까요? (없으면 화면 중앙 마스크를 제품코드 클래스로) 편집본으로 저장됩니다.')}>코드 마스크만</BBtn>
              <BBtn onClick={() => void bulk('code_class', 'keep_largest', '최대 마스크만', '에서 가장 넓은 마스크만 남길까요? 편집본으로 저장됩니다.')}>최대 마스크만</BBtn>
              <BBtn onClick={() => void bulk('clear_exemplar', undefined, '대표 해제', '의 ★ 대표를 해제할까요?')}>대표 해제</BBtn>
              <BBtn onClick={() => void bulk('clear_auto', undefined, '자동 라벨 지우기', '의 자동 라벨(labels_auto)을 지울까요? 편집본은 그대로입니다.')}>자동 라벨 지우기</BBtn>
            </div>
          )}
        </div>
      )}

      {/* 목록 */}
      <div ref={box} className="relative min-h-0 flex-1 overflow-y-auto" onScroll={(e) => setScroll((e.target as HTMLDivElement).scrollTop)}>
        <div style={{ height: list.length * ROW_H }} />
        {list.slice(start, end).map((stem, k) => {
          const r = rows.get(stem)!
          const i = start + k
          const isCur = stem === current
          const isSel = selected.has(stem)
          const vs = viewerOf.get(stem)
          return (
            <div key={stem} data-stem={stem} onClick={(e) => click(e, stem)} style={{ top: i * ROW_H, height: ROW_H }}
              className={cn('group absolute inset-x-0 flex cursor-pointer items-center gap-2 border-b border-line/60 px-2',
                isCur ? 'bg-accent-soft' : isSel ? 'bg-accent-soft/50' : 'hover:bg-hover')}>
              <button type="button" onClick={(e) => { e.stopPropagation(); toggle(stem) }} className={cn('text-faint hover:text-fg', !isSel && 'opacity-0 group-hover:opacity-100')}>
                {isSel ? <CheckSquare className="size-3.5 text-accent" /> : <Square className="size-3.5" />}
              </button>
              <div className="relative size-10 shrink-0 overflow-hidden rounded bg-canvas">
                <img src={api.thumbUrl(pid, stem) + (imgRev ? `?r=${imgRev}` : '')} loading="lazy" decoding="async" className="size-full object-contain" />
                {r.ex ? <Star className="absolute top-0.5 left-0.5 size-3 fill-warn text-warn drop-shadow" /> : null}
                {busy.has(stem) && <div className="absolute inset-0 grid place-items-center bg-black/50"><Spinner className="size-3.5 text-white" /></div>}
              </div>
              <div className="min-w-0 flex-1">
                <div className={cn('truncate font-mono text-[11px]', isCur ? 'text-fg' : 'text-muted')} title={stem}>{stemTail(stem, 30)}</div>
                <div className="mt-0.5 flex items-center gap-1 overflow-hidden text-[10px] whitespace-nowrap">
                  <span className={cn('shrink-0 font-mono', r.ocode ? 'text-warn' : 'text-faint')} title={r.ocode ? `원래 ${r.ocode}` : ''}>{r.code || '-'}</span>
                  <span className={cn('shrink-0 rounded px-1', r.src === 'r' ? 'bg-accent-soft text-accent' : r.src === 'a' ? 'bg-warn/14 text-warn' : 'bg-hover text-faint')}>{SRC_LABEL[r.src]}</span>
                  {r.src === 'a' && r.diff != null && r.diff >= 0.05 && <span className="shrink-0 text-warn" title="자동 라벨이 원본과 많이 다름">Δ{r.diff.toFixed(2)}</span>}
                  {r.note && <span className="min-w-0 truncate text-faint" title={r.note}>{r.note}</span>}
                </div>
              </div>
              <div className="flex shrink-0 flex-col items-end gap-0.5">
                <StatusDot s={r.status} by={r.by} />
                {vs && <span className="max-w-14 truncate rounded bg-warn/80 px-1 text-[9px] font-medium text-black" title={`${vs.join(', ')} 님이 보는 중`}>{vs[0]}</span>}
              </div>
            </div>
          )
        })}
        {list.length === 0 && <div className="absolute inset-x-0 top-10 text-center text-xs text-faint">조건에 맞는 이미지가 없습니다</div>}
      </div>
    </div>
  )
}

function StatusDot({ s, by }: { s: Status; by?: string }) {
  return <span className={cn('size-2 rounded-full', STATUS_DOT[s])} title={STATUS_LABEL[s] + (by && s !== 'pending' ? ` · ${by}` : '')} />
}

function FChip({ on, onClick, children, n, dot, title }: { on: boolean; onClick: () => void; children: React.ReactNode; n?: number; dot?: string; title?: string }) {
  return (
    <button type="button" onClick={onClick} title={title}
      className={cn('inline-flex h-5 items-center gap-1 rounded border px-1.5 text-[10px] whitespace-nowrap',
        on ? 'border-transparent bg-accent-soft font-medium text-accent' : 'border-line text-muted hover:border-line-strong hover:text-fg')}>
      {dot && <span className={cn('size-1.5 rounded-full', dot)} />}
      {children}
      {n != null && <span className="font-mono opacity-70">{n.toLocaleString('ko-KR')}</span>}
    </button>
  )
}

function BBtn({ children, onClick, tone }: { children: React.ReactNode; onClick: () => void; tone?: 'accent' }) {
  return (
    <button type="button" onClick={onClick}
      className={cn('inline-flex h-6 items-center gap-0.5 rounded border px-1.5 text-[11px]', tone === 'accent' ? 'border-transparent bg-accent text-accent-fg hover:brightness-110' : 'border-line bg-panel hover:bg-hover')}>
      {children}
    </button>
  )
}
