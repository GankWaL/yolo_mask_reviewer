import { Check, ChevronDown, ChevronRight, Copy, MessageCircleQuestion, Plus, RotateCcw, Star, Trash2, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { toast } from 'sonner'
import { Badge, Kbd } from '../components/ui'
import { cn, copyText } from '../lib/utils'
import { STATUS_LABEL, classColor } from '../store'
import type { ItemPayload, Status } from '../types'
import { areaOf, type Inst } from './model'

type Op = 'grabcut' | 'fill_holes' | 'keep_largest' | 'smooth' | 'split'

export function Inspector(p: {
  pid: string
  data: ItemPayload | null
  insts: Inst[]
  sel: number | null
  multi: Set<number>
  names: Record<number, string>
  note: string
  setNote: (v: string) => void
  onSelect: (uid: number, add: boolean) => void
  onClass: (uid: number, cls: number) => void
  onDelete: (uid: number) => void
  onNew: () => void
  onMerge: () => void
  onOp: (op: Op) => void
  onCut: () => void
  onCodeClass: (m: 'to_code' | 'keep_code' | 'keep_largest') => void
  onDecide: (s: Status, advance: boolean) => void
  onExemplar: () => void
  onRevert: () => void
  onClearAuto: () => void
  onCode: (code: string, reset: boolean) => void
  onOpenStem: (stem: string) => void
  opBusy: string | null
  autoFill: boolean
  setAutoFill: (v: boolean) => void
}) {
  const d = p.data
  const [code, setCode] = useState('')
  const [showInfo, setShowInfo] = useState(() => localStorage.getItem('mr.showInfo') === '1')
  useEffect(() => { setCode(d?.code ?? '') }, [d?.stem, d?.code])
  if (!d) return <aside className="w-80 shrink-0 border-l border-line bg-panel" />
  const srcTone = d.src === 'reviewed' ? 'accent' : d.src === 'auto' ? 'warn' : 'neutral'
  const srcLabel = { reviewed: '편집본', auto: '자동 라벨', original: '원본 라벨', none: '라벨 없음' }[d.src] ?? d.src
  const codeCls = Object.entries(p.names).find(([, v]) => v === d.code)?.[0]
  return (
    <aside className="flex w-80 shrink-0 flex-col overflow-y-auto border-l border-line bg-panel">
      <section className="border-b border-line p-3">
        <div className="flex items-start gap-1.5">
          <span className="font-mono text-[11px] leading-snug break-all">{d.stem}</span>
          <button type="button" onClick={() => void copyText(d.stem).then(() => toast.success('이름을 복사했습니다'))} className="mt-0.5 shrink-0 text-faint hover:text-fg" title="복사"><Copy className="size-3" /></button>
        </div>
        <div className="mt-1.5 flex flex-wrap items-center gap-1">
          <Badge tone={d.status === 'ok' ? 'ok' : d.status === 'reject' ? 'err' : d.status === 'discuss' ? 'warn' : 'neutral'}>{STATUS_LABEL[d.status]}</Badge>
          <Badge tone={srcTone}>{srcLabel}</Badge>
          {d.exemplar && <Badge tone="warn"><Star className="size-3 fill-current" />대표</Badge>}
          {d.train_round && <Badge>학습 {d.train_round}{d.train_split ? ` · ${d.train_split}` : ''}</Badge>}
          {d.train_exclude && <Badge tone="err">학습 제외</Badge>}
        </div>
        <div className="mt-2 flex items-center gap-1.5">
          <span className="text-[11px] text-muted">제품코드</span>
          <input value={code} onChange={(e) => setCode(e.target.value.toUpperCase())} onKeyDown={(e) => { if (e.key === 'Enter' && code !== d.code) p.onCode(code, false) }}
            className={cn('h-6 w-32 rounded border bg-bg px-1.5 font-mono text-[11px] outline-none focus:border-accent', d.code_changed ? 'border-warn' : 'border-line')} />
          {code !== d.code && <button type="button" className="text-accent hover:text-fg" title="적용 (Enter)" onClick={() => p.onCode(code, false)}><Check className="size-3.5" /></button>}
          {d.code_changed && <button type="button" className="text-faint hover:text-fg" title={`원래 코드(${d.orig_code})로`} onClick={() => p.onCode('', true)}><RotateCcw className="size-3" /></button>}
        </div>
        <div className="mt-1 text-[11px] text-faint">
          {d.code_changed && <>원래 {d.orig_code} · </>}{codeCls == null ? <span className="text-warn">클래스 목록에 없는 코드</span> : <>클래스 {codeCls}</>}
          {d.model_code && d.model_code !== d.code && <> · 모델 판정 {d.model_code}</>}
          {' · '}같은 제품 ★ {d.n_exemplars_code}
        </div>
        {d.auto && (
          <div className="mt-2 rounded-md bg-hover px-2 py-1.5 text-[11px] leading-relaxed text-muted">
            <div>자동: <span className="font-mono text-fg">{d.auto.source}</span>{d.auto.model ? ` (${d.auto.model})` : ''}</div>
            <div>
              {d.auto.score != null && <>점수 {Number(d.auto.score).toFixed(2)} · </>}
              {d.auto.diff != null && <>원본과 차이 <span className={cn(Number(d.auto.diff) >= 0.05 && 'text-warn')}>{Number(d.auto.diff).toFixed(3)}</span> · </>}
              {d.auto.at?.slice(5, 16)}{d.auto.by ? ` · ${d.auto.by}` : ''}
            </div>
            {d.auto.ref && <button type="button" className="text-accent hover:underline" onClick={() => p.onOpenStem(d.auto!.ref!)} title={d.auto.ref}>기준 대표 열기</button>}
          </div>
        )}
        {d.refine_reasons && d.refine_reasons.length > 0 && <div className="mt-1.5 text-[11px] text-warn">보정 사유: {d.refine_reasons.join(', ')}</div>}
        <button type="button" onClick={() => { setShowInfo(!showInfo); localStorage.setItem('mr.showInfo', showInfo ? '0' : '1') }} className="mt-2 flex items-center gap-1 text-[11px] text-muted hover:text-fg">
          {showInfo ? <ChevronDown className="size-3" /> : <ChevronRight className="size-3" />}manifest 정보
        </button>
        {showInfo && (
          <div className="mt-1 grid grid-cols-[auto_1fr] gap-x-2 gap-y-0.5 font-mono text-[10px]">
            {Object.entries(d.info ?? {}).filter(([k]) => k !== 'stem').map(([k, v]) => (
              <div key={k} className="contents"><span className="text-faint">{k}</span><span className="truncate text-muted" title={String(v)}>{String(v)}</span></div>
            ))}
          </div>
        )}
        {d.origins && d.origins.length > 0 && (
          <div className="mt-2 rounded-md bg-warn/10 px-2 py-1.5 text-[11px] leading-relaxed text-muted">
            <div className="flex items-center gap-1 font-medium text-warn"><MessageCircleQuestion className="size-3.5" />경계로 둔 곳</div>
            {d.origins.map((o) => <div key={o.id}>{o.name ?? o.id}{o.owner ? ` · 담당 ${o.owner}` : ''}</div>)}
          </div>
        )}
        {d.discussed_in && <div className="mt-1.5 text-[11px] text-muted">논의에서 정함: {d.discussed_in}</div>}
        {d.by && <div className="mt-1.5 text-[10px] text-faint">마지막 {d.by} · {d.updated?.slice(5, 16)}</div>}
      </section>

      <section className="border-b border-line p-3">
        <div className="grid grid-cols-2 gap-1.5">
          <DecideBtn onClick={() => p.onDecide('ok', true)} k="Space" tone="primary" on={d.status === 'ok'}>확정 + 다음</DecideBtn>
          <DecideBtn onClick={() => p.onDecide('reject', true)} k="X" tone="err" on={d.status === 'reject'}>제외 + 다음</DecideBtn>
          <DecideBtn onClick={() => p.onDecide('discuss', true)} k="I" tone="warn" on={d.status === 'discuss'}
            title="경계: 클래스 분류가 애매함 — 나중에 여럿이 같이 보고 정합니다"><span className="flex items-center gap-1"><MessageCircleQuestion className="size-3" />경계 + 다음</span></DecideBtn>
          <DecideBtn onClick={() => p.onDecide('pending', false)} k="W" on={d.status === 'pending'}>보류(미검수)</DecideBtn>
          <DecideBtn onClick={p.onExemplar} k="R" tone="warn" on={d.exemplar} className="col-span-2"><span className="flex items-center gap-1"><Star className={cn('size-3', d.exemplar && 'fill-current')} />{d.exemplar ? '대표 해제' : '대표 지정'}</span></DecideBtn>
        </div>
        <p className="mt-2 text-[11px] leading-snug text-faint">
          경계(I)는 클래스가 애매할 때 — 메모에 헷갈린 클래스를 적어 두면 나중에 같이 볼 때 좋습니다.
          대표(★)는 지금 라벨을 편집본으로 고정하고 확정하며, 같은 제품에 전파할 기준이 됩니다.
        </p>
      </section>

      <section className="border-b border-line p-3">
        <div className="mb-1.5 flex items-center gap-2">
          <span className="text-xs font-semibold">인스턴스 {p.insts.length}</span>
          <span className="text-[11px] text-faint">Tab · Ctrl+클릭 여러 개</span>
          <button type="button" className="ml-auto flex items-center gap-0.5 rounded px-1.5 py-0.5 text-[11px] text-muted hover:bg-hover hover:text-fg" onClick={p.onNew} title="새 인스턴스 (N)"><Plus className="size-3" />새로</button>
        </div>
        <div className="flex max-h-56 flex-col gap-0.5 overflow-y-auto">
          {p.insts.length === 0 && <div className="rounded-md bg-hover px-2 py-3 text-center text-[11px] text-faint">인스턴스 없음</div>}
          {p.insts.map((i, k) => (
            <div key={i.uid} onClick={(e) => p.onSelect(i.uid, e.ctrlKey || e.metaKey || e.shiftKey)}
              className={cn('group flex cursor-pointer items-center gap-1.5 rounded-md px-1.5 py-1 text-[11px]',
                i.uid === p.sel ? 'bg-accent-soft' : p.multi.has(i.uid) ? 'bg-warn/10' : 'hover:bg-hover')}>
              <span className="w-4 text-right font-mono text-faint">{k + 1}</span>
              <span className="size-2.5 shrink-0 rounded-sm" style={{ background: classColor(i.cls) }} />
              <select value={i.cls} onClick={(e) => e.stopPropagation()} onChange={(e) => p.onClass(i.uid, Number(e.target.value))}
                className={cn('w-36 min-w-0 truncate bg-transparent font-mono text-[11px] outline-none', String(i.cls) !== codeCls && codeCls != null && 'text-warn')}>
                {Object.entries(p.names).map(([c, n]) => <option key={c} value={c}>{c}: {n}</option>)}
              </select>
              <span className="ml-auto font-mono whitespace-nowrap text-faint">{areaOf(i).toLocaleString('ko-KR')}</span>
              {i.rev > 0 && <span className="size-1.5 shrink-0 rounded-full bg-warn" title="고침" />}
              <button type="button" className="text-faint opacity-0 group-hover:opacity-100 hover:text-err" onClick={(e) => { e.stopPropagation(); p.onDelete(i.uid) }} title="삭제 (Del)"><Trash2 className="size-3" /></button>
            </div>
          ))}
        </div>
        <div className="mt-2 grid grid-cols-2 gap-1">
          <OpBtn onClick={() => p.onOp('grabcut')} k="G" busy={p.opBusy === 'grabcut'}>GrabCut 보정</OpBtn>
          <OpBtn onClick={() => p.onOp('fill_holes')} busy={p.opBusy === 'fill_holes'}>구멍 채우기</OpBtn>
          <OpBtn onClick={() => p.onOp('keep_largest')} busy={p.opBusy === 'keep_largest'}>최대 조각만</OpBtn>
          <OpBtn onClick={() => p.onOp('smooth')} busy={p.opBusy === 'smooth'}>가장자리 정리</OpBtn>
          <OpBtn onClick={() => p.onOp('split')} busy={p.opBusy === 'split'}>조각 분리</OpBtn>
          <OpBtn onClick={p.onCut} k="K">자르기</OpBtn>
          <OpBtn onClick={p.onMerge}>선택 병합</OpBtn>
          <OpBtn onClick={() => p.onCodeClass('keep_largest')} k="L">최대 마스크만</OpBtn>
          <OpBtn onClick={() => p.onCodeClass('to_code')} k="J">클래스 → 제품코드</OpBtn>
          <OpBtn onClick={() => p.onCodeClass('keep_code')} k="Q">제품코드 마스크만</OpBtn>
        </div>
        <label className="mt-2 flex cursor-pointer items-center gap-1.5 text-[11px] text-muted hover:text-fg"
          title={'켜면 브러시·폴리곤·완드·SAM 으로 더한 직후 그 인스턴스의 막힌 구멍을 바로 채운다 ([구멍 채우기] 와 같음).\n지우개·빼기로 일부러 낸 구멍은 건드리지 않는다. Ctrl+Z 한 번이면 칠한 것까지 함께 되돌린다.\n관통 구멍이 있는 부품이면 끄고 쓴다'}>
          <input type="checkbox" className="accent-accent" checked={p.autoFill} onChange={(e) => p.setAutoFill(e.target.checked)} />
          구멍 자동 채우기
        </label>
      </section>

      <section className="border-b border-line p-3">
        <div className="mb-1.5 text-xs font-semibold">메모</div>
        <textarea value={p.note} onChange={(e) => p.setNote(e.target.value)} rows={3}
          placeholder={d.status === 'discuss' ? '어떤 클래스 사이에서 헷갈렸는지 (예: dirt ↔ waterstain, 경계가 흐림)' : '이 이미지에 남길 메모 (넘어갈 때 저장)'}
          className={cn('w-full resize-y rounded-md border bg-bg p-2 text-xs outline-none focus:border-accent', d.status === 'discuss' && !p.note ? 'border-warn/60' : 'border-line')} />
      </section>

      <section className="flex flex-wrap gap-1.5 p-3">
        <button type="button" disabled={!d.edited} onClick={p.onRevert} className="flex items-center gap-1 rounded-md border border-line px-2 py-1 text-[11px] text-muted hover:bg-hover hover:text-fg disabled:opacity-40" title="편집본을 지우고 자동(없으면 원본) 라벨로">
          <RotateCcw className="size-3" />편집본 지우기
        </button>
        <button type="button" disabled={!d.has_auto} onClick={p.onClearAuto} className="flex items-center gap-1 rounded-md border border-line px-2 py-1 text-[11px] text-muted hover:bg-hover hover:text-fg disabled:opacity-40">
          <X className="size-3" />자동 라벨 지우기
        </button>
      </section>
    </aside>
  )
}

function DecideBtn({ children, onClick, k, tone, on, title, className }: { children: React.ReactNode; onClick: () => void; k: string; tone?: 'primary' | 'err' | 'warn'; on?: boolean; title?: string; className?: string }) {
  return (
    <button type="button" onClick={onClick} title={title}
      className={cn(className, 'flex h-8 items-center justify-between gap-1 rounded-md border px-2 text-xs font-medium whitespace-nowrap transition-colors',
        tone === 'primary' ? 'border-transparent bg-accent text-accent-fg hover:brightness-110'
          : tone === 'err' ? 'border-err/40 text-err hover:bg-err/10'
            : tone === 'warn' ? 'border-warn/40 text-warn hover:bg-warn/10'
              : 'border-line text-fg hover:bg-hover',
        on && tone !== 'primary' && 'ring-1 ring-current', on && tone === 'primary' && 'ring-2 ring-accent/40')}>
      {children}<Kbd>{k}</Kbd>
    </button>
  )
}

function OpBtn({ children, onClick, k, busy }: { children: React.ReactNode; onClick: () => void; k?: string; busy?: boolean }) {
  return (
    <button type="button" onClick={onClick} disabled={busy}
      className="flex h-7 items-center justify-between gap-1 rounded-md border border-line px-2 text-[11px] text-fg hover:bg-hover disabled:opacity-50">
      <span className="truncate">{busy ? '…' : children}</span>{k && <span className="font-mono text-[9px] text-faint">{k}</span>}
    </button>
  )
}
