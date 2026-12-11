import { AlertTriangle, Cpu, Sparkles } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { toast } from 'sonner'
import { api, type JobBody } from '../api'
import { Button, Dialog, Field, Spinner, Switch } from '../components/ui'
import { cn, fmtEta } from '../lib/utils'
import { useStore, visibleStems } from '../store'
import type { JobKind, JobPreview } from '../types'

const KINDS: { k: JobKind; title: string; desc: string }[] = [
  { k: 'propagate', title: '★ 대표 전파', desc: '같은 제품의 ★ 대표 라벨을 SAM2 로 옮깁니다 (데스크톱 도구의 "SAM2 대표 전파"). 제품마다 대표를 먼저 지정하세요.' },
  { k: 'holes', title: '★ 대표 구멍 전파', desc: '대표를 정합해 관통 구멍만 옮기고, 구멍 경계를 SAM 으로 다듬습니다. 바깥 윤곽은 지금 라벨 그대로.' },
  { k: 'sam_box', title: 'SAM 다시 따기', desc: '지금 라벨의 인스턴스 상자를 SAM 에 줘서 경계를 다시 땁니다. 원래 마스크와 많이 다르면 원래 것을 둡니다.' },
]
const WHY: Record<string, string> = {
  done: '확정·제외됨', exemplar: '★ 대표', edited: '편집본 있음', auto: '자동 라벨 있음', no_exemplar: '같은 제품의 대표 없음',
}

export function AutoLabelDialog({ pid, stems, onClose }: { pid: string; stems: string[]; onClose: () => void }) {
  const st = useStore.getState()
  const visible = useMemo(() => visibleStems(st), []) // eslint-disable-line react-hooks/exhaustive-deps
  const total = st.order.length
  const [kind, setKind] = useState<JobKind>('propagate')
  const [scope, setScope] = useState<'sel' | 'visible' | 'all'>(stems.length ? 'sel' : visible.length < total ? 'visible' : 'all')
  const [incAuto, setIncAuto] = useState(true)
  const [incEdited, setIncEdited] = useState(false)
  const [incDone, setIncDone] = useState(false)
  const [maxEx, setMaxEx] = useState(3)
  const [minIou, setMinIou] = useState(0.5)
  const [pad, setPad] = useState(0.03)
  const [norm, setNorm] = useState(false)
  const [pv, setPv] = useState<JobPreview | null>(null)
  const [pvErr, setPvErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const body = (): JobBody => ({
    kind, stems: scope === 'sel' ? stems : scope === 'visible' ? visible : [],
    include_auto: incAuto, include_edited: incEdited, include_done: incDone, max_exemplars: maxEx, min_iou: minIou, pad, norm,
  })
  useEffect(() => {
    let alive = true
    setPvErr(null)
    const t = setTimeout(() => {
      api.jobPreview(pid, body()).then((r) => { if (alive) setPv(r) }).catch((e) => { if (alive) setPvErr((e as Error).message) })
    }, 150)
    return () => { alive = false; clearTimeout(t) }
  }, [kind, scope, incAuto, incEdited, incDone, maxEx]) // eslint-disable-line react-hooks/exhaustive-deps

  const submit = async () => {
    setBusy(true)
    try {
      const j = await api.jobSubmit(pid, body())
      toast.success(`${j.label} ${j.total.toLocaleString('ko-KR')}장을 대기열에 넣었습니다`, { action: { label: '대기열 보기', onClick: () => useStore.getState().setJobsOpen(true) } })
      void useStore.getState().loadJobs()
      onClose()
    } catch (e) { toast.error((e as Error).message) } finally { setBusy(false) }
  }
  const nScope = scope === 'sel' ? stems.length : scope === 'visible' ? visible.length : total
  const perImg = kind === 'sam_box' ? 0.15 : kind === 'holes' ? 0.6 : 0.5
  return (
    <Dialog open onOpenChange={(o) => { if (!o) onClose() }} title={<span className="flex items-center gap-2"><Sparkles className="size-4 text-accent" />자동 라벨</span>} width={620}
      description="모델 서버(GPU)의 공용 대기열에 넣습니다. 여러 사람이 걸어도 한 장씩 차례로(사람마다 번갈아) 처리하고, 편집기의 SAM 클릭은 대기열보다 먼저 처리됩니다."
      footer={<>
        {pv && <span className="text-[11px] text-muted">대기열: {pv.queue_images ? `${pv.queue_images.toLocaleString('ko-KR')}장 처리 중 (${pv.queue_users.join(', ')})` : '비어 있음'}</span>}
        <div className="ml-auto flex gap-2">
          <Button variant="ghost" onClick={onClose}>취소</Button>
          <Button variant="primary" onClick={submit} loading={busy} disabled={!pv?.ok}>{pv ? `${pv.n.toLocaleString('ko-KR')}장 대기열에 넣기` : '대기열에 넣기'}</Button>
        </div>
      </>}>
      <div className="flex flex-col gap-4">
        <div className="grid grid-cols-3 gap-2">
          {KINDS.map((k) => (
            <button key={k.k} type="button" onClick={() => setKind(k.k)}
              className={cn('flex flex-col gap-1 rounded-lg border p-2.5 text-left transition-colors', kind === k.k ? 'border-accent bg-accent-soft' : 'border-line hover:border-line-strong')}>
              <span className={cn('text-xs font-semibold', kind === k.k && 'text-accent')}>{k.title}</span>
              <span className="text-[11px] leading-snug text-muted">{k.desc}</span>
            </button>
          ))}
        </div>
        <Field label="대상">
          <div className="flex gap-1.5">
            {stems.length > 0 && <ScopeBtn on={scope === 'sel'} onClick={() => setScope('sel')}>선택한 {stems.length.toLocaleString('ko-KR')}장</ScopeBtn>}
            {visible.length < total && <ScopeBtn on={scope === 'visible'} onClick={() => setScope('visible')}>지금 목록(필터) {visible.length.toLocaleString('ko-KR')}장</ScopeBtn>}
            <ScopeBtn on={scope === 'all'} onClick={() => setScope('all')}>프로젝트 전체 {total.toLocaleString('ko-KR')}장</ScopeBtn>
          </div>
        </Field>
        <div className="grid grid-cols-2 gap-x-4 gap-y-3">
          <Switch checked={incAuto} onChange={setIncAuto} label="자동 라벨이 있어도 다시" description="끄면 자동 라벨이 없는 이미지만" />
          <Switch checked={incEdited} onChange={setIncEdited} label="편집본이 있어도" description="켜면 그 편집본을 지우고 자동 라벨로 대체 (주의)" />
          {kind === 'sam_box' && <Switch checked={incDone} onChange={setIncDone} label="확정·제외 이미지도" description="기본은 미검수만" />}
          {kind !== 'sam_box' && (
            <Field label={`대표를 몇 장까지 써 볼까 (${maxEx})`} hint="여럿이면 원본 라벨과 가장 잘 맞는 결과를 씁니다 (장수만큼 느려짐)">
              <input type="range" min={1} max={6} value={maxEx} onChange={(e) => setMaxEx(Number(e.target.value))} />
            </Field>
          )}
          {kind === 'sam_box' && (
            <>
              <Field label={`최소 IoU ${minIou.toFixed(2)}`} hint="원래 마스크와 이보다 덜 겹치면 원래 것을 둠"><input type="range" min={0} max={0.95} step={0.05} value={minIou} onChange={(e) => setMinIou(Number(e.target.value))} /></Field>
              <Field label={`상자 여유 ${Math.round(pad * 100)}%`}><input type="range" min={0} max={0.2} step={0.01} value={pad} onChange={(e) => setPad(Number(e.target.value))} /></Field>
            </>
          )}
          <Switch checked={norm} onChange={setNorm} label="밝기 펼쳐서 보내기" description="어두운 이미지에서 경계가 약할 때" />
        </div>
        <div className="rounded-lg border border-line bg-bg p-3 text-xs">
          {!pv && !pvErr && <div className="flex items-center gap-2 text-muted"><Spinner className="size-3.5" />대상 세는 중…</div>}
          {pvErr && <div className="text-err">{pvErr}</div>}
          {pv && (
            <div className="flex flex-col gap-1.5">
              <div className="flex items-baseline gap-2">
                <span className="font-mono text-xl text-accent">{pv.n.toLocaleString('ko-KR')}</span>
                <span className="text-muted">장 처리 (범위 {nScope.toLocaleString('ko-KR')}장 중)</span>
                {pv.n > 0 && <span className="ml-auto text-[11px] text-faint">예상 약 {fmtEta(pv.n * perImg * Math.max(1, pv.queue_users.length + 1))} (GPU·동시 작업에 따라)</span>}
              </div>
              {Object.keys(pv.skipped).length > 0 && (
                <div className="flex flex-wrap gap-x-3 gap-y-0.5 text-[11px] text-muted">
                  빠짐: {Object.entries(pv.skipped).map(([k, v]) => <span key={k}>{WHY[k] ?? k} {v.toLocaleString('ko-KR')}</span>)}
                </div>
              )}
              <div className="flex items-center gap-1.5 text-[11px] text-muted"><Cpu className="size-3.5" />모델 {pv.model ?? '없음'}</div>
              {pv.reason && <div className="flex items-start gap-1.5 text-[11px] text-warn"><AlertTriangle className="mt-px size-3.5 shrink-0" />{pv.reason}</div>}
              {pv.skipped.no_exemplar > 0 && kind !== 'sam_box' && <div className="text-[11px] text-faint">대표가 없는 제품은 편집기에서 한 장을 고쳐 ★ 대표(R)로 지정하면 대상에 들어옵니다.</div>}
            </div>
          )}
        </div>
        <p className="text-[11px] leading-relaxed text-faint">
          결과는 자동 라벨(labels_auto)로 쓰여 목록에 "자동"으로 보입니다. 확정하기 전에 훑어보세요 (목록 정렬: "자동: 원본과 차이 큰 것").
          계산하는 동안 누가 그 이미지를 열고 있거나 라벨이 바뀌면 그 장은 건너뜁니다.
        </p>
      </div>
    </Dialog>
  )
}

function ScopeBtn({ on, onClick, children }: { on: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button type="button" onClick={onClick} className={cn('h-7 rounded-md border px-2.5 text-xs', on ? 'border-transparent bg-accent-soft font-medium text-accent' : 'border-line text-muted hover:text-fg')}>{children}</button>
  )
}
