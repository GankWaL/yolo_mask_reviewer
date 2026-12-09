import { AlertTriangle, CheckCircle2, MessageCircleQuestion } from 'lucide-react'
import { useEffect, useState } from 'react'
import { toast } from 'sonner'
import { api } from '../api'
import { Button, Dialog, Field, Input, Select, Spinner, Switch } from '../components/ui'
import { cn, fmtInt, stemTail } from '../lib/utils'
import { STATUS_LABEL, useStore, NONE } from '../store'
import type { MergeResult, ProjectMeta, Status, Task, WritebackResult } from '../types'

const today = () => new Date().toISOString().slice(0, 10).replace(/-/g, '')

export function ExportDialog({ meta, onClose }: { meta: ProjectMeta; onClose: () => void }) {
  const roots = useStore((s) => s.info?.data_roots ?? NONE)
  const parent = meta.source.replace(/\/[^/]+\/?$/, '')
  const safeName = meta.name.replace(/[^\w가-힣.-]+/g, '_').replace(/_+/g, '_').replace(/^_|_$/g, '')
  const [out, setOut] = useState(`${parent || roots[0] || ''}/${safeName}_export_${today()}`)
  const [sts, setSts] = useState<Status[]>(['ok'])
  const [val, setVal] = useState(0.1)
  const [copyMode, setCopyMode] = useState('copy')
  const [round, setRound] = useState('')
  const [keepEx, setKeepEx] = useState(false)
  const [overwrite, setOverwrite] = useState(false)
  const [task, setTask] = useState<Task | null>(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    if (!task || task.state !== 'running') return
    const t = setInterval(async () => { try { setTask(await api.task(task.id)) } catch { /* ignore */ } }, 700)
    return () => clearInterval(t)
  }, [task])

  const run = async () => {
    setBusy(true)
    try {
      setTask(await api.export(meta.id, { out, statuses: sts, val_ratio: val, seed: 0, copy_mode: copyMode, keep_excluded: keepEx, round_name: round.trim() || null, overwrite }))
    } catch (e) { toast.error((e as Error).message) } finally { setBusy(false) }
  }
  const res = task?.result as Record<string, unknown> | null
  return (
    <Dialog open onOpenChange={(o) => { if (!o) onClose() }} title="YOLO 학습 데이터로 내보내기" width={560}
      description="이 프로젝트의 라벨(편집본 > 자동 > 원본)을 YOLO-seg 폴더로 씁니다. 원본 데이터셋은 바뀌지 않습니다."
      footer={<>
        {task?.state === 'running' && <span className="flex items-center gap-2 text-xs text-muted"><Spinner className="size-3.5" />{task.i}/{task.n}</span>}
        <div className="ml-auto flex gap-2">
          <Button variant="ghost" onClick={onClose}>닫기</Button>
          <Button variant="primary" onClick={run} loading={busy || task?.state === 'running'} disabled={!sts.length || !out.trim()}>내보내기</Button>
        </div>
      </>}>
      <div className="flex flex-col gap-3">
        <Field label="내보낼 폴더" hint={`데이터 폴더(${roots.join(', ')}) 안이어야 합니다`}>
          <Input value={out} onChange={(e) => setOut(e.target.value)} className="font-mono text-xs" />
        </Field>
        <Field label="포함할 판정">
          <div className="flex gap-1.5">
            {(['ok', 'pending', 'reject', 'discuss'] as Status[]).map((s) => (
              <button key={s} type="button" onClick={() => setSts(sts.includes(s) ? sts.filter((x) => x !== s) : [...sts, s])}
                className={cn('h-7 rounded-md border px-2.5 text-xs', sts.includes(s) ? 'border-transparent bg-accent-soft font-medium text-accent' : 'border-line text-muted')}>{STATUS_LABEL[s]}</button>
            ))}
          </div>
        </Field>
        <div className="grid grid-cols-2 gap-3">
          <Field label={`검증 비율 ${Math.round(val * 100)}%`}><input type="range" min={0} max={0.5} step={0.05} value={val} onChange={(e) => setVal(Number(e.target.value))} /></Field>
          <Field label="이미지 복사 방식">
            <Select value={copyMode} onChange={(e) => setCopyMode(e.target.value)}>
              <option value="copy">복사</option><option value="hardlink">하드링크 (같은 디스크)</option><option value="symlink">심볼릭 링크</option>
            </Select>
          </Field>
        </div>
        <Field label="학습 회차 이름 (선택)" hint="적으면 내보낸 이미지에 회차·train/val 을 기록합니다 (다음 회차에서 구분용)">
          <Input value={round} onChange={(e) => setRound(e.target.value)} placeholder="예: r4_20261208" />
        </Field>
        <Switch checked={keepEx} onChange={setKeepEx} label="학습 제외 표시도 포함" description="train_exclude 로 표시한 이미지도 내보냄" />
        <Switch checked={overwrite} onChange={setOverwrite} label="폴더가 있으면 덮어쓰기" />
        {task?.state === 'error' && <div className="rounded-md bg-err-soft p-2 text-xs text-err">{task.error}</div>}
        {task?.state === 'done' && res && (
          <div className="rounded-md bg-ok/10 p-3 text-xs leading-relaxed">
            <div className="flex items-center gap-1.5 font-medium text-ok"><CheckCircle2 className="size-4" />내보냈습니다</div>
            <div className="mt-1 font-mono text-[11px] break-all text-muted">{String(res.out_dir)}</div>
            <div className="mt-1 text-muted">전체 {fmtInt(res.n_total as number)} · train {fmtInt(res.n_train as number)} · val {fmtInt(res.n_val as number)} · 편집본 {fmtInt(res.n_edited as number)}{res.n_empty ? ` · 빈 라벨 ${res.n_empty}` : ''}</div>
          </div>
        )}
      </div>
    </Dialog>
  )
}

export function MergeDialog({ meta, onClose }: { meta: ProjectMeta; onClose: () => void }) {
  const [plan, setPlan] = useState<MergeResult | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [done, setDone] = useState<MergeResult | null>(null)
  useEffect(() => { api.merge(meta.id, true).then(setPlan).catch((e) => setErr((e as Error).message)) }, [meta.id])
  const apply = async (overwrite: boolean) => {
    setBusy(true)
    try {
      const r = await api.merge(meta.id, false, overwrite)
      setDone(r)
      toast.success(`원본에 ${r.applied.toLocaleString('ko-KR')}장 반영했습니다`)
      setPlan(await api.merge(meta.id, true))
    } catch (e) { toast.error((e as Error).message) } finally { setBusy(false) }
  }
  return (
    <Dialog open onOpenChange={(o) => { if (!o) onClose() }} title="원본 데이터셋에 반영" width={600}
      description={<>이 프로젝트에서 바뀐 이미지(라벨·판정·대표·메모)만 원본 <span className="font-mono">{meta.source}</span> 에 씁니다.</>}
      footer={<>
        <div className="ml-auto flex gap-2">
          <Button variant="ghost" onClick={onClose}>닫기</Button>
          {plan && plan.conflicts > 0 && <Button variant="danger" onClick={() => void apply(true)} loading={busy}>충돌 {plan.conflicts}장도 덮어쓰기</Button>}
          <Button variant="primary" onClick={() => void apply(false)} loading={busy} disabled={!plan || plan.apply === 0}>{plan ? `${plan.apply.toLocaleString('ko-KR')}장 반영` : '반영'}</Button>
        </div>
      </>}>
      {err && <div className="text-sm text-err">{err}</div>}
      {!plan && !err && <div className="flex justify-center p-6"><Spinner /></div>}
      {plan && (
        <div className="flex flex-col gap-3 text-xs">
          <div className="grid grid-cols-3 gap-2">
            <Stat label="반영할 이미지" v={plan.apply} tone="accent" />
            <Stat label="충돌 (원본도 따로 바뀜)" v={plan.conflicts} tone={plan.conflicts ? 'warn' : undefined} />
            <Stat label="원본에 없음" v={plan.missing} />
          </div>
          {plan.conflicts > 0 && (
            <div className="rounded-md bg-warn/10 p-2.5 leading-relaxed text-muted">
              <div className="mb-1 flex items-center gap-1 font-medium text-warn"><AlertTriangle className="size-3.5" />충돌</div>
              프로젝트를 만든 뒤 원본에서도 (다른 프로젝트 반영이나 데스크톱 도구로) 같은 이미지가 바뀌었습니다. 기본은 건너뜁니다.
              <div className="mt-1.5 max-h-28 overflow-y-auto font-mono text-[10px]">{plan.conflict_stems.map((s) => <div key={s}>{s}</div>)}</div>
            </div>
          )}
          {plan.apply > 0 && (
            <details className="text-muted">
              <summary className="cursor-pointer">반영할 이미지 보기</summary>
              <div className="mt-1 max-h-40 overflow-y-auto font-mono text-[10px]">{plan.apply_stems.map((s) => <div key={s}>{stemTail(s, 70)}</div>)}</div>
            </details>
          )}
          {plan.apply === 0 && plan.conflicts === 0 && <div className="rounded-md bg-hover p-3 text-center text-muted">원본에 반영할 변경이 없습니다</div>}
          {done && <div className="rounded-md bg-ok/10 p-2 text-ok">방금 {done.applied}장 반영 — 원본을 쓰는 다른 도구에서 다시 열면 보입니다</div>}
          {meta.merges?.length > 0 && <div className="text-[11px] text-faint">이전 반영: {meta.merges.slice(-3).map((m) => `${m.at.slice(5, 16)} ${m.by} ${m.applied}장`).join(' · ')}</div>}
        </div>
      )}
    </Dialog>
  )
}

/** 논의 프로젝트 → 원래 작업자 프로젝트들로 결과 돌려보내기 (원본 반영은 각 프로젝트에서 평소대로) */
export function WritebackDialog({ meta, onClose }: { meta: ProjectMeta; onClose: () => void }) {
  const [plan, setPlan] = useState<WritebackResult | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [done, setDone] = useState<WritebackResult | null>(null)
  useEffect(() => { api.writeback(meta.id, true).then(setPlan).catch((e) => setErr((e as Error).message)) }, [meta.id])
  const apply = async (overwrite: boolean) => {
    setBusy(true)
    try {
      const r = await api.writeback(meta.id, false, overwrite)
      setDone(r)
      toast.success(`원래 프로젝트에 ${r.applied.toLocaleString('ko-KR')}장 보냈습니다`)
      setPlan(await api.writeback(meta.id, true))
    } catch (e) { toast.error((e as Error).message) } finally { setBusy(false) }
  }
  return (
    <Dialog open onOpenChange={(o) => { if (!o) onClose() }} title="원래 프로젝트로 돌려보내기" width={620}
      description="논의에서 바꾼 이미지(라벨·판정·메모)를 그 이미지를 경계로 둔 작업자 프로젝트에 씁니다. 원본 데이터셋 반영은 각 프로젝트에서 평소대로 합니다."
      footer={<>
        <div className="ml-auto flex gap-2">
          <Button variant="ghost" onClick={onClose}>닫기</Button>
          {plan && plan.conflicts > 0 && <Button variant="danger" onClick={() => void apply(true)} loading={busy}>충돌 {plan.conflicts}장도 덮어쓰기</Button>}
          <Button variant="primary" onClick={() => void apply(false)} loading={busy} disabled={!plan || plan.apply === 0}>{plan ? `${plan.apply.toLocaleString('ko-KR')}장 보내기` : '보내기'}</Button>
        </div>
      </>}>
      {err && <div className="text-sm text-err">{err}</div>}
      {!plan && !err && <div className="flex justify-center p-6"><Spinner /></div>}
      {plan && (
        <div className="flex flex-col gap-3 text-xs">
          <div className="grid grid-cols-3 gap-2">
            <Stat label="보낼 이미지" v={plan.apply} tone="accent" />
            <Stat label="충돌 (작업자도 그 사이 고침)" v={plan.conflicts} tone={plan.conflicts ? 'warn' : undefined} />
            <Stat label="아직 경계 그대로" v={plan.undecided} />
          </div>
          {plan.projects.length > 0 && (
            <div className="rounded-md border border-line">
              {plan.projects.map((p) => (
                <div key={p.id} className="flex items-center gap-2 border-b border-line/60 px-2.5 py-1.5 last:border-0">
                  <span className="min-w-0 flex-1 truncate">{p.name ?? p.id}</span>
                  <span className="text-muted">{p.owner}</span>
                  {p.missing ? <span className="text-err">프로젝트 없음</span> : <>
                    <span className="w-16 text-right font-mono text-accent">{p.apply}장</span>
                    {p.conflicts > 0 && <span className="font-mono text-warn">충돌 {p.conflicts}</span>}
                  </>}
                </div>
              ))}
            </div>
          )}
          {plan.conflicts > 0 && (
            <div className="rounded-md bg-warn/10 p-2.5 leading-relaxed text-muted">
              <div className="mb-1 flex items-center gap-1 font-medium text-warn"><AlertTriangle className="size-3.5" />충돌</div>
              논의 프로젝트를 만든 뒤 작업자가 자기 프로젝트에서 같은 이미지를 또 고쳤습니다. 기본은 건너뜁니다 — 작업자와 확인한 뒤 덮어쓰세요.
              <div className="mt-1.5 max-h-28 overflow-y-auto font-mono text-[10px]">{plan.conflict_stems.map((s) => <div key={s}>{s}</div>)}</div>
            </div>
          )}
          {plan.undecided > 0 && (
            <div className="flex items-center gap-1.5 text-muted"><MessageCircleQuestion className="size-3.5 text-warn" />경계로 남은 {plan.undecided}장은 정한 뒤에 다시 보내면 됩니다 (보낸 것은 다시 보내지 않음)</div>
          )}
          {plan.apply === 0 && plan.conflicts === 0 && <div className="rounded-md bg-hover p-3 text-center text-muted">보낼 변경이 없습니다</div>}
          {done && <div className="rounded-md bg-ok/10 p-2 text-ok">방금 {done.applied}장 보냈습니다 — 각 작업자 화면에 몇 초 안에 반영됩니다</div>}
          {meta.writebacks && meta.writebacks.length > 0 && <div className="text-[11px] text-faint">이전: {meta.writebacks.slice(-3).map((m) => `${m.at.slice(5, 16)} ${m.by} ${m.applied}장`).join(' · ')}</div>}
        </div>
      )}
    </Dialog>
  )
}

function Stat({ label, v, tone }: { label: string; v: number; tone?: 'accent' | 'warn' }) {
  return (
    <div className="rounded-md border border-line p-2">
      <div className="text-[11px] text-muted">{label}</div>
      <div className={cn('mt-0.5 font-mono text-lg', tone === 'accent' && 'text-accent', tone === 'warn' && 'text-warn')}>{v.toLocaleString('ko-KR')}</div>
    </div>
  )
}
