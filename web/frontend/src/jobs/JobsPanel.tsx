import * as RD from '@radix-ui/react-dialog'
import { Cpu, Pause, Play, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { toast } from 'sonner'
import { api } from '../api'
import { confirmDialog } from '../components/confirm'
import { Badge, Button, Select, Spinner } from '../components/ui'
import { cn, fmtEta, stemTail } from '../lib/utils'
import { useStore } from '../store'
import type { Job } from '../types'

const STAT_LABEL: Record<string, string> = {
  written: '씀', changed: '원본과 다름', unchanged: '그대로', empty: '빈 결과', inst_new: '새 마스크', inst_kept: '유지',
  refined: '구멍 다듬음', kept: '구멍 유지', align_low: '정합 낮음', skip_busy: '보는 중이라 건너뜀', skip_conflict: '바뀌어서 건너뜀',
  skip_done: '판정돼서 건너뜀', skip_edited: '편집돼서 건너뜀', skip_exemplar: '대표라 건너뜀', skip_no_exemplar: '대표 없음',
}
const STATE: Record<Job['state'], { t: string; tone: 'accent' | 'neutral' | 'ok' | 'err' | 'warn' }> = {
  running: { t: '처리 중', tone: 'accent' }, queued: { t: '대기', tone: 'neutral' }, done: { t: '끝', tone: 'ok' }, error: { t: '멈춤', tone: 'err' }, cancelled: { t: '취소', tone: 'warn' },
}

export function JobsPanel() {
  const open = useStore((s) => s.jobsOpen)
  const setOpen = useStore((s) => s.setJobsOpen)
  const jobs = useStore((s) => s.jobs)
  const model = useStore((s) => s.model)
  const user = useStore((s) => s.user)
  const go = useStore((s) => s.go)
  const [showDone, setShowDone] = useState(false)

  useEffect(() => {
    if (!open) return
    void useStore.getState().loadJobs()
    void useStore.getState().loadModel(true)
    const t = setInterval(() => { void useStore.getState().loadJobs(); void useStore.getState().loadModel() }, 2000)
    return () => clearInterval(t)
  }, [open])

  const live = (jobs?.jobs ?? []).filter((j) => j.state === 'running' || j.state === 'queued')
  const doneJobs = (jobs?.jobs ?? []).filter((j) => j.state !== 'running' && j.state !== 'queued')
  const act = model?.models?.find((m) => m.id === model.active)
  return (
    <RD.Root open={open} onOpenChange={setOpen}>
      <RD.Portal>
        <RD.Overlay className="fixed inset-0 z-40 bg-black/30" />
        <RD.Content className="fixed top-0 right-0 bottom-0 z-50 flex w-[min(520px,100vw)] flex-col border-l border-line bg-panel shadow-2xl outline-none">
          <div className="flex items-center gap-2 border-b border-line px-4 py-3">
            <RD.Title className="text-[15px] font-semibold">자동 라벨 대기열</RD.Title>
            <RD.Description className="sr-only">모델 서버 작업 대기열</RD.Description>
            <RD.Close asChild><Button variant="ghost" size="icon-sm" className="ml-auto"><X className="size-4" /></Button></RD.Close>
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto">
            {/* 모델 */}
            <section className="border-b border-line p-4">
              <div className="mb-2 flex items-center gap-2 text-xs font-semibold"><Cpu className="size-3.5" />모델 서버</div>
              {!model ? <div className="text-xs text-muted"><Spinner className="inline size-3" /> 확인 중</div> : !model.ok ? (
                <div className="rounded-md bg-err-soft p-2 text-xs text-err">모델 서버에 연결할 수 없습니다: {model.error}<div className="mt-1 text-[11px] text-muted">{model.url} — dxr-data-hub-model 서비스가 켜져 있는지 확인하세요. 편집은 되지만 SAM·자동 라벨은 쓸 수 없습니다.</div></div>
              ) : (
                <div className="flex flex-col gap-2 text-xs">
                  <div className="flex items-center gap-2">
                    <span className="font-medium">{act?.name ?? '없음'}</span>
                    {act && <Badge tone={act.state === 'loaded' ? 'ok' : 'neutral'}>{act.state === 'loaded' ? 'GPU 에 올라감' : act.state === 'loading' ? '올리는 중' : '필요할 때 올림'}</Badge>}
                    {act?.video_loaded && <Badge tone="accent">전파 모델 올라감</Badge>}
                  </div>
                  <div className="text-[11px] text-muted">{model.active_reason}</div>
                  {model.gpus?.map((g) => <div key={g.index} className="font-mono text-[11px] text-faint">GPU{g.index} {g.name} · 남은 메모리 {(g.free_mb / 1024).toFixed(1)}/{(g.total_mb / 1024).toFixed(1)} GB</div>)}
                  {act && (
                    <div className="font-mono text-[11px] text-faint">
                      평균: 임베딩 {act.avg_embed_ms ?? '-'}ms · 분할 {act.avg_predict_ms ?? '-'}ms{act.avg_propagate_ms ? ` · 전파 ${act.avg_propagate_ms}ms` : ''}
                      {act.waiting && (act.waiting.interactive + act.waiting.batch > 0) ? ` · 기다림 클릭 ${act.waiting.interactive} / 일괄 ${act.waiting.batch}` : ''}
                    </div>
                  )}
                  <label className="flex items-center gap-2 text-[11px] text-muted">
                    쓸 모델 (서버 전체 공통)
                    <Select value={model.setting} className="h-7 w-56 text-xs" onChange={async (e) => {
                      try { await api.modelChoose(e.target.value); await useStore.getState().loadModel(true); toast.success('모델 설정을 바꿨습니다') } catch (er) { toast.error((er as Error).message) }
                    }}>
                      <option value="auto">자동 (이미 올라간 모델 우선)</option>
                      {model.models.filter((m) => m.kind !== 'dummy').map((m) => <option key={m.id} value={m.id} disabled={!m.available}>{m.name}{m.available ? '' : ` (${m.reason || '없음'})`}</option>)}
                    </Select>
                  </label>
                  <p className="text-[11px] leading-snug text-faint">모델은 서버에 하나만 올려 모두 함께 씁니다 (사람마다 다른 모델을 올리면 GPU 메모리가 그만큼 늘어남). 허브 가공 화면과도 같은 모델 서버를 씁니다.</p>
                  {!model.features?.includes('propagate') && <div className="rounded-md bg-warn/10 p-2 text-[11px] text-warn">이 모델 서버는 ★ 대표 전파를 지원하지 않습니다 (구버전). SAM 다시 따기·구멍 전파·편집기 SAM 은 됩니다.</div>}
                </div>
              )}
            </section>
            {/* 대기열 */}
            <section className="border-b border-line p-4">
              <div className="mb-2 flex items-center gap-2">
                <span className="text-xs font-semibold">지금</span>
                {jobs?.paused ? <Badge tone="warn">일시정지 ({jobs.paused_by})</Badge> : jobs?.current ? <Badge tone="accent">처리 중</Badge> : <Badge>쉬는 중</Badge>}
                <span className="text-[11px] text-muted">남은 {(jobs?.queued_images ?? 0).toLocaleString('ko-KR')}장{jobs?.active_users.length ? ` · ${jobs.active_users.join(', ')}` : ''}</span>
                <Button size="sm" className="ml-auto" onClick={async () => {
                  const on = !jobs?.paused
                  if (on && !(await confirmDialog({ title: '대기열 일시정지', body: '모든 사람의 자동 라벨이 멈춥니다 (지금 계산 중인 한 장은 끝까지). 다시 누르면 이어서 합니다.', confirm: '일시정지' }))) return
                  try { useStore.setState({ jobs: await api.jobPause(on) }) } catch (e) { toast.error((e as Error).message) }
                }}>{jobs?.paused ? <><Play className="size-3.5" />다시 시작</> : <><Pause className="size-3.5" />일시정지</>}</Button>
              </div>
              {jobs?.current && (() => {
                const j = jobs.jobs.find((x) => x.id === jobs.current!.job)
                return j ? <div className="truncate font-mono text-[11px] text-faint">{j.user} · {j.project} · {stemTail(jobs.current.stem, 40)}</div> : null
              })()}
              <div className="mt-3 flex flex-col gap-2">
                {live.length === 0 && <div className="rounded-md bg-hover p-3 text-center text-xs text-muted">대기 중인 작업이 없습니다</div>}
                {live.map((j) => <JobCard key={j.id} j={j} me={user} onOpen={() => { setOpen(false); go({ kind: 'project', pid: j.pid, stem: null }) }} />)}
              </div>
            </section>
            <section className="p-4">
              <button type="button" className="text-xs font-semibold text-muted hover:text-fg" onClick={() => setShowDone(!showDone)}>끝난 작업 {doneJobs.length} {showDone ? '▾' : '▸'}</button>
              {showDone && <div className="mt-2 flex flex-col gap-2">{doneJobs.map((j) => <JobCard key={j.id} j={j} me={user} onOpen={() => { setOpen(false); go({ kind: 'project', pid: j.pid, stem: null }) }} />)}</div>}
            </section>
          </div>
        </RD.Content>
      </RD.Portal>
    </RD.Root>
  )
}

function JobCard({ j, me, onOpen }: { j: Job; me: string; onOpen: () => void }) {
  const pct = j.total ? (j.done / j.total) * 100 : 0
  const live = j.state === 'running' || j.state === 'queued'
  const s = STATE[j.state]
  return (
    <div className={cn('rounded-lg border p-2.5 text-xs', j.user === me ? 'border-accent/40' : 'border-line')}>
      <div className="flex items-center gap-2">
        <Badge tone={s.tone}>{s.t}</Badge>
        <span className="font-medium">{j.label}</span>
        <span className="text-muted">{j.user}</span>
        {live && (
          <button type="button" className="ml-auto text-faint hover:text-err" title="취소" onClick={async () => {
            if (j.user !== me && !(await confirmDialog({ title: '다른 사람의 작업 취소', body: `${j.user} 님의 작업입니다. 취소할까요? (이미 쓴 결과는 남습니다)`, confirm: '취소하기', danger: true }))) return
            try { await api.jobCancel(j.id); void useStore.getState().loadJobs() } catch (e) { toast.error((e as Error).message) }
          }}><X className="size-3.5" /></button>
        )}
      </div>
      <button type="button" onClick={onOpen} className="mt-1 block max-w-full truncate text-left text-[11px] text-accent hover:underline">{j.project}</button>
      <div className="mt-1.5 flex items-center gap-2">
        <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-line"><div className={cn('h-full', j.state === 'error' ? 'bg-err' : 'bg-accent')} style={{ width: `${pct}%` }} /></div>
        <span className="font-mono text-[11px] text-muted">{j.done.toLocaleString('ko-KR')}/{j.total.toLocaleString('ko-KR')}</span>
      </div>
      <div className="mt-1 flex flex-wrap gap-x-2 text-[10px] text-faint">
        {live && j.eta_s !== undefined && <span>남은 시간 {fmtEta(j.eta_s)}{j.share && j.share > 1 ? ` (${j.share}명이 나눠 씀)` : ''}</span>}
        {j.done > 0 && <span>장당 {(j.spent / j.done).toFixed(2)}s</span>}
        {Object.entries(j.stats ?? {}).filter(([, v]) => v).map(([k, v]) => <span key={k}>{STAT_LABEL[k] ?? k} {v}</span>)}
        {j.errors > 0 && <span className="text-err">오류 {j.errors}</span>}
        {j.resumed && <span>서버 재시작 뒤 이어서</span>}
      </div>
      {j.last_error && <div className="mt-1 truncate text-[10px] text-err" title={j.last_error}>{j.last_error}</div>}
      {!j.last_error && j.last_info && <div className="mt-1 truncate text-[10px] text-faint" title={j.last_info}>{j.last_info}</div>}
    </div>
  )
}
