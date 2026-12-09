import { ArrowLeft, Download, GitMerge, ImageOff, MessagesSquare, RefreshCw, Sparkles, Undo2, Users } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import { api } from '../api'
import { Badge, Button, Spinner } from '../components/ui'
import { AutoLabelDialog } from '../jobs/AutoLabelDialog'
import { ExportDialog, MergeDialog, WritebackDialog } from '../home/ProjectDialogs'
import { ProgressBar } from '../home/Progress'
import { useStore } from '../store'
import { Editor } from './Editor'
import { ItemList } from './ItemList'
import { flushEditor } from './nav'

export function Workspace({ pid }: { pid: string }) {
  const meta = useStore((s) => s.meta)
  const loadedPid = useStore((s) => s.pid)
  const summary = useStore((s) => s.summary)
  const missing = useStore((s) => s.missing)
  const viewers = useStore((s) => s.viewers)
  const user = useStore((s) => s.user)
  const go = useStore((s) => s.go)
  const [err, setErr] = useState<string | null>(null)
  const [auto, setAuto] = useState<string[] | null>(null)
  const [exportOpen, setExportOpen] = useState(false)
  const [mergeOpen, setMergeOpen] = useState(false)

  useEffect(() => {
    setErr(null)
    useStore.getState().openProject(pid).catch((e) => setErr((e as Error).message))
    return () => useStore.getState().closeProject()
  }, [pid])

  // 몇 초마다: 내가 보는 이미지를 알리고, 바뀐 행(자동 라벨·다른 사람)과 보는 사람을 받는다
  const ctl = useRef<AbortController | null>(null)
  useEffect(() => {
    if (loadedPid !== pid) return
    let alive = true
    let t = 0
    const tick = async () => {
      if (!alive) return
      if (document.visibilityState === 'visible') {
        const st = useStore.getState()
        ctl.current = new AbortController()
        try {
          const r = await api.poll(pid, st.version, st.current, ctl.current.signal)
          if (!alive) return
          if (r.reset) useStore.getState().mergeRows(r.rows, true)
          else if (r.rows.length) useStore.getState().mergeRows(r.rows)
          useStore.setState({ version: r.version, viewers: r.viewers, busy: new Set(r.busy), summary: r.summary })
        } catch { /* 다음 차례에 */ }
      }
      t = window.setTimeout(tick, 3000)
    }
    t = window.setTimeout(tick, 1500)
    return () => { alive = false; clearTimeout(t); ctl.current?.abort() }
  }, [pid, loadedPid])

  if (err) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center gap-3 text-sm">
        <div className="text-err">{err}</div>
        <Button onClick={() => go({ kind: 'home' })}><ArrowLeft className="size-3.5" />프로젝트 목록</Button>
      </div>
    )
  }
  const reload = async () => {
    try {
      const r = await api.reload(pid)
      await useStore.getState().openProject(pid)
      const left = r.missing_images?.n ?? 0
      if (r.relinked) toast.success(`다시 읽었습니다 — 깨진 이미지 링크 ${r.relinked.toLocaleString('ko-KR')}개를 원본으로 다시 걸었습니다${left ? ` (아직 ${left.toLocaleString('ko-KR')}장 없음)` : ''}`)
      else if (left) toast.warning(`다시 읽었습니다 — 원본 파일이 없는 이미지가 아직 ${left.toLocaleString('ko-KR')}장입니다`)
      else toast.success('다시 읽었습니다')
    } catch (e) { toast.error((e as Error).message) }
  }
  if (!meta || loadedPid !== pid) return <div className="flex flex-1 items-center justify-center"><Spinner className="size-6" /></div>
  const inProject = Object.keys(viewers).filter((u) => u !== user)
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="flex items-center gap-3 border-b border-line bg-panel px-3 py-1.5">
        <button type="button" onClick={async () => { await flushEditor(); go({ kind: 'home' }) }} className="flex items-center gap-1 text-xs text-muted hover:text-fg" title="프로젝트 목록">
          <ArrowLeft className="size-3.5" />프로젝트
        </button>
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            {meta.kind === 'discuss' && <Badge tone="warn"><MessagesSquare className="size-3" />논의</Badge>}
            <span className="truncate text-[13px] font-semibold">{meta.name}</span>
            <span className="text-[11px] text-muted">담당 {meta.owner}</span>
          </div>
          <div className="truncate font-mono text-[10px] text-faint" title={meta.source}>{meta.source}</div>
        </div>
        {summary && (
          <div className="flex w-56 flex-col gap-0.5">
            <ProgressBar s={summary} />
            <div className="flex gap-2 text-[10px] text-muted">
              <span>확정 {summary.ok.toLocaleString('ko-KR')}</span><span>제외 {summary.reject.toLocaleString('ko-KR')}</span>
              {(summary.discuss ?? 0) > 0 && <span className="text-warn">경계 {summary.discuss!.toLocaleString('ko-KR')}</span>}
              <span>남음 {summary.pending.toLocaleString('ko-KR')}</span><span className="ml-auto font-mono">{summary.n ? Math.round(((summary.ok + summary.reject) / summary.n) * 100) : 0}%</span>
            </div>
          </div>
        )}
        {inProject.length > 0 && (
          <span className="flex items-center gap-1 rounded-md bg-hover px-2 py-0.5 text-[11px] text-muted" title="이 프로젝트를 지금 보고 있는 사람">
            <Users className="size-3.5" />{inProject.join(', ')}
          </span>
        )}
        <div className="ml-auto flex items-center gap-1.5">
          <Button size="sm" variant="subtle" onClick={() => setAuto([])}><Sparkles className="size-3.5" />자동 라벨</Button>
          <Button size="sm" onClick={() => setExportOpen(true)}><Download className="size-3.5" />내보내기</Button>
          {meta.kind === 'discuss'
            ? <Button size="sm" variant="primary" onClick={async () => { if (await flushEditor()) setMergeOpen(true) }} title="논의에서 정한 결과를 각 작업자 프로젝트로 보냅니다"><Undo2 className="size-3.5" />원래 프로젝트로 돌려보내기</Button>
            : <Button size="sm" onClick={async () => { if (await flushEditor()) setMergeOpen(true) }}><GitMerge className="size-3.5" />원본에 반영</Button>}
          <Button size="icon-sm" variant="ghost" title="폴더를 다시 읽기 (밖에서 파일을 바꿨을 때)" onClick={async () => {
            if (!(await flushEditor())) return
            await reload()
          }}><RefreshCw className="size-3.5" /></Button>
        </div>
      </div>
      {missing && (
        <div className="flex items-start gap-2 border-b border-line bg-err-soft px-3 py-1.5 text-xs">
          <ImageOff className="mt-0.5 size-3.5 shrink-0 text-err" />
          <div className="min-w-0 flex-1">
            <div className="text-fg">이미지 {missing.sampled ? '약 ' : ''}{missing.n.toLocaleString('ko-KR')}/{missing.of.toLocaleString('ko-KR')}장의 원본 파일이 서버에 없습니다 (깨진 링크) — 이 이미지들은 열리지 않습니다.</div>
            {missing.target && <div className="truncate font-mono text-[10px] text-muted" title={missing.target}>예: {missing.example} → {missing.target}</div>}
            <div className="text-[11px] text-muted">원본 폴더에 실제 이미지 파일을 넣은 뒤 오른쪽 ⟳ (다시 읽기)를 누르면 링크를 다시 걸어 살립니다.</div>
          </div>
          <Button size="sm" variant="ghost" onClick={async () => { if (await flushEditor()) await reload() }}><RefreshCw className="size-3.5" />다시 읽기</Button>
        </div>
      )}
      <div className="flex min-h-0 flex-1">
        <ItemList onAutoLabel={(stems) => setAuto(stems)} />
        <Editor pid={pid} />
      </div>
      {auto && <AutoLabelDialog pid={pid} stems={auto} onClose={() => setAuto(null)} />}
      {exportOpen && <ExportDialog meta={meta} onClose={() => setExportOpen(false)} />}
      {mergeOpen && (meta.kind === 'discuss' ? <WritebackDialog meta={meta} onClose={() => setMergeOpen(false)} /> : <MergeDialog meta={meta} onClose={() => setMergeOpen(false)} />)}
    </div>
  )
}
