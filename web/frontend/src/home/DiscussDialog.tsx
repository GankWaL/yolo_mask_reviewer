import { MessagesSquare } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { toast } from 'sonner'
import { api } from '../api'
import { Button, Dialog, Empty, Field, Input, Spinner, Switch } from '../components/ui'
import { cn } from '../lib/utils'
import { useStore } from '../store'
import type { DiscussCandidate } from '../types'

const today = () => { const d = new Date(); return `${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}` }

/** 작업자들이 각자 경계로 둔 이미지를 논의 프로젝트 하나로 모은다. 여럿이 같이 열어 정한 뒤 원래 프로젝트로 돌려보낸다. */
export function DiscussDialog({ onClose }: { onClose: () => void }) {
  const go = useStore((s) => s.go)
  const [cands, setCands] = useState<DiscussCandidate[] | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [src, setSrc] = useState('')
  const [pick, setPick] = useState<Set<string>>(new Set())
  const [name, setName] = useState(`경계 논의 ${today()}`)
  const [skipOpen, setSkipOpen] = useState(true)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    api.discussCandidates().then((r) => {
      setCands(r.items)
      if (r.items[0]) setSrc(r.items[0].source)
    }).catch((e) => setErr((e as Error).message))
  }, [])
  const cur = useMemo(() => cands?.find((c) => c.source === src) ?? null, [cands, src])
  useEffect(() => { if (cur) setPick(new Set(cur.projects.filter((p) => (skipOpen ? p.n_new : p.n) > 0).map((p) => p.id))) }, [cur, skipOpen])
  const n = cur ? cur.projects.filter((p) => pick.has(p.id)).reduce((a, p) => a + (skipOpen ? p.n_new : p.n), 0) : 0

  const create = async () => {
    if (!cur) return
    setBusy(true)
    try {
      const m = await api.createDiscussion({ source: cur.source, pids: [...pick], name, desc: '', skip_open: skipOpen })
      toast.success(`논의 프로젝트를 만들었습니다 — 경계 ${m.n_images}장`)
      onClose()
      go({ kind: 'project', pid: m.id, stem: null })
    } catch (e) { toast.error((e as Error).message) } finally { setBusy(false) }
  }

  return (
    <Dialog open onOpenChange={(o) => { if (!o) onClose() }} title="경계 이미지 모아 논의하기" width={620}
      description="작업자들이 각자 프로젝트에서 '경계'(클래스 논의 필요)로 둔 이미지를 논의 프로젝트 하나로 모읍니다. 여럿이 같이 열어 보며 클래스를 정하고, 끝나면 '원래 프로젝트로 돌려보내기'로 각자 프로젝트에 결과가 들어갑니다."
      footer={<>
        {cur && <span className="text-xs text-muted">모을 이미지 약 <b className="font-mono text-fg">{n.toLocaleString('ko-KR')}</b>장 (여러 프로젝트에 겹친 것은 하나로)</span>}
        <div className="ml-auto flex gap-2">
          <Button variant="ghost" onClick={onClose}>닫기</Button>
          <Button variant="primary" onClick={() => void create()} loading={busy} disabled={!cur || pick.size === 0 || n === 0}>논의 프로젝트 만들기</Button>
        </div>
      </>}>
      {err && <div className="text-sm text-err">{err}</div>}
      {!cands && !err && <div className="flex justify-center p-6"><Spinner /></div>}
      {cands && cands.length === 0 && (
        <Empty icon={<MessagesSquare className="size-8" />} title="경계로 둔 이미지가 없습니다">
          검수 화면에서 클래스가 애매한 이미지에 <b>경계 (I)</b> 를 누르면 여기에 모입니다.
        </Empty>
      )}
      {cur && cands && (
        <div className="flex flex-col gap-3">
          {cands.length > 1 && (
            <Field label="원본 데이터셋">
              <select value={src} onChange={(e) => setSrc(e.target.value)} className="h-8 rounded-md border border-line bg-bg px-2 font-mono text-xs">
                {cands.map((c) => <option key={c.source} value={c.source}>{c.source.split('/').slice(-2).join('/')} · 경계 {c.n}장</option>)}
              </select>
            </Field>
          )}
          <Field label="모을 프로젝트">
            <div className="flex max-h-56 flex-col overflow-y-auto rounded-md border border-line">
              {cur.projects.map((p) => {
                const k = skipOpen ? p.n_new : p.n
                return (
                  <label key={p.id} className={cn('flex cursor-pointer items-center gap-2 border-b border-line/60 px-2.5 py-1.5 text-xs last:border-0 hover:bg-hover', k === 0 && 'opacity-50')}>
                    <input type="checkbox" checked={pick.has(p.id)} disabled={k === 0}
                      onChange={() => { const s = new Set(pick); if (s.has(p.id)) s.delete(p.id); else s.add(p.id); setPick(s) }} />
                    <span className="min-w-0 flex-1 truncate">{p.name}</span>
                    <span className="text-muted">{p.owner}</span>
                    <span className="w-24 text-right font-mono text-warn">경계 {k}{skipOpen && p.n !== p.n_new ? <span className="text-faint"> /{p.n}</span> : null}</span>
                  </label>
                )
              })}
            </div>
          </Field>
          <Switch checked={skipOpen} onChange={setSkipOpen} label="이미 열린 논의 프로젝트에 있는 이미지는 빼기"
            description="같은 이미지를 두 논의에서 따로 정하지 않게 (보관한 논의 프로젝트는 끝난 것으로 봄)" />
          {cur.discussions.length > 0 && (
            <div className="rounded-md bg-hover p-2.5 text-[11px] text-muted">
              <div className="mb-1 font-medium text-fg">이 원본의 열린 논의 프로젝트</div>
              {cur.discussions.map((d) => (
                <button key={d.id} type="button" className="flex w-full items-center gap-2 rounded px-1 py-0.5 text-left hover:bg-panel" onClick={() => { onClose(); go({ kind: 'project', pid: d.id, stem: null }) }}>
                  <MessagesSquare className="size-3 text-warn" /><span className="flex-1 truncate">{d.name}</span>
                  <span>{d.owner}</span>
                  {d.summary && <span className="font-mono">경계 {d.summary.discuss ?? 0}/{d.summary.n}</span>}
                </button>
              ))}
            </div>
          )}
          <Field label="논의 프로젝트 이름"><Input value={name} onChange={(e) => setName(e.target.value)} /></Field>
        </div>
      )}
    </Dialog>
  )
}
