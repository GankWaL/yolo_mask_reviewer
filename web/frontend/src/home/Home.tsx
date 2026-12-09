import { Archive, ArchiveRestore, FolderOpen, MessagesSquare, MoreHorizontal, Pencil, Plus, Search, Trash2, Undo2, Users } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { toast } from 'sonner'
import { api } from '../api'
import { confirmDialog } from '../components/confirm'
import { Badge, Button, Dialog, Empty, Field, Input, Segmented, Spinner } from '../components/ui'
import { cn, fmtAgo } from '../lib/utils'
import { useStore, NONE } from '../store'
import type { ProjectMeta } from '../types'
import { CreateProjectDialog } from './CreateProject'
import { DiscussDialog } from './DiscussDialog'
import { MergeDialog, WritebackDialog } from './ProjectDialogs'
import { ProgressBar } from './Progress'

export function Home() {
  const user = useStore((s) => s.user)
  const go = useStore((s) => s.go)
  const jobs = useStore((s) => s.jobs)
  const [items, setItems] = useState<ProjectMeta[] | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [tab, setTab] = useState<'mine' | 'all' | 'archived'>(() => (localStorage.getItem('mr.homeTab') as 'mine' | 'all' | 'archived') || 'mine')
  const [q, setQ] = useState('')
  const [creating, setCreating] = useState(false)
  const [edit, setEdit] = useState<ProjectMeta | null>(null)
  const [merge, setMerge] = useState<ProjectMeta | null>(null)
  const [discuss, setDiscuss] = useState(false)

  const load = async () => {
    try { setItems((await api.projects()).items); setErr(null) } catch (e) { setErr((e as Error).message) }
  }
  useEffect(() => {
    void load()
    const t = setInterval(() => { if (document.visibilityState === 'visible') void load() }, 8000)
    return () => clearInterval(t)
  }, [])

  const shown = useMemo(() => {
    const ql = q.trim().toLowerCase()
    return (items ?? []).filter((m) => {
      if (tab === 'archived' ? !m.archived : m.archived) return false
      if (tab === 'mine' && m.owner !== user && m.created_by !== user && m.kind !== 'discuss') return false   // 논의 프로젝트는 모두의 것
      if (ql && !`${m.name} ${m.owner} ${m.source} ${m.desc}`.toLowerCase().includes(ql)) return false
      return true
    }).sort((a, b) => (b.last_activity ?? b.created).localeCompare(a.last_activity ?? a.created))
  }, [items, tab, q, user])
  const nMine = (items ?? []).filter((m) => !m.archived && (m.owner === user || m.created_by === user || m.kind === 'discuss')).length
  // 작업 프로젝트들에 남은 경계 (논의 프로젝트 자신은 빼고)
  const disc = useMemo(() => {
    const ps = (items ?? []).filter((m) => !m.archived && m.kind !== 'discuss' && (m.summary?.discuss ?? 0) > 0)
    const open = (items ?? []).filter((m) => !m.archived && m.kind === 'discuss')
    return { n: ps.reduce((a, m) => a + (m.summary?.discuss ?? 0), 0), projects: ps.length, people: [...new Set(ps.map((m) => m.owner))], open: open.length }
  }, [items])
  const jobsOf = (pid: string) => (jobs?.jobs ?? []).filter((j) => j.pid === pid && (j.state === 'running' || j.state === 'queued'))

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-y-auto">
      <div className="mx-auto flex w-full max-w-6xl flex-col gap-4 p-6">
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="text-lg font-semibold">검수 프로젝트</h1>
          <Segmented value={tab} onChange={(v) => { setTab(v); localStorage.setItem('mr.homeTab', v) }} size="md" options={[
            { value: 'mine', label: <>내 프로젝트 <span className="font-mono text-faint">{nMine}</span></> },
            { value: 'all', label: '모두' },
            { value: 'archived', label: '보관함' },
          ]} />
          <div className="relative ml-auto">
            <Search className="absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-faint" />
            <Input value={q} onChange={(e) => setQ(e.target.value)} placeholder="이름 · 담당 · 원본 경로" className="w-60 pl-8" />
          </div>
          <Button variant="primary" onClick={() => setCreating(true)}><Plus className="size-4" />새 프로젝트</Button>
        </div>
        <p className="-mt-2 text-xs leading-relaxed text-muted">
          프로젝트는 원본 데이터셋에서 일부(제품코드·판정·장수)를 떼어 낸 <b>나만의 작업 공간</b>입니다. 이미지는 링크로 공유하고 라벨·판정만 따로 가져서,
          여러 사람이 동시에 다른 프로젝트를 작업해도 서로 부딪히지 않습니다. 끝나면 <b>원본에 반영</b>으로 바뀐 것만 합칩니다.
        </p>
        {disc.n > 0 && (
          <div className="flex items-center gap-3 rounded-xl border border-warn/40 bg-warn/8 px-4 py-2.5">
            <MessagesSquare className="size-5 shrink-0 text-warn" />
            <div className="min-w-0 text-xs leading-relaxed">
              <div className="font-medium">경계(클래스 논의 필요) <span className="font-mono text-warn">{disc.n.toLocaleString('ko-KR')}</span>장이 프로젝트 {disc.projects}개에 있습니다</div>
              <div className="truncate text-muted">
                {disc.people.join(', ')} — 모아서 여럿이 같이 보고 정한 뒤 각자 프로젝트로 돌려보낼 수 있습니다
                {disc.open > 0 && <> · 열린 논의 프로젝트 {disc.open}개 (끝난 논의는 보관함으로)</>}
              </div>
            </div>
            <Button className="ml-auto shrink-0" onClick={() => setDiscuss(true)}><MessagesSquare className="size-3.5" />모아서 논의하기…</Button>
          </div>
        )}
        {err && <div className="rounded-md bg-err-soft p-3 text-sm text-err">{err}</div>}
        {!items && !err && <div className="flex justify-center p-10"><Spinner className="size-6" /></div>}
        {items && shown.length === 0 && (
          <Empty icon={<FolderOpen className="size-8" />} title={tab === 'mine' ? '내 프로젝트가 없습니다' : '프로젝트가 없습니다'}>
            {tab === 'mine' ? <>새 프로젝트를 만들거나 <button type="button" className="text-accent hover:underline" onClick={() => setTab('all')}>모두</button>에서 다른 사람이 나눠 준 프로젝트를 찾으세요.</> : null}
          </Empty>
        )}
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
          {shown.map((m) => (
            <ProjectCard key={m.id} m={m} me={user} jobs={jobsOf(m.id).length}
              onOpen={() => go({ kind: 'project', pid: m.id, stem: null })}
              onEdit={() => setEdit(m)} onMerge={() => setMerge(m)}
              onArchive={async () => { try { await api.patchProject(m.id, { archived: !m.archived }); void load() } catch (e) { toast.error((e as Error).message) } }}
              onDelete={async () => {
                if (!(await confirmDialog({ title: '프로젝트 삭제', danger: true, confirm: '삭제',
                  body: <>“{m.name}” 을(를) 지웁니다. 원본에 반영하지 않은 작업은 사라집니다 (서버의 휴지통 폴더에 남습니다). 원본 데이터셋은 그대로입니다.</> }))) return
                try { await api.deleteProject(m.id); toast.success('삭제했습니다'); void load() } catch (e) { toast.error((e as Error).message) }
              }} />
          ))}
        </div>
      </div>
      {creating && <CreateProjectDialog onClose={() => setCreating(false)} onCreated={(ms) => { setCreating(false); void load(); if (ms.length === 1) go({ kind: 'project', pid: ms[0].id, stem: null }) }} />}
      {edit && <EditDialog m={edit} onClose={() => setEdit(null)} onSaved={() => { setEdit(null); void load() }} />}
      {merge && (merge.kind === 'discuss'
        ? <WritebackDialog meta={merge} onClose={() => { setMerge(null); void load() }} />
        : <MergeDialog meta={merge} onClose={() => { setMerge(null); void load() }} />)}
      {discuss && <DiscussDialog onClose={() => { setDiscuss(false); void load() }} />}
    </div>
  )
}

function ProjectCard({ m, me, jobs, onOpen, onEdit, onMerge, onArchive, onDelete }: {
  m: ProjectMeta; me: string; jobs: number; onOpen: () => void; onEdit: () => void; onMerge: () => void; onArchive: () => void; onDelete: () => void
}) {
  const s = m.summary ?? { n: m.n_images, ok: 0, pending: m.n_images, reject: 0, exemplars: 0 }
  const done = s.ok + s.reject
  const pct = s.n ? Math.round((done / s.n) * 100) : 0
  const viewers = Object.keys(m.viewers ?? {})
  const [menu, setMenu] = useState(false)
  const src = m.source.split('/').slice(-2).join('/')
  return (
    <div className={cn('group relative flex flex-col gap-2 rounded-xl border bg-panel p-3.5 transition-colors hover:border-line-strong', m.owner === me ? 'border-accent/30' : 'border-line')}>
      <div className="flex items-start gap-2">
        <button type="button" onClick={onOpen} className="min-w-0 flex-1 text-left">
          <div className="truncate text-[14px] font-semibold group-hover:text-accent">{m.name}</div>
          <div className="truncate font-mono text-[10px] text-faint" title={m.source}>{src}</div>
        </button>
        <div className="relative">
          <button type="button" className="rounded p-1 text-faint hover:bg-hover hover:text-fg" onClick={() => setMenu(!menu)}><MoreHorizontal className="size-4" /></button>
          {menu && (
            <div className="absolute top-7 right-0 z-10 flex w-40 flex-col rounded-lg border border-line bg-elev p-1 shadow-xl" onMouseLeave={() => setMenu(false)}>
              <MItem onClick={() => { setMenu(false); onEdit() }}><Pencil className="size-3.5" />이름·담당 바꾸기</MItem>
              <MItem onClick={() => { setMenu(false); onMerge() }}>{m.kind === 'discuss' ? <><Undo2 className="size-3.5" />원래 프로젝트로 돌려보내기…</> : <><FolderOpen className="size-3.5" />원본에 반영…</>}</MItem>
              <MItem onClick={() => { setMenu(false); onArchive() }}>{m.archived ? <><ArchiveRestore className="size-3.5" />보관 해제</> : <><Archive className="size-3.5" />보관함으로</>}</MItem>
              <MItem onClick={() => { setMenu(false); onDelete() }} danger><Trash2 className="size-3.5" />삭제</MItem>
            </div>
          )}
        </div>
      </div>
      <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
        {m.kind === 'discuss' && <Badge tone="warn"><MessagesSquare className="size-3" />논의 · 프로젝트 {Object.keys(m.origins ?? {}).length}개</Badge>}
        <Badge tone={m.owner === me ? 'accent' : 'neutral'}>{m.owner === me ? '내 담당' : m.owner}</Badge>
        {m.part && <Badge>{m.part[0]}/{m.part[1]} 나눔</Badge>}
        {(m.n_refs ?? 0) > 0 && <Badge tone="warn">★ 참고 {m.n_refs}</Badge>}
        {jobs > 0 && <Badge tone="accent">자동 라벨 {jobs}</Badge>}
        {m.merges?.length > 0 && <Badge tone="ok">반영 {m.merges.length}회</Badge>}
        {(m.writebacks?.length ?? 0) > 0 && <Badge tone="ok">돌려보냄 {m.writebacks!.length}회</Badge>}
      </div>
      {m.desc && <div className="line-clamp-2 text-[11px] text-muted">{m.desc}</div>}
      <div className="mt-auto flex flex-col gap-1">
        <ProgressBar s={s} />
        <div className="flex items-center gap-2 text-[11px] text-muted">
          <span className="font-mono">{done.toLocaleString('ko-KR')}/{s.n.toLocaleString('ko-KR')}</span>
          <span className="text-faint">확정 {s.ok} · 제외 {s.reject}{s.discuss ? <> · <span className="text-warn">경계 {s.discuss}</span></> : null}</span>
          <span className="ml-auto font-mono font-medium text-fg">{pct}%</span>
        </div>
      </div>
      <div className="flex items-center gap-2 border-t border-line pt-2 text-[11px] text-faint">
        <span>{fmtAgo(m.last_activity ?? m.created)} 작업</span>
        {viewers.length > 0 && <span className="flex items-center gap-1 text-ok"><Users className="size-3" />{viewers.join(', ')}</span>}
        <Button size="sm" variant={m.owner === me ? 'primary' : 'default'} className="ml-auto" onClick={onOpen}>열기</Button>
      </div>
    </div>
  )
}

function MItem({ children, onClick, danger }: { children: React.ReactNode; onClick: () => void; danger?: boolean }) {
  return <button type="button" onClick={onClick} className={cn('flex items-center gap-2 rounded px-2 py-1.5 text-left text-xs hover:bg-hover', danger && 'text-err')}>{children}</button>
}

function EditDialog({ m, onClose, onSaved }: { m: ProjectMeta; onClose: () => void; onSaved: () => void }) {
  const users = useStore((s) => s.info?.users ?? NONE)
  const [name, setName] = useState(m.name)
  const [owner, setOwner] = useState(m.owner)
  const [desc, setDesc] = useState(m.desc)
  const [busy, setBusy] = useState(false)
  return (
    <Dialog open onOpenChange={(o) => { if (!o) onClose() }} title="프로젝트 정보" width={460}
      footer={<div className="ml-auto flex gap-2"><Button variant="ghost" onClick={onClose}>취소</Button>
        <Button variant="primary" loading={busy} onClick={async () => {
          setBusy(true)
          try { await api.patchProject(m.id, { name: name.trim() || m.name, owner: owner.trim() || m.owner, desc }); onSaved() } catch (e) { toast.error((e as Error).message) } finally { setBusy(false) }
        }}>저장</Button></div>}>
      <div className="flex flex-col gap-3">
        <Field label="이름"><Input value={name} onChange={(e) => setName(e.target.value)} /></Field>
        <Field label="담당"><Input value={owner} onChange={(e) => setOwner(e.target.value)} list="mr-users" /></Field>
        <datalist id="mr-users">{users.map((u) => <option key={u} value={u} />)}</datalist>
        <Field label="설명"><textarea value={desc} onChange={(e) => setDesc(e.target.value)} rows={3} className="rounded-md border border-line bg-panel p-2 text-[13px] outline-none focus:border-accent" /></Field>
      </div>
    </Dialog>
  )
}
