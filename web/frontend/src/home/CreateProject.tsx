import { ArrowLeft, Database, FolderInput, FolderUp, RefreshCw, Search, Star } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { toast } from 'sonner'
import { api, type CreateBody } from '../api'
import { Button, Dialog, Field, Input, Segmented, Select, Spinner, Switch } from '../components/ui'
import { cn, fmtInt } from '../lib/utils'
import { STATUS_LABEL, useStore, NONE } from '../store'
import type { ProjectMeta, SourceInfo, SourceItem, Status } from '../types'
import { ImportDialog } from './ImportDialog'
import { UploadDialog } from './UploadDialog'

export function CreateProjectDialog({ onClose, onCreated }: { onClose: () => void; onCreated: (m: ProjectMeta[]) => void }) {
  const user = useStore((s) => s.user)
  const users = useStore((s) => s.info?.users ?? NONE)
  const [sources, setSources] = useState<SourceItem[] | null>(null)
  const [srcQ, setSrcQ] = useState('')
  const [src, setSrc] = useState<SourceItem | null>(null)
  const [info, setInfo] = useState<SourceInfo | null>(null)
  const [infoErr, setInfoErr] = useState<string | null>(null)

  const [statuses, setStatuses] = useState<Status[]>(['pending'])
  const [codes, setCodes] = useState<Set<string>>(new Set())
  const [codeQ, setCodeQ] = useState('')
  const [excl, setExcl] = useState(true)
  const [limit, setLimit] = useState(0)
  const [sample, setSample] = useState<'first' | 'random' | 'spread'>('spread')
  const [stemsText, setStemsText] = useState('')
  const [inherit, setInherit] = useState(true)
  const [withEx, setWithEx] = useState(true)
  const [name, setName] = useState('')
  const [desc, setDesc] = useState('')
  const [parts, setParts] = useState(1)
  const [owners, setOwners] = useState<string[]>([user])
  const [splitBy, setSplitBy] = useState<'code' | 'order'>('code')
  const [busy, setBusy] = useState(false)
  const [importing, setImporting] = useState<false | true | string>(false)      // 문자열 = 이 폴더로 바로 시작
  const [uploading, setUploading] = useState(false)

  const loadSources = (force = false, pick?: string) => {
    setSources(null)
    api.sources(force).then((r) => {
      setSources(r.items)
      const it = pick ? r.items.find((x) => x.path === pick) : null
      if (it) setSrc(it)
    }).catch((e) => toast.error((e as Error).message))
  }
  useEffect(() => loadSources(), [])
  useEffect(() => {
    if (!src) return
    setInfo(null); setInfoErr(null)
    api.sourceInfo(src.path).then((r) => { setInfo(r); setCodes(new Set()) }).catch((e) => setInfoErr((e as Error).message))
    setName(src.rel.split('/').pop() ?? '')
  }, [src])
  useEffect(() => { setOwners((o) => Array.from({ length: parts }, (_, i) => o[i] ?? (i === 0 ? user : ''))) }, [parts, user])

  const est = useMemo(() => {
    if (!info) return 0
    const pool = info.codes.filter((c) => !codes.size || codes.has(c.code))
    let n = pool.reduce((a, c) => a + (statuses.length ? statuses.reduce((b, s) => b + c[s], 0) : c.n), 0)
    if (limit > 0) n = Math.min(n, limit)
    return n
  }, [info, codes, statuses, limit])
  const shownCodes = useMemo(() => (info?.codes ?? []).filter((c) => !codeQ || c.code.toLowerCase().includes(codeQ.toLowerCase())), [info, codeQ])
  const stems = stemsText.split(/[\s,]+/).map((s) => s.trim()).filter(Boolean)

  const create = async () => {
    if (!src) return
    const body: CreateBody = {
      source: src.path, name: name.trim(), desc, codes: [...codes], statuses, stems, limit, sample, inherit, with_exemplars: withEx,
      exclude_in_projects: excl, parts, part_owners: owners.map((o) => o.trim()), split_by: splitBy, owner: owners[0]?.trim() || user,
    }
    setBusy(true)
    try {
      const r = await api.create(body)
      toast.success(r.items.length > 1 ? `프로젝트 ${r.items.length}개를 만들었습니다 (${r.items.map((m) => `${m.owner} ${m.n_images}장`).join(', ')})` : `프로젝트를 만들었습니다 (${r.items[0].n_images}장)`)
      void useStore.getState().loadInfo()
      onCreated(r.items)
    } catch (e) { toast.error((e as Error).message) } finally { setBusy(false) }
  }

  // ---------------------------------------------------------- 1. 원본 고르기
  if (!src) {
    const list = (sources ?? []).filter((s) => !srcQ || s.rel.toLowerCase().includes(srcQ.toLowerCase()))
    return (
      <Dialog open onOpenChange={(o) => { if (!o) onClose() }} title="새 프로젝트 — 원본 데이터셋" width={720}
        description="데이터셋 폴더(images/ · labels/ · manifest.csv · dataset.yaml)를 고르세요. 이미지 파일만 있는 폴더는 '이미지 폴더 가져오기'로 먼저 바꿉니다.">
        <div className="flex flex-col gap-2">
          <div className="flex gap-2">
            <div className="relative flex-1">
              <Search className="absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-faint" />
              <Input value={srcQ} onChange={(e) => setSrcQ(e.target.value)} placeholder="폴더 이름으로 찾기" className="pl-8" autoFocus />
            </div>
            <Button variant="ghost" onClick={() => loadSources(true)} title="다시 찾기"><RefreshCw className="size-3.5" /></Button>
            <Button onClick={() => setUploading(true)} title="내 PC 의 폴더를 서버로 올립니다 (데이터셋이든 이미지 폴더든)"><FolderUp className="size-3.5" />내 PC 에서 올리기…</Button>
            <Button onClick={() => setImporting(true)} title="이미지 파일만 있는 폴더를 데이터셋 형식으로 바꿉니다"><FolderInput className="size-3.5" />이미지 폴더 가져오기…</Button>
          </div>
          {!sources && <div className="flex justify-center p-8"><Spinner /></div>}
          {sources && list.length === 0 && (
            <div className="p-6 text-center text-sm text-muted">
              데이터셋을 찾지 못했습니다. 이미지만 있는 폴더라면 <button type="button" className="text-accent hover:underline" onClick={() => setImporting(true)}>이미지 폴더 가져오기</button>로
              바꾸거나, 오른쪽 위 설정에서 데이터 폴더를 확인하세요.
            </div>
          )}
          <div className="flex max-h-[55vh] flex-col gap-1 overflow-y-auto">
            {list.map((s) => (
              <button key={s.path} type="button" onClick={() => setSrc(s)} className="flex items-center gap-3 rounded-lg border border-line px-3 py-2 text-left hover:border-accent hover:bg-accent-soft/40">
                <Database className="size-4 shrink-0 text-faint" />
                <div className="min-w-0 flex-1">
                  <div className="truncate font-mono text-xs">{s.rel}</div>
                  <div className="truncate text-[10px] text-faint">{s.root}</div>
                </div>
                <span className="font-mono text-xs text-muted">{fmtInt(s.n_images)}장</span>
                {s.has_state && <span className="rounded bg-hover px-1.5 text-[10px] text-muted">검수 기록</span>}
              </button>
            ))}
          </div>
        </div>
        {importing && <ImportDialog sources={sources ?? []} onClose={() => setImporting(false)} initialPath={typeof importing === 'string' ? importing : undefined}
          onDone={(out) => { setImporting(false); loadSources(true, out) }} />}
        {uploading && <UploadDialog onClose={() => setUploading(false)}
          onDone={(path, then) => { setUploading(false); if (then === 'project') loadSources(true, path); else setImporting(path) }} />}
      </Dialog>
    )
  }

  // ---------------------------------------------------------- 2. 범위·나누기
  return (
    <Dialog open onOpenChange={(o) => { if (!o) onClose() }} width={860}
      title={<span className="flex items-center gap-2"><button type="button" onClick={() => setSrc(null)} className="text-muted hover:text-fg"><ArrowLeft className="size-4" /></button>새 프로젝트 — {src.rel}</span>}
      description={info ? <>전체 {fmtInt(info.n)}장 · 확정 {fmtInt(info.statuses.ok)} · 미검수 {fmtInt(info.statuses.pending)} · 제외 {fmtInt(info.statuses.reject)}{info.statuses.discuss ? <> · 경계 {fmtInt(info.statuses.discuss)}</> : null} · 다른 프로젝트에 들어간 {fmtInt(info.n_in_projects)}장</> : '읽는 중…'}
      footer={<>
        <span className="text-xs text-muted">약 <b className="font-mono text-fg">{fmtInt(stems.length ? Math.min(est, stems.length) : est)}</b>장{parts > 1 ? ` → ${parts}명에게 약 ${fmtInt(Math.round(est / parts))}장씩` : ''}{withEx && info ? ' + 같은 제품 ★ 대표' : ''}{excl && info?.n_in_projects ? ' (다른 프로젝트 것 빼면 더 적음)' : ''}</span>
        <div className="ml-auto flex gap-2">
          <Button variant="ghost" onClick={onClose}>취소</Button>
          <Button variant="primary" onClick={create} loading={busy} disabled={!info || est === 0 || !!(info.missing_images && info.missing_images.n >= info.missing_images.of)}>{parts > 1 ? `${parts}개 만들기` : '만들기'}</Button>
        </div>
      </>}>
      {infoErr && <div className="text-sm text-err">{infoErr}</div>}
      {!info && !infoErr && <div className="flex justify-center p-10"><Spinner /></div>}
      {info?.missing_images && info.missing_images.n > 0 && (
        <div className="mb-3 rounded-md bg-err-soft p-2.5 text-xs">
          <div className="font-medium text-err">이 원본의 이미지 {info.missing_images.sampled ? '약 ' : ''}{fmtInt(info.missing_images.n)}/{fmtInt(info.missing_images.of)}장은 실제 파일이 서버에 없습니다 (깨진 링크)</div>
          <div className="mt-0.5 truncate font-mono text-[10px] text-muted" title={info.missing_images.target ?? ''}>예: {info.missing_images.example} → {info.missing_images.target}</div>
          <div className="mt-0.5 text-muted">다른 PC 에서 링크째 복사한 폴더일 수 있습니다. 실제 이미지 파일을 원본 폴더에 넣어야 열립니다.
            {info.missing_images.n < info.missing_images.of ? ' 그대로 만들어도 되고, 나중에 원본을 고친 뒤 프로젝트에서 ⟳ 다시 읽기를 누르면 살아납니다.' : ' 모두 없어서 프로젝트를 만들 수 없습니다.'}</div>
        </div>
      )}
      {info && (
        <div className="grid grid-cols-[1fr_300px] gap-5">
          <div className="flex min-w-0 flex-col gap-3">
            <Field label="판정">
              <div className="flex gap-1.5">
                {(['pending', 'ok', 'reject', 'discuss'] as Status[]).map((s) => (
                  <button key={s} type="button" onClick={() => setStatuses(statuses.includes(s) ? statuses.filter((x) => x !== s) : [...statuses, s])}
                    className={cn('h-7 rounded-md border px-2.5 text-xs', statuses.includes(s) ? 'border-transparent bg-accent-soft font-medium text-accent' : 'border-line text-muted hover:text-fg')}>
                    {STATUS_LABEL[s]} <span className="font-mono opacity-70">{fmtInt(info.statuses[s])}</span>
                  </button>
                ))}
                {statuses.length === 0 && <span className="self-center text-[11px] text-faint">비우면 판정 상관없이 전부</span>}
              </div>
            </Field>
            <Field label={`제품코드 ${codes.size ? `${codes.size}개 고름` : '(전부)'}`}>
              <div className="flex flex-col gap-1.5">
                <div className="flex gap-1.5">
                  <Input value={codeQ} onChange={(e) => setCodeQ(e.target.value)} placeholder="코드 찾기" className="h-7 flex-1 text-xs" />
                  <Button size="sm" variant="ghost" onClick={() => setCodes(new Set(shownCodes.map((c) => c.code)))}>보이는 것 모두</Button>
                  <Button size="sm" variant="ghost" onClick={() => setCodes(new Set())}>비우기</Button>
                </div>
                <div className="grid max-h-60 grid-cols-2 gap-0.5 overflow-y-auto rounded-md border border-line p-1">
                  {shownCodes.map((c) => {
                    const n = statuses.length ? statuses.reduce((a, s) => a + c[s], 0) : c.n
                    return (
                      <label key={c.code} className={cn('flex cursor-pointer items-center gap-1.5 rounded px-1.5 py-0.5 text-[11px] hover:bg-hover', !n && 'opacity-40')}>
                        <input type="checkbox" checked={codes.has(c.code)} onChange={() => { const s = new Set(codes); if (s.has(c.code)) s.delete(c.code); else s.add(c.code); setCodes(s) }} />
                        <span className="font-mono">{c.code || '(없음)'}</span>
                        {c.ex > 0 && <span className="flex items-center text-warn" title={`★ 대표 ${c.ex}장`}><Star className="size-2.5 fill-current" />{c.ex}</span>}
                        <span className="ml-auto font-mono text-faint">{n}/{c.n}</span>
                      </label>
                    )
                  })}
                </div>
              </div>
            </Field>
            <div className="grid grid-cols-2 gap-3">
              <Field label="최대 장수 (0 = 제한 없음)"><Input type="number" min={0} value={limit} onChange={(e) => setLimit(Math.max(0, Number(e.target.value) || 0))} /></Field>
              <Field label="줄일 때 고르는 법">
                <Select value={sample} onChange={(e) => setSample(e.target.value as typeof sample)} disabled={!limit}>
                  <option value="spread">고르게 띄엄띄엄</option><option value="random">무작위</option><option value="first">앞에서부터</option>
                </Select>
              </Field>
            </div>
            <details>
              <summary className="cursor-pointer text-xs text-muted">이름 목록으로 고르기 (선택)</summary>
              <textarea value={stemsText} onChange={(e) => setStemsText(e.target.value)} rows={4} placeholder="stem 을 줄마다 (또는 쉼표·공백으로) — 위 조건과 함께 적용"
                className="mt-1.5 w-full rounded-md border border-line bg-bg p-2 font-mono text-[11px] outline-none focus:border-accent" />
              {stems.length > 0 && <div className="text-[11px] text-faint">{stems.length}개</div>}
            </details>
            <div className="flex flex-col gap-2.5">
              <Switch checked={excl} onChange={setExcl} label="다른 프로젝트에 이미 들어간 이미지 빼기" description={`보관하지 않은 프로젝트 ${info.projects.filter((p) => !p.archived).length}개가 ${fmtInt(info.n_in_projects)}장을 쓰는 중 — 같은 이미지를 두 사람이 고치지 않게`} />
              <Switch checked={withEx} onChange={setWithEx} label="같은 제품의 ★ 대표도 참고용으로 넣기" description="대표 전파의 기준이 됩니다 (대표는 확정 상태로 들어옴)" />
              <Switch checked={inherit} onChange={setInherit} label="지금까지의 검수 결과 가져오기" description="편집본·자동 라벨·판정·메모를 그대로 가져와 이어서 작업 (끄면 원본 라벨부터)" />
            </div>
          </div>
          <div className="flex flex-col gap-3 border-l border-line pl-5">
            <Field label="프로젝트 이름"><Input value={name} onChange={(e) => setName(e.target.value)} placeholder={src.rel.split('/').pop()} /></Field>
            <Field label="설명 (선택)"><textarea value={desc} onChange={(e) => setDesc(e.target.value)} rows={2} className="rounded-md border border-line bg-panel p-2 text-xs outline-none focus:border-accent" placeholder="무엇을 검수하는지" /></Field>
            <Field label="몇 명에게 나눌까" hint="나누면 사람마다 독립된 프로젝트가 생깁니다 (이름 뒤에 1/n)">
              <div className="flex items-center gap-2">
                <input type="range" min={1} max={10} value={parts} onChange={(e) => setParts(Number(e.target.value))} className="flex-1" />
                <span className="w-6 text-right font-mono">{parts}</span>
              </div>
            </Field>
            {parts > 1 && (
              <Segmented value={splitBy} onChange={setSplitBy} options={[{ value: 'code', label: '제품마다 고르게', title: '각 부분에 같은 제품이 비슷한 비율로' }, { value: 'order', label: '순서대로 자르기' }]} />
            )}
            <div className="flex flex-col gap-1.5">
              <span className="text-xs font-medium text-muted">{parts > 1 ? '담당' : '담당자'}</span>
              {owners.map((o, i) => (
                <div key={i} className="flex items-center gap-2">
                  {parts > 1 && <span className="w-8 text-right font-mono text-[11px] text-faint">{i + 1}/{parts}</span>}
                  <Input value={o} onChange={(e) => setOwners(owners.map((x, k) => (k === i ? e.target.value : x)))} list="mr-users2" placeholder={i === 0 ? user : '이름 (비우면 나)'} className="h-7 text-xs" />
                </div>
              ))}
              <datalist id="mr-users2">{[...new Set([user, ...users])].map((u) => <option key={u} value={u} />)}</datalist>
            </div>
          </div>
        </div>
      )}
    </Dialog>
  )
}
