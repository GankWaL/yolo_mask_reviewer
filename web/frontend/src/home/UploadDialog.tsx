import { CheckCircle2, FolderUp, Pause, Play, Upload } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { api, ApiError } from '../api'
import { Button, Dialog, Field, Input, Spinner, Switch } from '../components/ui'
import { cn, fmtInt } from '../lib/utils'
import { useStore } from '../store'
import type { UploadInfo, UploadResult } from '../types'

const IMG = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp']
const REVIEW = ['labels_reviewed', 'labels_auto', 'review_state.json']   // 검수 결과 (빼고 보낼 수 있음)
const SKIP_DIRS = ['__pycache__']
const ext = (p: string) => { const i = p.lastIndexOf('.'); return i < 0 ? '' : p.slice(i).toLowerCase() }
const fmtB = (b: number) => (b >= 1e9 ? `${(b / 1e9).toFixed(2)}GB` : b >= 1e6 ? `${(b / 1e6).toFixed(1)}MB` : `${Math.ceil(b / 1e3)}KB`)
const fmtT = (s: number) => (s >= 3600 ? `${Math.floor(s / 3600)}시간 ${Math.round((s % 3600) / 60)}분` : s >= 60 ? `${Math.floor(s / 60)}분 ${Math.round(s % 60)}초` : `${Math.round(s)}초`)

type Ent = { rel: string; file: File }
type Prog = { b: number; tb: number; n: number; tn: number; t0: number; b0: number }

/** 작업자 PC 의 폴더 → 서버의 가져오기 폴더. 브라우저가 파일 내용을 읽어 보낸다.
 *  폴더 고르기에서 브라우저가 링크(심볼릭 링크)를 빼고 줄 수 있으므로, 이미지가 하나도 없으면 막고 데스크톱 판·CLI 를 안내한다. */
export function UploadDialog({ onClose, onDone }: { onClose: () => void; onDone: (path: string, then: 'project' | 'convert') => void }) {
  const user = useStore((s) => s.user)
  const [info, setInfo] = useState<UploadInfo | null>(null)
  const [infoErr, setInfoErr] = useState<string | null>(null)
  const [top, setTop] = useState('')
  const [all, setAll] = useState<Ent[] | null>(null)
  const [nOther, setNOther] = useState(0)
  const [name, setName] = useState('')
  const [withReview, setWithReview] = useState(true)
  const [state, setState] = useState<'idle' | 'running' | 'paused' | 'finishing' | 'done'>('idle')
  const [err, setErr] = useState<string | null>(null)
  const [prog, setProg] = useState<Prog | null>(null)
  const [res, setRes] = useState<UploadResult | null>(null)
  const inp = useRef<HTMLInputElement>(null)
  const ctl = useRef<AbortController | null>(null)
  const live = useRef<Prog | null>(null)

  useEffect(() => { api.uploads().then(setInfo).catch((e) => setInfoErr((e as Error).message)) }, [])
  useEffect(() => {          // 올리는 중에 창·탭을 닫으려 하면 묻기
    if (state !== 'running') return
    const h = (e: BeforeUnloadEvent) => { e.preventDefault() }
    window.addEventListener('beforeunload', h)
    const t = setInterval(() => { if (live.current) setProg({ ...live.current }) }, 250)
    return () => { window.removeEventListener('beforeunload', h); clearInterval(t) }
  }, [state])
  useEffect(() => () => ctl.current?.abort(), [])

  const exts = useMemo(() => new Set(info?.exts ?? []), [info])
  const pick = (fl: FileList | null) => {
    if (!fl || !fl.length) return
    const ents: Ent[] = []
    let other = 0
    let t = ''
    for (const f of Array.from(fl)) {
      const parts = (f.webkitRelativePath || f.name).split('/')
      t = t || parts[0]
      const rel = parts.slice(1).join('/')
      if (!rel || parts.slice(1).some((p) => p.startsWith('.') || SKIP_DIRS.includes(p))) continue
      if (!exts.has(ext(rel))) { other++; continue }
      ents.push({ rel, file: f })
    }
    setTop(t); setName(t); setAll(ents); setNOther(other); setErr(null); setRes(null); setProg(null); setState('idle')
  }
  const isReview = (rel: string) => REVIEW.includes(rel.split('/')[0])
  const list = useMemo(() => (all ?? []).filter((e) => withReview || !isReview(e.rel)), [all, withReview])
  const st = useMemo(() => {
    let img = 0, txt = 0, b = 0
    for (const e of list) { b += e.file.size; if (IMG.includes(ext(e.rel))) img++; else if (ext(e.rel) === '.txt') txt++ }
    const dataset = list.some((e) => e.rel.startsWith('images/'))
    return { img, txt, b, dataset, review: (all ?? []).some((e) => isReview(e.rel)) }
  }, [list, all])
  const pend = info?.pending.find((p) => p.name === name.trim() && p.by === user)
  const other = info?.pending.find((p) => p.name === name.trim() && p.by !== user)
  const tooBig = info ? list.filter((e) => e.file.size > info.max_file) : []

  const run = async () => {
    setErr(null)
    const tb = list.reduce((a, e) => a + e.file.size, 0)
    let s
    try { s = await api.uploadStart(name.trim(), list.length, tb) } catch (e) { setErr((e as Error).message); return }
    if (s.name !== name.trim()) setName(s.name)
    const todo = list.filter((e) => s.have[e.rel] !== e.file.size)
    const b0 = tb - todo.reduce((a, e) => a + e.file.size, 0)
    live.current = { b: b0, tb, n: list.length - todo.length, tn: list.length, t0: Date.now(), b0 }
    setProg({ ...live.current })
    const c = new AbortController()
    ctl.current = c
    setState('running')
    let i = 0
    let fail: Error | null = null
    const worker = async () => {
      while (i < todo.length && !c.signal.aborted) {
        const e = todo[i++]
        for (let k = 0; ; k++) {
          try { await api.uploadPut(s.name, e.rel, e.file, c.signal); break } catch (x) {
            if (c.signal.aborted) return
            const code = x instanceof ApiError ? x.status : 0
            if (k >= 2 || [400, 404, 409, 413, 507].includes(code)) { fail = new Error(`${e.rel}: ${(x as Error).message}`); c.abort(); return }
            await new Promise((r) => setTimeout(r, 1000 * (k + 1)))
          }
        }
        const p = live.current!
        p.b += e.file.size; p.n += 1
      }
    }
    await Promise.all(Array.from({ length: 4 }, worker))
    setProg({ ...live.current! })
    if (fail || c.signal.aborted) {
      setState('paused')
      if (fail) setErr((fail as Error).message)
      void api.uploads().then(setInfo).catch(() => {})
      return
    }
    setState('finishing')
    try { setRes(await api.uploadFinish(s.name)); setState('done') } catch (e) { setErr((e as Error).message); setState('paused') }
  }
  const stop = () => ctl.current?.abort()
  const discard = async () => {
    try { await api.uploadCancel(name.trim()); setInfo(await api.uploads()); setProg(null); setState('idle') } catch (e) { setErr((e as Error).message) }
  }

  const p = prog
  const sp = p ? (p.b - p.b0) / Math.max((Date.now() - p.t0) / 1000, 0.001) : 0
  const busy = state === 'running' || state === 'finishing'
  return (
    <Dialog open onOpenChange={(o) => { if (!o && !busy) onClose() }} title="내 PC 폴더를 서버로 올리기" width={680}
      description={<>작업할 폴더를 서버에 올립니다. 올린 폴더는 서버의 <span className="font-mono">{info?.base ?? '…'}</span> 에 놓입니다.</>}
      footer={<>
        {busy && <span className="flex items-center gap-1.5 text-xs text-muted"><Spinner className="size-3.5" />{state === 'finishing' ? '정리하는 중…' : '올리는 중 — 창을 닫지 마세요'}</span>}
        <div className="ml-auto flex gap-2">
          {res ? <>
            {res.is_dataset && <Button onClick={() => onDone(res.path, 'convert')}>변환하기…</Button>}
            <Button variant="primary" onClick={() => onDone(res.path, res.is_dataset ? 'project' : 'convert')}>{res.is_dataset ? '이 데이터셋으로 프로젝트 만들기' : '데이터셋으로 변환하기…'}</Button>
          </> : <>
            {state === 'paused' && <Button variant="ghost" onClick={() => void discard()} title="서버에 받아 둔 것을 지웁니다">받은 것 지우기</Button>}
            {!busy && <Button variant="ghost" onClick={onClose}>닫기</Button>}
            {state === 'running'
              ? <Button onClick={stop}><Pause className="size-3.5" />멈추기</Button>
              : <Button variant="primary" onClick={() => void run()} loading={state === 'finishing'}
                disabled={!list.length || !st.img || !name.trim() || !!other || tooBig.length > 0 || state === 'finishing'}>
                {state === 'paused' || pend ? <><Play className="size-3.5" />이어 올리기</> : <><Upload className="size-3.5" />올리기</>}</Button>}
          </>}
        </div>
      </>}>
      {infoErr && <div className="text-sm text-err">{infoErr}</div>}
      {!res && (
        <div className="flex flex-col gap-3 text-xs">
          <input ref={inp} type="file" multiple className="hidden" {...{ webkitdirectory: '', directory: '' }} onChange={(e) => { pick(e.target.files); e.target.value = '' }} />
          <div className="flex items-center gap-2">
            <Button onClick={() => inp.current?.click()} disabled={busy || !info}><FolderUp className="size-3.5" />{all ? '다른 폴더 고르기' : '올릴 폴더 고르기'}</Button>
            {all && <span className="truncate font-mono text-muted">{top}/</span>}
          </div>
          {!all && <div className="rounded-md bg-hover p-2.5 text-[11px] leading-relaxed text-muted">
            데이터셋 폴더(images/ labels/ …)든 이미지만 든 폴더든 됩니다. 이미지·txt·yaml·csv·json 만 보내고 나머지는 건너뜁니다.
            브라우저가 "이 사이트에 파일을 업로드할까요?" 하고 물으면 허용하세요.
          </div>}
          {all && <>
            <div className="grid grid-cols-4 gap-2">
              <Stat label="보낼 파일" v={fmtInt(list.length)} />
              <Stat label="이미지" v={fmtInt(st.img)} />
              <Stat label="라벨 txt" v={fmtInt(st.txt)} />
              <Stat label="크기" v={fmtB(st.b)} />
            </div>
            {nOther > 0 && <div className="text-[11px] text-faint">그 밖의 파일 {fmtInt(nOther)}개는 보내지 않습니다</div>}
            {!list.length && <div className="rounded-md bg-err-soft p-2 text-err">보낼 파일이 없습니다</div>}
            {list.length > 0 && st.img === 0 && <div className="rounded-md bg-err-soft p-2 text-err">
              이미지가 하나도 없습니다. 이미지가 링크(바로 가기)로 된 폴더면 브라우저가 링크를 빼고 읽었을 수 있습니다 —
              데스크톱 판의 <b>파일 → 서버로 보내기</b> 나 <span className="font-mono">python -m mask_reviewer upload</span> 를 쓰세요 (링크도 실제 파일로 보냄).</div>}
            {tooBig.length > 0 && <div className="rounded-md bg-err-soft p-2 text-err">파일 하나가 {fmtB(info!.max_file)} 를 넘습니다: {tooBig[0].rel}</div>}
            {st.review && <Switch checked={withReview} onChange={(v) => { if (!busy) setWithReview(v) }} label="검수 결과도 같이 보내기"
              description="labels_reviewed·labels_auto·review_state.json — 이 PC 에서 하던 검수(편집본·판정·메모)를 서버에서 이어 합니다" />}
            <Field label="서버에 둘 폴더 이름" hint={!st.img ? undefined : st.dataset ? '데이터셋 형식(images/)이라 올린 뒤 바로 프로젝트를 만들 수 있습니다' : '이미지만 든 폴더라 올린 뒤 데이터셋으로 변환합니다'}>
              <Input value={name} onChange={(e) => setName(e.target.value)} disabled={busy || state === 'paused'} className="font-mono text-xs" />
            </Field>
            {other && <div className="rounded-md bg-err-soft p-2 text-err">{other.by} 님이 같은 이름으로 올리는 중입니다 — 다른 이름을 쓰세요</div>}
            {pend && state === 'idle' && <div className="rounded-md bg-accent-soft/50 p-2 text-muted">전에 올리다 멈춘 것이 있습니다 ({fmtInt(pend.n_received)}/{fmtInt(pend.n_files)}개) — 이어 올리면 받은 파일은 건너뜁니다</div>}
          </>}
          {p && (
            <div className="flex flex-col gap-1">
              <div className="h-2 overflow-hidden rounded-full bg-hover">
                <div className={cn('h-full transition-[width] duration-200', state === 'paused' ? 'bg-warn' : 'bg-accent')} style={{ width: `${p.tb ? (100 * p.b) / p.tb : 0}%` }} />
              </div>
              <div className="flex gap-3 font-mono text-[11px] text-muted">
                <span>{fmtInt(p.n)}/{fmtInt(p.tn)}개</span><span>{fmtB(p.b)}/{fmtB(p.tb)}</span>
                {state === 'running' && sp > 0 && <><span>{fmtB(sp)}/s</span><span className="ml-auto">남은 시간 약 {fmtT((p.tb - p.b) / sp)}</span></>}
                {state === 'paused' && <span className="ml-auto text-warn">멈춤 — 받은 것은 서버에 남아 있습니다</span>}
              </div>
            </div>
          )}
          {err && <div className="rounded-md bg-err-soft p-2 text-err">{err}</div>}
        </div>
      )}
      {res && (
        <div className="flex flex-col gap-2 text-xs">
          <div className="flex items-center gap-1.5 font-medium text-ok"><CheckCircle2 className="size-4" />올렸습니다</div>
          <div className="font-mono text-[11px] break-all text-muted">{res.path}</div>
          <div className="text-muted">파일 {fmtInt(res.n_files)}개 · 이미지 {fmtInt(res.n_images)}장 · {fmtB(res.bytes)}{res.has_state && ' · 검수 기록 포함'}
            {res.missing > 0 && <span className="text-warn"> · 받지 못한 파일 {fmtInt(res.missing)}개</span>}</div>
          <div className="text-muted">{res.is_dataset ? '데이터셋 형식입니다 — 바로 프로젝트를 만들 수 있습니다. YOLO 학습 폴더라 라벨 폴더를 따로 맞추려면 "변환하기".' : '이미지만 든 폴더입니다 — 데이터셋 형식으로 변환한 뒤 프로젝트를 만듭니다.'}</div>
        </div>
      )}
    </Dialog>
  )
}

function Stat({ label, v }: { label: string; v: string }) {
  return (
    <div className="rounded-md border border-line p-2">
      <div className="text-[11px] text-muted">{label}</div>
      <div className="mt-0.5 font-mono text-base">{v}</div>
    </div>
  )
}
