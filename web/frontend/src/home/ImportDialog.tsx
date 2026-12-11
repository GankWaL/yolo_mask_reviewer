import { ArrowLeft, CheckCircle2, ChevronRight, Database, Folder, FolderInput, FolderSearch, Images } from 'lucide-react'
import { type ReactNode, useEffect, useState } from 'react'
import { toast } from 'sonner'
import { api } from '../api'
import { Button, Dialog, Field, Input, Segmented, Select, Spinner, Switch } from '../components/ui'
import { cn, fmtInt } from '../lib/utils'
import type { BrowseResult, ImportInspect, ImportLabelsMatch, ImportResult, SourceItem, Task } from '../types'

type NamesMode = 'found' | 'copy' | 'type'
type LabelsMode = 'auto' | 'dir' | 'none'

/** 이미지가 든 아무 폴더 → 검수 데이터셋(images/ labels/ manifest.csv dataset.yaml). 끝나면 onDone(만든 폴더). */
export function ImportDialog({ onClose, onDone, sources, initialPath }: { onClose: () => void; onDone: (out: string) => void; sources: SourceItem[]; initialPath?: string }) {
  const [picked, setPicked] = useState<string | null>(initialPath ?? null)
  const [recursive, setRecursive] = useState(true)
  const [ins, setIns] = useState<ImportInspect | null>(null)
  const [insErr, setInsErr] = useState<string | null>(null)
  // 옵션
  const [out, setOut] = useState('')
  const [linkMode, setLinkMode] = useState('symlink')
  const [labels, setLabels] = useState<LabelsMode>('auto')
  const [labelsDir, setLabelsDir] = useState('')
  const [pickLabels, setPickLabels] = useState(false)
  const [match, setMatch] = useState<ImportLabelsMatch | null>(null)
  const [matchErr, setMatchErr] = useState<string | null>(null)
  const [namesMode, setNamesMode] = useState<NamesMode>('found')
  const [namesFrom, setNamesFrom] = useState('')
  const [namesText, setNamesText] = useState('')
  const [codeFrom, setCodeFrom] = useState('stem')
  const [keepHoles, setKeepHoles] = useState(true)
  const [task, setTask] = useState<Task | null>(null)
  const [busy, setBusy] = useState(false)

  const applyNames = (names: Record<string, string>) => {
    const has = Object.keys(names).length > 0
    setNamesMode(has ? 'found' : 'type')
    setNamesText(has ? Object.values(names).join('\n') : '')
  }
  useEffect(() => {
    if (!picked) return
    setIns(null); setInsErr(null)
    api.importInspect(picked, recursive).then((r) => {
      setIns(r); setOut(r.default_out)
      applyNames(r.names)
      setCodeFrom(r.n_code_from_stem > r.n_images * 0.5 ? 'stem' : r.folder_codes.length > 1 ? 'folder' : 'none')
      // images/ 를 골랐는데 옆에 labels/ 가 있거나, 고른 폴더 안에 labels/ 가 있으면 그 폴더로 미리 맞춰 둔다
      if (r.suggest_labels_dir) { setLabels('dir'); setLabelsDir(r.suggest_labels_dir) } else { setLabels('auto'); setLabelsDir('') }
    }).catch((e) => setInsErr((e as Error).message))
  }, [picked, recursive])
  // 라벨 폴더를 지정하면 그 폴더와 짝지은 결과를 정확히 센다 (적는 중에는 조금 기다렸다가)
  useEffect(() => {
    setMatch(null); setMatchErr(null)
    if (!picked || labels !== 'dir' || !labelsDir.trim()) return
    let live = true
    const t = setTimeout(() => {
      api.importInspect(picked, recursive, labelsDir.trim()).then((r) => {
        if (!live) return
        setMatch(r.labels_dir)
        // 이름 파일이 라벨 폴더 쪽에만 있던 경우
        if (Object.keys(r.names).length) {
          setIns((o) => {
            if (!o || Object.keys(o.names).length) return o
            applyNames(r.names)
            return { ...o, names: r.names, names_file: r.names_file }
          })
        }
      }).catch((e) => { if (live) setMatchErr((e as Error).message) })
    }, 350)
    return () => { live = false; clearTimeout(t) }
  }, [picked, recursive, labels, labelsDir])
  useEffect(() => {
    if (!task || task.state !== 'running') return
    const t = setInterval(async () => { try { setTask(await api.task(task.id)) } catch { /* ignore */ } }, 600)
    return () => clearInterval(t)
  }, [task])

  const run = async () => {
    if (!ins) return
    let names: Record<number, string> | null = null
    if (namesMode === 'type') {
      const ls = namesText.split('\n').map((s) => s.trim()).filter(Boolean)
      names = Object.fromEntries(ls.map((n, i) => [i, n]))
    } else if (namesMode === 'found') names = ins.names as unknown as Record<number, string>
    setBusy(true)
    try {
      setTask(await api.importStart({ src: ins.path, out, recursive, link_mode: linkMode, labels: labels === 'none' ? 'none' : 'auto', names,
        names_from: namesMode === 'copy' ? namesFrom || null : null, code_from: codeFrom, keep_holes: keepHoles,
        labels_dir: labels === 'dir' ? labelsDir.trim() || null : null }))
    } catch (e) { toast.error((e as Error).message) } finally { setBusy(false) }
  }
  const res = task?.state === 'done' ? (task.result as unknown as ImportResult) : null

  // ---------------------------------------------------------- 1. 폴더 고르기
  if (!picked) {
    return (
      <FolderPicker title="이미지 폴더 가져오기 — 폴더 고르기" start={null} onClose={onClose} onPick={setPicked} pickLabel="이 폴더 선택"
        description="이미지 파일이 든 폴더를 고르면 검수 데이터셋 형식으로 바꿉니다. 원본 폴더는 바꾸지 않습니다 (이미지는 링크). images/ 와 labels/ 가 나란히 든 YOLO 폴더는 그 위 폴더를 고르면 됩니다."
        note={(b) => b.is_dataset && <div className="rounded-md bg-accent-soft/50 p-2 text-[11px] text-muted">이 폴더에는 images/ 가 있습니다. 이미 검수 데이터셋이면 바꾸지 않고 바로 프로젝트를 만들 수 있고, YOLO 학습 폴더(images/ labels/)면 이 폴더를 선택해 변환하세요.</div>} />
    )
  }
  // ---------------------------------------------------------- 라벨 폴더 고르기
  if (pickLabels) {
    return (
      <FolderPicker title="라벨 폴더 고르기" start={labelsDir.trim() || picked} onClose={() => setPickLabels(false)} pickLabel="이 폴더를 라벨 폴더로"
        onPick={(p) => { setLabelsDir(p); setLabels('dir'); setPickLabels(false) }}
        description="이미지와 같은 이름의 YOLO txt(또는 클래스 마스크 PNG)가 든 폴더. 하위 폴더(train/ val/ …)가 이미지 쪽과 같으면 경로로, 아니면 파일 이름으로 짝짓습니다." />
    )
  }

  // ---------------------------------------------------------- 2. 확인·옵션 → 3. 진행
  const hasSplits = !!ins && Object.keys(ins.splits ?? {}).length > 0
  const noLabels = !!ins && (labels === 'dir' ? match?.n_matched === 0 : labels === 'auto' && ins.n_labels_est + ins.n_masks_est === 0)
  return (
    <Dialog open onOpenChange={(o) => { if (!o && task?.state !== 'running') onClose() }} title="이미지 폴더 가져오기 — 변환" width={760}
      description={<span className="font-mono">{picked}</span>}
      footer={<>
        {task?.state === 'running' && <span className="flex items-center gap-2 text-xs text-muted"><Spinner className="size-3.5" />{fmtInt(task.i)}/{fmtInt(task.n)}</span>}
        <div className="ml-auto flex gap-2">
          {!task && <Button variant="ghost" onClick={() => setPicked(null)}><ArrowLeft className="size-3.5" />다른 폴더</Button>}
          {res
            ? <Button variant="primary" onClick={() => onDone(res.out)}>이 데이터셋으로 프로젝트 만들기</Button>
            : <Button variant="primary" onClick={() => void run()} loading={busy || task?.state === 'running'}
              disabled={!ins || !ins.n_images || ins.n_broken >= ins.n_images || (ins.n_broken > 0 && linkMode !== 'symlink') || !out.trim() || (namesMode === 'copy' && !namesFrom) || (labels === 'dir' && (!match || !!matchErr))}>
              <FolderInput className="size-3.5" />변환</Button>}
        </div>
      </>}>
      {insErr && <div className="text-sm text-err">{insErr}</div>}
      {!ins && !insErr && <div className="flex justify-center p-6"><Spinner /></div>}
      {ins && !res && (
        <div className="flex flex-col gap-3 text-xs">
          <div className="grid grid-cols-4 gap-2">
            <Stat label="이미지" v={fmtInt(ins.n_images) + (ins.truncated ? '+' : '')} sub={hasSplits ? splitText(ins.splits) : undefined} />
            <Stat label="폴더" v={fmtInt(ins.n_folders)} />
            {labels === 'dir'
              ? <Stat label="짝지은 라벨" v={match ? fmtInt(match.n_matched) : '…'} sub={match ? `txt ${fmtInt(match.n_txt)} · png ${fmtInt(match.n_png)}` : undefined} />
              : <Stat label={`YOLO 라벨${ins.sampled ? ' (어림)' : ''}`} v={labels === 'none' ? '—' : fmtInt(ins.n_labels_est)} />}
            {labels === 'dir'
              ? <Stat label="라벨 없는 이미지" v={match ? fmtInt(match.n_images_without) : '…'} warn={!!match?.n_images_without} />
              : <Stat label={`마스크 PNG${ins.sampled ? ' (어림)' : ''}`} v={labels === 'none' ? '—' : fmtInt(ins.n_masks_est)} />}
          </div>
          {ins.n_images === 0 && <div className="rounded-md bg-err-soft p-2 text-err">이미지가 없습니다{!recursive && ' — 하위 폴더 포함을 켜 보세요'}</div>}
          {ins.n_broken > 0 && (
            <div className="rounded-md bg-err-soft p-2">
              <div className="font-medium text-err">이미지 {ins.broken_sampled ? '약 ' : ''}{fmtInt(ins.n_broken)}/{fmtInt(ins.n_images)}장은 실제 파일이 없는 깨진 링크입니다</div>
              {ins.broken_example && <div className="truncate font-mono text-[10px] text-muted" title={ins.broken_example.target}>예: {ins.broken_example.image} → {ins.broken_example.target}</div>}
              <div className="text-muted">다른 PC 에서 링크째 복사한 폴더일 수 있습니다. {ins.n_broken >= ins.n_images ? '실제 이미지를 넣은 뒤 다시 하세요.' : '링크 방식이면 그대로 변환되고, 원본을 고치면 살아납니다 (복사·하드링크는 안 됨).'}</div>
            </div>
          )}
          {ins.prefixed && <div className="rounded-md bg-warn/10 p-2 text-muted">하위 폴더끼리 파일 이름이 겹쳐 이름 앞에 폴더 경로를 붙입니다 (예: <span className="font-mono">{ins.examples[0]?.stem}</span>)</div>}
          <Switch checked={recursive} onChange={setRecursive} label="하위 폴더 포함" description={ins.n_folders > 1 ? `${ins.n_folders}개 폴더: ${ins.folders.slice(0, 4).map((f) => `${f.dir} ${f.n}`).join(' · ')}${ins.folders.length > 4 ? ' …' : ''}` : undefined} />

          <Field label="원본 라벨">
            <Segmented value={labels} onChange={setLabels} options={[
              { value: 'auto' as LabelsMode, label: '옆에서 찾기' },
              { value: 'dir' as LabelsMode, label: '라벨 폴더 지정' },
              { value: 'none' as LabelsMode, label: '안 가져옴' },
            ]} />
            {labels === 'auto' && <div className="mt-1 text-[11px] text-muted">이미지마다 같은 이름의 YOLO txt(같은 폴더, 또는 경로의 images → labels)나 클래스 마스크 PNG(masks/, 값 v = 클래스 v-1)를 찾습니다. 상자 라벨은 사각형 폴리곤으로 바꿉니다.</div>}
            {labels === 'dir' && (
              <div className="mt-1 flex flex-col gap-1.5">
                <div className="flex gap-1.5">
                  <Input value={labelsDir} onChange={(e) => setLabelsDir(e.target.value)} placeholder="라벨 폴더 경로 (데이터 폴더 안)" className="font-mono text-xs" />
                  <Button size="sm" variant="ghost" onClick={() => setPickLabels(true)}><FolderSearch className="size-3.5" />고르기</Button>
                </div>
                {ins.suggest_labels_dir && labelsDir === ins.suggest_labels_dir && <div className="text-[11px] text-faint">images/ 옆의 labels/ 를 찾아 미리 넣었습니다</div>}
                {matchErr && <div className="text-[11px] text-err">{matchErr}</div>}
                {labelsDir.trim() && !match && !matchErr && <div className="flex items-center gap-1.5 text-[11px] text-muted"><Spinner className="size-3" />짝짓는 중…</div>}
                {match && <MatchBox m={match} />}
              </div>
            )}
          </Field>

          <Field label="클래스 이름">
            <Segmented value={namesMode} onChange={setNamesMode} options={[
              ...(Object.keys(ins.names).length ? [{ value: 'found' as NamesMode, label: `폴더에서 찾음 (${Object.keys(ins.names).length})` }] : []),
              { value: 'copy' as NamesMode, label: '다른 데이터셋과 같게' },
              { value: 'type' as NamesMode, label: '직접 적기' },
            ]} />
            {namesMode === 'found' && <div className="mt-1 text-[11px] text-muted"><span className="font-mono">{ins.names_file}</span> — {Object.entries(ins.names).slice(0, 12).map(([k, v]) => `${k}:${v}`).join(', ')}{Object.keys(ins.names).length > 12 ? ' …' : ''}</div>}
            {namesMode === 'copy' && (
              <Select value={namesFrom} onChange={(e) => setNamesFrom(e.target.value)} className="mt-1">
                <option value="">데이터셋 고르기…</option>
                {sources.map((s) => <option key={s.path} value={s.path}>{s.rel}</option>)}
              </Select>
            )}
            {namesMode === 'type' && (
              <textarea value={namesText} onChange={(e) => setNamesText(e.target.value)} rows={4} placeholder={'한 줄에 하나, 0번부터\n예: dirt\nscratch'}
                className="mt-1 w-full rounded-md border border-line bg-bg p-2 font-mono text-xs outline-none focus:border-accent" />
            )}
            {namesMode === 'type' && !namesText.trim() && <div className="mt-0.5 text-[11px] text-faint">비우면 라벨에 있는 번호를 그대로 이름으로 씁니다 (나중에 dataset.yaml 에서 고칠 수 있음)</div>}
          </Field>
          <div className="grid grid-cols-2 gap-3">
            <Field label="제품코드 (목록 거르기·나누기·대표 전파 묶음)">
              <Select value={codeFrom} onChange={(e) => setCodeFrom(e.target.value)}>
                <option value="stem">파일 이름에서 찾기 ({fmtInt(ins.n_code_from_stem)}장 찾음)</option>
                <option value="folder">이미지가 든 폴더 이름 ({ins.folder_codes.length}가지)</option>
                <option value="none">없음</option>
              </Select>
            </Field>
            <Field label="이미지 넣는 방식">
              <Select value={linkMode} onChange={(e) => setLinkMode(e.target.value)}>
                <option value="symlink">링크 (디스크를 쓰지 않음, 원본이 있어야 보임)</option>
                <option value="hardlink">하드링크 (같은 디스크, 아니면 복사)</option>
                <option value="copy">복사</option>
              </Select>
            </Field>
          </div>
          <Switch checked={keepHoles} onChange={setKeepHoles} label="구멍 유지 (keep_holes)" description="저장·내보내기 폴리곤이 관통 구멍을 남김 — 구멍 있는 부품이면 켬" />
          <Field label="만들 데이터셋 폴더" hint={<>데이터 폴더 안, 없거나 빈 폴더여야 합니다{hasSplits && ' · train/val 구분은 manifest.csv 의 split 열에 남깁니다'}</>}>
            <Input value={out} onChange={(e) => setOut(e.target.value)} className="font-mono text-xs" />
            {ins.out_hidden_in && out.startsWith(ins.out_hidden_in + '/') && <div className="mt-1 text-[11px] text-warn">데이터셋 <span className="font-mono">{ins.out_hidden_in}</span> 안이라 만든 뒤 원본 목록에 보이지 않습니다 — 설정(톱니바퀴)에서 가져오기 폴더를 데이터셋 밖으로 바꾸세요</div>}
          </Field>
          {noLabels && <div className="rounded-md bg-warn/10 p-2 text-muted">짝지은 라벨이 없습니다 — 빈 라벨로 시작합니다.</div>}
          {task?.state === 'error' && <div className="rounded-md bg-err-soft p-2 text-err">{task.error}</div>}
        </div>
      )}
      {res && (
        <div className="flex flex-col gap-2 text-xs">
          <div className="flex items-center gap-1.5 font-medium text-ok"><CheckCircle2 className="size-4" />변환했습니다</div>
          <div className="font-mono text-[11px] break-all text-muted">{res.out}</div>
          <div className="grid grid-cols-4 gap-2">
            <Stat label="이미지" v={fmtInt(res.n_images)} sub={Object.keys(res.splits ?? {}).length ? splitText(res.splits) : undefined} />
            <Stat label="YOLO 라벨" v={`${fmtInt(res.n_yolo)}${res.n_boxes ? ` (상자 ${fmtInt(res.n_boxes)})` : ''}`} />
            <Stat label="마스크 PNG" v={fmtInt(res.n_mask)} />
            <Stat label="라벨 없음" v={fmtInt(res.n_none)} warn={res.n_none > 0 && res.n_yolo + res.n_mask > 0} />
          </div>
          <div className="text-muted">인스턴스 {fmtInt(res.n_instances)} · 클래스 {Object.keys(res.names).length}개 · 제품코드 있는 이미지 {fmtInt(res.n_code)}
            {res.labels_dir && <> · 라벨 폴더 <span className="font-mono">{res.labels_dir}</span></>}
            {!!res.n_labels_unused && <span className="text-warn"> · 짝 없는 라벨 파일 {fmtInt(res.n_labels_unused)}</span>}
            {res.n_bad_lines > 0 && <span className="text-warn"> · 읽지 못한 라벨 줄 {res.n_bad_lines}</span>}
            {res.missing_names.length > 0 && <span className="text-warn"> · 이름 없는 클래스 {res.missing_names.join(', ')} (번호로 둠)</span>}
          </div>
        </div>
      )}
    </Dialog>
  )
}

const splitText = (sp: Record<string, number>) => Object.entries(sp).map(([k, n]) => `${k} ${fmtInt(n)}`).join(' · ')

/** 라벨 폴더와 짝지은 결과 */
function MatchBox({ m }: { m: ImportLabelsMatch }) {
  const bad = m.n_images_without > 0 || m.n_labels_without > 0 || m.n_ambiguous > 0
  return (
    <div className={cn('rounded-md p-2 text-[11px] leading-relaxed', bad ? 'bg-warn/10' : 'bg-ok/10')}>
      <div className="text-fg">
        라벨 파일 {fmtInt(m.n_files)}개 중 {fmtInt(m.n_matched)}개가 이미지와 짝지어졌습니다
        {m.n_images_without > 0 && <span className="text-warn"> · 라벨 없는 이미지 {fmtInt(m.n_images_without)} (빈 라벨로 시작)</span>}
        {m.n_labels_without > 0 && <span className="text-warn"> · 짝 없는 라벨 {fmtInt(m.n_labels_without)}</span>}
        {m.n_ambiguous > 0 && <span className="text-warn"> · 이름이 겹쳐 파일 이름으로는 못 짝지은 라벨 {fmtInt(m.n_ambiguous)}</span>}
      </div>
      {m.examples.length > 0 && (
        <div className="mt-1 grid grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] gap-x-2 font-mono text-muted">
          {m.examples.map((e) => (
            <div key={e.image} className="contents">
              <span className="truncate">{e.image}</span><span className="text-faint">→</span>
              <span className={cn('truncate', !e.label && 'text-warn')}>{e.label ?? '(없음)'}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

/** 데이터 폴더 안을 돌아다니며 폴더 하나를 고르는 창 */
function FolderPicker({ title, description, start, onClose, onPick, pickLabel, note }: {
  title: string; description: ReactNode; start: string | null; onClose: () => void; onPick: (p: string) => void; pickLabel: string
  note?: (b: BrowseResult) => ReactNode
}) {
  const [br, setBr] = useState<BrowseResult | null>(null)
  const [brErr, setBrErr] = useState<string | null>(null)
  const [pathIn, setPathIn] = useState('')
  const go = (p?: string | null) => {
    setBrErr(null)
    api.browse(p).then((r) => { setBr(r); setPathIn(r.path ?? '') }).catch((e) => setBrErr((e as Error).message))
  }
  useEffect(() => go(start), [start])
  return (
    <Dialog open onOpenChange={(o) => { if (!o) onClose() }} title={title} width={720} description={description}
      footer={<>
        {br?.path && <span className="text-xs text-muted">이 폴더 바로 안 이미지 {fmtInt(br.n_images)}장</span>}
        <div className="ml-auto flex gap-2">
          <Button variant="ghost" onClick={onClose}>닫기</Button>
          <Button variant="primary" disabled={!br?.path} onClick={() => onPick(br!.path!)}>{pickLabel}</Button>
        </div>
      </>}>
      <div className="flex flex-col gap-2">
        <div className="flex gap-2">
          <Button size="sm" variant="ghost" disabled={!br?.path} onClick={() => go(br?.parent ?? null)} title="위 폴더"><ArrowLeft className="size-3.5" /></Button>
          <Input value={pathIn} onChange={(e) => setPathIn(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') go(pathIn.trim() || null) }}
            placeholder="경로를 붙여 넣고 Enter (데이터 폴더 안)" className="font-mono text-xs" />
        </div>
        {brErr && <div className="text-xs text-err">{brErr}</div>}
        {!br && !brErr && <div className="flex justify-center p-6"><Spinner /></div>}
        {br && (
          <div className="flex max-h-[50vh] flex-col overflow-y-auto rounded-md border border-line">
            {br.dirs.length === 0 && <div className="p-4 text-center text-xs text-faint">하위 폴더가 없습니다</div>}
            {br.dirs.map((d) => (
              <div key={d.path} className="group flex items-center gap-2 border-b border-line/60 px-2.5 py-1.5 text-xs last:border-0 hover:bg-hover">
                <button type="button" className="flex min-w-0 flex-1 items-center gap-2 text-left" onClick={() => go(d.path)}>
                  {d.is_dataset ? <Database className="size-4 shrink-0 text-accent" /> : <Folder className="size-4 shrink-0 text-faint" />}
                  <span className={cn('truncate', !br.path && 'font-mono')}>{d.name}</span>
                  {d.is_dataset && <span className="shrink-0 rounded bg-accent-soft px-1 text-[10px] text-accent">images/ 있음</span>}
                </button>
                {d.n_images > 0 && <span className="flex shrink-0 items-center gap-1 font-mono text-[11px] text-muted"><Images className="size-3" />{fmtInt(d.n_images)}</span>}
                {d.n_dirs > 0 && <span className="shrink-0 text-[11px] text-faint">폴더 {d.n_dirs}</span>}
                <Button size="sm" variant="ghost" className="opacity-0 group-hover:opacity-100" onClick={() => onPick(d.path)}>선택</Button>
                <ChevronRight className="size-3.5 shrink-0 text-faint" />
              </div>
            ))}
          </div>
        )}
        {br && note?.(br)}
      </div>
    </Dialog>
  )
}

function Stat({ label, v, sub, warn }: { label: string; v: string; sub?: string; warn?: boolean }) {
  return (
    <div className="rounded-md border border-line p-2">
      <div className="text-[11px] text-muted">{label}</div>
      <div className={cn('mt-0.5 font-mono text-base', warn && 'text-warn')}>{v}</div>
      {sub && <div className="mt-0.5 truncate font-mono text-[10px] text-faint">{sub}</div>}
    </div>
  )
}
