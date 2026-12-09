import { Lock, Minus, Plus } from 'lucide-react'
import { useEffect, useState } from 'react'
import { toast } from 'sonner'
import { api } from '../api'
import { confirmDialog } from './confirm'
import { Button, Dialog, Field, Input, Select, Spinner } from './ui'
import { useStore } from '../store'
import type { SettingsPayload, SettingsValues } from '../types'

type Form = Pick<SettingsValues, 'data_roots' | 'projects_root' | 'import_root' | 'scan_depth' | 'model_url' | 'model' | 'model_timeout_s'>
const KEYS: (keyof Form)[] = ['data_roots', 'projects_root', 'import_root', 'scan_depth', 'model_url', 'model', 'model_timeout_s']

/** 서버 설정: 데이터 폴더·프로젝트 폴더·가져오기 폴더·모델 서버. 저장하면 바로 적용되고 설정 파일에 남는다. */
export function SettingsDialog({ onClose }: { onClose: () => void }) {
  const model = useStore((s) => s.model)
  const [st, setSt] = useState<SettingsPayload | null>(null)
  const [f, setF] = useState<Form | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const load = () => api.settings().then((r) => { setSt(r); setF(pick(r.values)) }).catch((e) => setErr((e as Error).message))
  useEffect(() => { void load() }, [])

  const can = (k: keyof Form) => !!st && st.settings_editable && !st.env_locked.includes(k)
  const changed = st && f ? KEYS.filter((k) => JSON.stringify(f[k]) !== JSON.stringify(st.values[k])) : []
  const set = <K extends keyof Form>(k: K, v: Form[K]) => setF((o) => (o ? { ...o, [k]: v } : o))

  const save = async () => {
    if (!f || !st || !changed.length) return
    if (changed.includes('projects_root') && !(await confirmDialog({
      title: '프로젝트 폴더 바꾸기', confirm: '바꾸기',
      body: <>지금 프로젝트들은 옛 폴더(<span className="font-mono">{st.resolved.projects_root}</span>)에 그대로 남고 목록에서 보이지 않게 됩니다. 계속 쓰려면 서버에서 폴더째 옮기세요.</>,
    }))) return
    setBusy(true)
    try {
      const body = Object.fromEntries(changed.map((k) => [k, k === 'data_roots' ? f.data_roots.map((x) => x.trim()).filter(Boolean) : f[k]]))
      const r = await api.saveSettings(body as Partial<SettingsValues>)
      setSt(r); setF(pick(r.values))
      toast.success('설정을 저장했습니다 — 바로 적용됩니다')
      const s = useStore.getState()
      void s.loadInfo(); void s.loadModel()
      if (changed.includes('projects_root')) s.go({ kind: 'home' })
    } catch (e) { toast.error((e as Error).message) } finally { setBusy(false) }
  }

  const lockNote = (k: keyof Form) => st?.env_locked.includes(k) ? <span className="ml-1 inline-flex items-center gap-0.5 text-[10px] text-warn"><Lock className="size-3" />환경변수로 정해짐</span> : null
  return (
    <Dialog open onOpenChange={(o) => { if (!o) onClose() }} title="서버 설정" width={640}
      description="모든 작업자에게 같이 적용됩니다. 저장하면 바로 적용되고 서버의 설정 파일에 남습니다."
      footer={<>
        {st?.updated?.at && <span className="text-[11px] text-faint">마지막 변경 {st.updated.at.slice(5, 16)} {st.updated.by}</span>}
        <div className="ml-auto flex gap-2">
          <Button variant="ghost" onClick={onClose}>닫기</Button>
          <Button variant="primary" onClick={() => void save()} loading={busy} disabled={!changed.length}>저장{changed.length ? ` (${changed.length})` : ''}</Button>
        </div>
      </>}>
      {err && <div className="text-sm text-err">{err}</div>}
      {!f && !err && <div className="flex justify-center p-6"><Spinner /></div>}
      {st && f && (
        <div className="flex flex-col gap-3.5 text-xs">
          {!st.settings_editable && <div className="flex items-center gap-1.5 rounded-md bg-warn/10 p-2 text-muted"><Lock className="size-3.5 text-warn" />잠겨 있습니다 — 설정 파일의 settings_editable 이 false 입니다. 보기만 됩니다.</div>}
          <Field label="데이터 폴더 (원본 데이터셋을 찾는 곳)" hint="이 안에서만 원본을 고르고, 이미지 폴더를 가져오고, 내보낼 수 있습니다. 서버 기준 경로입니다.">
            <div className="flex flex-col gap-1">
              {lockNote('data_roots')}
              {f.data_roots.map((r, i) => (
                <div key={i} className="flex gap-1">
                  <Input value={r} disabled={!can('data_roots')} onChange={(e) => set('data_roots', f.data_roots.map((x, j) => (j === i ? e.target.value : x)))} className="font-mono text-xs" />
                  <Button size="icon-sm" variant="ghost" disabled={!can('data_roots') || f.data_roots.length < 2} onClick={() => set('data_roots', f.data_roots.filter((_, j) => j !== i))} title="빼기"><Minus className="size-3.5" /></Button>
                </div>
              ))}
              {can('data_roots') && <Button size="sm" variant="ghost" className="self-start" onClick={() => set('data_roots', [...f.data_roots, ''])}><Plus className="size-3.5" />폴더 더하기</Button>}
            </div>
          </Field>
          <Field label="프로젝트 폴더 (작업자 프로젝트를 두는 곳)" hint={<>지금 <span className="font-mono">{st.resolved.projects_root}</span> · 없으면 만듭니다 · 데이터 폴더 밖이어야 합니다{lockNote('projects_root')}</>}>
            <Input value={f.projects_root} disabled={!can('projects_root')} onChange={(e) => set('projects_root', e.target.value)} className="font-mono text-xs" />
          </Field>
          <div className="grid grid-cols-[1fr_auto] gap-3">
            <Field label="가져오기 폴더 (이미지 폴더를 변환해 둘 곳)" hint={<>비우면 첫 데이터 폴더 — 지금 <span className="font-mono">{st.resolved.import_root}</span></>}>
              <Input value={f.import_root} disabled={!can('import_root')} onChange={(e) => set('import_root', e.target.value)} placeholder="(첫 데이터 폴더)" className="font-mono text-xs" />
            </Field>
            <Field label="찾는 깊이">
              <Select value={f.scan_depth} disabled={!can('scan_depth')} onChange={(e) => set('scan_depth', Number(e.target.value))}>
                {[1, 2, 3, 4, 5, 6].map((n) => <option key={n} value={n}>{n}단계</option>)}
              </Select>
            </Field>
          </div>
          <div className="grid grid-cols-[1fr_auto] gap-3">
            <Field label="모델 서버 주소 (SAM·자동 라벨)" hint={<>비우면 모델 기능을 끕니다{lockNote('model_url')}</>}>
              <Input value={f.model_url} disabled={!can('model_url')} onChange={(e) => set('model_url', e.target.value)} placeholder="http://127.0.0.1:8782" className="font-mono text-xs" />
            </Field>
            <Field label="응답 대기 (초)">
              <Input type="number" min={5} max={1800} value={f.model_timeout_s} disabled={!can('model_timeout_s')} onChange={(e) => set('model_timeout_s', Number(e.target.value) || 120)} className="w-24" />
            </Field>
          </div>
          <Field label="공용 모델" hint={<>모든 작업자·자동 라벨이 이 모델 하나를 같이 씁니다. 자동 = 모델 서버에 이미 올라간 것 (GPU 메모리를 더 쓰지 않음){lockNote('model')}</>}>
            <Select value={f.model} disabled={!can('model')} onChange={(e) => set('model', e.target.value)}>
              <option value="auto">자동</option>
              {(model?.models ?? []).map((m) => <option key={m.id} value={m.id} disabled={!m.available}>{m.name}{m.available ? '' : ' (못 씀)'}</option>)}
              {f.model !== 'auto' && !(model?.models ?? []).some((m) => m.id === f.model) && <option value={f.model}>{f.model}</option>}
            </Select>
          </Field>
          <div className="rounded-md bg-hover p-2.5 text-[11px] leading-relaxed text-muted">
            <div>바꾸려면 다시 켜야 하는 것: 서버 주소 <span className="font-mono">{st.values.listen_host}:{st.values.listen_port}</span> · 캐시 <span className="font-mono">{st.resolved.cache_dir}</span></div>
            <div>설정 파일 <span className="font-mono">{st.config_path}</span>{st.env_locked.length > 0 && <> · 환경변수로 정해진 값: {st.env_locked.join(', ')}</>}</div>
          </div>
        </div>
      )}
    </Dialog>
  )
}

function pick(v: SettingsValues): Form {
  return { data_roots: [...v.data_roots], projects_root: v.projects_root, import_root: v.import_root ?? '', scan_depth: v.scan_depth,
    model_url: v.model_url, model: v.model, model_timeout_s: v.model_timeout_s }
}
