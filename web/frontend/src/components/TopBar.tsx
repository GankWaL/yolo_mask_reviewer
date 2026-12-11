import { CircleHelp, Cpu, ListTodo, Moon, Settings, Sun, UserRound } from 'lucide-react'
import { useEffect, useState } from 'react'
import { cn } from '../lib/utils'
import { useStore, NONE } from '../store'
import { SettingsDialog } from './SettingsDialog'
import { Button, Dialog, Input } from './ui'

export function TopBar() {
  const user = useStore((s) => s.user)
  const theme = useStore((s) => s.theme)
  const toggleTheme = useStore((s) => s.toggleTheme)
  const model = useStore((s) => s.model)
  const jobs = useStore((s) => s.jobs)
  const go = useStore((s) => s.go)
  const setJobsOpen = useStore((s) => s.setJobsOpen)
  const setHelpOpen = useStore((s) => s.setHelpOpen)
  const setAskName = useStore((s) => s.setAskName)
  const [settings, setSettings] = useState(false)
  const act = model?.models?.find((m) => m.id === model.active)
  const mine = (jobs?.jobs ?? []).filter((j) => j.user === user && (j.state === 'running' || j.state === 'queued'))
  const myLeft = mine.reduce((a, j) => a + (j.total - j.done), 0)
  return (
    <header className="flex h-11 shrink-0 items-center gap-3 border-b border-line bg-panel px-3">
      <button type="button" onClick={() => go({ kind: 'home' })} className="flex items-center gap-2 text-[14px] font-semibold">
        <img src="/favicon.svg" className="size-5" />마스크 검수
      </button>
      <span className="text-[11px] text-faint">YOLO-seg 라벨 검수 · 공용 서버</span>
      <div className="ml-auto flex items-center gap-1.5">
        <button type="button" onClick={() => setJobsOpen(true)} title="모델 서버 · 자동 라벨 대기열"
          className={cn('flex h-7 items-center gap-1.5 rounded-md border px-2 text-[11px]',
            !model ? 'border-line text-faint' : !model.ok ? 'border-err/40 text-err' : 'border-line text-muted hover:text-fg')}>
          <Cpu className="size-3.5" />
          {!model ? '모델 확인 중' : !model.ok ? '모델 서버 꺼짐' : act ? act.name : '모델 없음'}
          {model?.ok && act && <span className={cn('size-1.5 rounded-full', act.state === 'loaded' ? 'bg-ok' : 'bg-faint')} />}
        </button>
        <button type="button" onClick={() => setJobsOpen(true)} title="자동 라벨 대기열"
          className={cn('flex h-7 items-center gap-1.5 rounded-md border px-2 text-[11px]', jobs?.queued_images ? 'border-accent/40 bg-accent-soft text-accent' : 'border-line text-muted hover:text-fg')}>
          <ListTodo className="size-3.5" />
          {jobs?.paused ? '대기열 멈춤' : jobs?.queued_images ? `대기열 ${jobs.queued_images.toLocaleString('ko-KR')}장${myLeft ? ` (내 것 ${myLeft.toLocaleString('ko-KR')})` : ''}` : '대기열'}
        </button>
        <Button size="icon-sm" variant="ghost" onClick={() => setHelpOpen(true)} title="도움말 · 단축키 (?)"><CircleHelp className="size-4" /></Button>
        <Button size="icon-sm" variant="ghost" onClick={() => setSettings(true)} title="서버 설정 (데이터 폴더·프로젝트 폴더·모델 서버)"><Settings className="size-4" /></Button>
        <Button size="icon-sm" variant="ghost" onClick={toggleTheme} title="밝게/어둡게">{theme === 'dark' ? <Sun className="size-4" /> : <Moon className="size-4" />}</Button>
        <button type="button" onClick={() => setAskName(true)} className="flex h-7 items-center gap-1.5 rounded-md px-2 text-xs text-muted hover:bg-hover hover:text-fg" title="작업자 이름 바꾸기">
          <UserRound className="size-3.5" />{user || '이름 없음'}
        </button>
      </div>
      {settings && <SettingsDialog onClose={() => setSettings(false)} />}
    </header>
  )
}

export function NameDialog() {
  const ask = useStore((s) => s.askName)
  const user = useStore((s) => s.user)
  const setUser = useStore((s) => s.setUser)
  const setAskName = useStore((s) => s.setAskName)
  const users = useStore((s) => s.info?.users ?? NONE)
  const [v, setV] = useState(user)
  useEffect(() => { if (ask) setV(user) }, [ask, user])
  const ok = () => { if (v.trim()) setUser(v) }
  return (
    <Dialog open={ask} onOpenChange={(o) => { if (!o && user) setAskName(false) }} title="작업자 이름" width={380}
      description="프로젝트 담당·변경 기록·자동 라벨 대기열에 이 이름이 남습니다. 이 브라우저에 기억합니다."
      footer={<Button variant="primary" className="ml-auto" onClick={ok} disabled={!v.trim()}>확인</Button>}>
      <Input value={v} onChange={(e) => setV(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') ok() }} autoFocus placeholder="예: 홍길동" list="mr-users0" maxLength={40} />
      <datalist id="mr-users0">{users.map((u) => <option key={u} value={u} />)}</datalist>
      {users.length > 0 && (
        <div className="mt-2 flex flex-wrap gap-1">
          {users.map((u) => <button key={u} type="button" onClick={() => setV(u)} className="rounded border border-line px-1.5 py-0.5 text-[11px] text-muted hover:text-fg">{u}</button>)}
        </div>
      )}
    </Dialog>
  )
}
