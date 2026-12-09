import { useEffect } from 'react'
import { Toaster } from 'sonner'
import { ConfirmHost } from './components/confirm'
import { HelpDialog } from './components/HelpDialog'
import { NameDialog, TopBar } from './components/TopBar'
import { Workspace } from './editor/Workspace'
import { Home } from './home/Home'
import { JobsPanel } from './jobs/JobsPanel'
import { dialogOpen, isTyping } from './lib/utils'
import { useStore } from './store'

export default function App() {
  const route = useStore((s) => s.route)
  const theme = useStore((s) => s.theme)

  useEffect(() => {
    const st = useStore.getState()
    void st.loadInfo()
    void st.loadModel()
    void st.loadJobs()
    const onHash = () => useStore.getState().syncRoute()
    window.addEventListener('popstate', onHash)
    window.addEventListener('hashchange', onHash)
    // 대기열·모델 상태 (위 막대에 보임). 숨은 탭에서는 쉼
    const t = setInterval(() => {
      if (document.visibilityState !== 'visible') return
      void useStore.getState().loadJobs()
      void useStore.getState().loadModel()
    }, 5000)
    const key = (e: KeyboardEvent) => {
      if (isTyping(e) || dialogOpen()) return
      if (e.key === '?' || (e.code === 'Slash' && e.shiftKey)) { e.preventDefault(); useStore.getState().setHelpOpen(true) }
    }
    window.addEventListener('keydown', key)
    return () => { window.removeEventListener('popstate', onHash); window.removeEventListener('hashchange', onHash); clearInterval(t); window.removeEventListener('keydown', key) }
  }, [])

  return (
    <div className="flex h-full flex-col">
      <TopBar />
      {route.kind === 'project' ? <Workspace key={route.pid} pid={route.pid} /> : <Home />}
      <JobsPanel />
      <HelpDialog />
      <NameDialog />
      <ConfirmHost />
      <Toaster theme={theme} position="bottom-right" richColors closeButton duration={3500} />
    </div>
  )
}
