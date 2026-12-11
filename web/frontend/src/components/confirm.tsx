import { useEffect, type ReactNode } from 'react'
import { create } from 'zustand'
import { Button, Dialog } from './ui'

interface Req { title: ReactNode; body?: ReactNode; confirm?: string; danger?: boolean; resolve: (v: boolean) => void }
const useConfirm = create<{ req: Req | null; set: (r: Req | null) => void }>((set) => ({ req: null, set: (req) => set({ req }) }))

/** 확인 창. Enter = 확인, Esc = 취소. */
export function confirmDialog(o: Omit<Req, 'resolve'>): Promise<boolean> {
  return new Promise((resolve) => useConfirm.getState().set({ ...o, resolve }))
}

export function ConfirmHost() {
  const req = useConfirm((s) => s.req)
  const set = useConfirm((s) => s.set)
  const close = (v: boolean) => { req?.resolve(v); set(null) }
  useEffect(() => {
    if (!req) return
    const h = (e: KeyboardEvent) => {
      if (e.key === 'Enter') { e.preventDefault(); e.stopPropagation(); close(true) }
    }
    window.addEventListener('keydown', h, true)
    return () => window.removeEventListener('keydown', h, true)
  })
  return (
    <Dialog open={!!req} onOpenChange={(o) => { if (!o) close(false) }} title={req?.title ?? ''} width={440}
      footer={<>
        <span className="text-[11px] text-faint">Enter 확인 · Esc 취소</span>
        <div className="ml-auto flex gap-2">
          <Button variant="ghost" onClick={() => close(false)}>취소</Button>
          <Button variant={req?.danger ? 'danger' : 'primary'} onClick={() => close(true)} autoFocus>{req?.confirm ?? '확인'}</Button>
        </div>
      </>}>
      <div className="text-[13px] leading-relaxed text-muted">{req?.body}</div>
    </Dialog>
  )
}
