import * as RD from '@radix-ui/react-dialog'
import { Loader2, X } from 'lucide-react'
import { forwardRef, type ButtonHTMLAttributes, type InputHTMLAttributes, type ReactNode, type SelectHTMLAttributes } from 'react'
import { cn } from '../lib/utils'

type Variant = 'default' | 'primary' | 'ghost' | 'danger' | 'subtle'
type Size = 'sm' | 'md' | 'icon' | 'icon-sm'

const variants: Record<Variant, string> = {
  default: 'bg-elev border border-line hover:bg-hover hover:border-line-strong text-fg',
  primary: 'bg-accent text-accent-fg border border-transparent hover:brightness-110 shadow-sm',
  ghost: 'text-muted hover:text-fg hover:bg-hover border border-transparent',
  danger: 'bg-err text-white border border-transparent hover:brightness-110',
  subtle: 'bg-accent-soft text-accent border border-transparent hover:brightness-105',
}
const sizes: Record<Size, string> = {
  sm: 'h-7 px-2.5 text-xs gap-1.5',
  md: 'h-8 px-3 text-[13px] gap-2',
  icon: 'h-8 w-8 justify-center',
  'icon-sm': 'h-6 w-6 justify-center',
}

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant
  size?: Size
  loading?: boolean
}

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(function Button(
  { variant = 'default', size = 'md', loading, className, children, disabled, ...rest }, ref,
) {
  return (
    <button
      ref={ref}
      disabled={disabled || loading}
      className={cn(
        'inline-flex shrink-0 items-center rounded-md font-medium whitespace-nowrap transition-[background,border,filter,color] duration-100 select-none',
        'focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent',
        'disabled:pointer-events-none disabled:opacity-45',
        variants[variant], sizes[size], className,
      )}
      {...rest}
    >
      {loading && <Loader2 className="size-3.5 animate-spin" />}
      {children}
    </button>
  )
})

const fieldBase =
  'h-8 w-full rounded-md border border-line bg-panel px-2.5 text-[13px] text-fg placeholder:text-faint ' +
  'transition-colors hover:border-line-strong focus:border-accent focus:outline-none focus:ring-2 focus:ring-accent/20 disabled:opacity-50'

export const Input = forwardRef<HTMLInputElement, InputHTMLAttributes<HTMLInputElement>>(function Input(
  { className, ...rest }, ref,
) {
  return <input ref={ref} className={cn(fieldBase, className)} {...rest} />
})

export function Select({ className, children, ...rest }: SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <select className={cn(fieldBase, 'cursor-pointer pr-7 appearance-none bg-no-repeat', className)}
      style={{
        backgroundImage:
          "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%238a94a6' stroke-width='2.5'%3E%3Cpath d='m6 9 6 6 6-6'/%3E%3C/svg%3E\")",
        backgroundPosition: 'right 8px center',
      }}
      {...rest}>
      {children}
    </select>
  )
}

export function Field({ label, hint, children, className }: { label: string; hint?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <label className={cn('flex flex-col gap-1.5', className)}>
      <span className="text-xs font-medium text-muted">{label}</span>
      {children}
      {hint && <span className="text-[11px] leading-snug text-faint">{hint}</span>}
    </label>
  )
}

export function Switch({ checked, onChange, label, description }: {
  checked: boolean; onChange: (v: boolean) => void; label: string; description?: string
}) {
  return (
    <button type="button" role="switch" aria-checked={checked} onClick={() => onChange(!checked)}
      className="flex items-start gap-3 rounded-md text-left focus-visible:outline-2 focus-visible:outline-accent">
      <span className={cn('relative mt-0.5 h-[18px] w-8 shrink-0 rounded-full transition-colors', checked ? 'bg-accent' : 'bg-line-strong')}>
        <span className={cn('absolute top-0.5 size-3.5 rounded-full bg-white shadow transition-transform', checked ? 'translate-x-[16px]' : 'translate-x-0.5')} />
      </span>
      <span className="flex flex-col">
        <span className="text-[13px] font-medium">{label}</span>
        {description && <span className="text-[11px] text-faint">{description}</span>}
      </span>
    </button>
  )
}

export function Badge({ children, tone = 'neutral', className }: { children: ReactNode; tone?: 'neutral' | 'accent' | 'ok' | 'warn' | 'err'; className?: string }) {
  const tones = {
    neutral: 'bg-hover text-muted',
    accent: 'bg-accent-soft text-accent',
    ok: 'bg-ok/12 text-ok',
    warn: 'bg-warn/14 text-warn',
    err: 'bg-err/12 text-err',
  }
  return <span className={cn('inline-flex items-center gap-1 rounded px-1.5 py-px text-[11px] font-medium', tones[tone], className)}>{children}</span>
}

export function Kbd({ children }: { children: ReactNode }) {
  return <kbd className="rounded border border-line bg-hover px-1 font-mono text-[10px] text-muted">{children}</kbd>
}

export function Dialog({ open, onOpenChange, title, description, children, footer, width = 560 }: {
  open: boolean; onOpenChange: (o: boolean) => void; title: ReactNode; description?: ReactNode
  children: ReactNode; footer?: ReactNode; width?: number
}) {
  return (
    <RD.Root open={open} onOpenChange={onOpenChange}>
      <RD.Portal>
        <RD.Overlay className="fixed inset-0 z-40 bg-black/45 backdrop-blur-[2px] data-[state=open]:animate-[fade_.12s_ease-out]" />
        <RD.Content
          style={{ width: `min(${width}px, calc(100vw - 32px))` }}
          className="fixed top-1/2 left-1/2 z-50 flex max-h-[calc(100vh-48px)] -translate-x-1/2 -translate-y-1/2 flex-col rounded-xl border border-line bg-panel shadow-2xl outline-none"
        >
          <div className="flex items-start justify-between gap-4 border-b border-line px-5 py-4">
            <div>
              <RD.Title className="text-[15px] font-semibold">{title}</RD.Title>
              {description ? <RD.Description className="mt-1 text-xs text-muted">{description}</RD.Description> : <RD.Description className="sr-only">dialog</RD.Description>}
            </div>
            <RD.Close asChild>
              <Button variant="ghost" size="icon-sm" aria-label="닫기"><X className="size-4" /></Button>
            </RD.Close>
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4">{children}</div>
          {footer && <div className="flex items-center gap-2 border-t border-line px-5 py-3">{footer}</div>}
        </RD.Content>
      </RD.Portal>
    </RD.Root>
  )
}

export function Spinner({ className }: { className?: string }) {
  return <Loader2 className={cn('size-4 animate-spin text-muted', className)} />
}

export function Chip({ on, onClick, children, color, count, title, className }: {
  on: boolean; onClick: () => void; children: ReactNode; color?: string; count?: number | null; title?: string; className?: string
}) {
  return (
    <button type="button" onClick={onClick} title={title}
      className={cn('inline-flex h-6 items-center gap-1.5 rounded-md border px-2 text-[11px] whitespace-nowrap transition-colors',
        on ? 'border-transparent bg-accent-soft font-medium text-accent' : 'border-line text-muted hover:border-line-strong hover:text-fg', className)}>
      {color && <span className="size-2 shrink-0 rounded-full" style={{ background: color }} />}
      {children}
      {count != null && <span className={cn('font-mono text-[10px]', on ? 'text-accent/80' : 'text-faint')}>{count.toLocaleString('ko-KR')}</span>}
    </button>
  )
}

export function Segmented<T extends string>({ value, onChange, options, size = 'sm' }: {
  value: T; onChange: (v: T) => void; options: { value: T; label: ReactNode; title?: string }[]; size?: 'sm' | 'md'
}) {
  return (
    <div className="inline-flex rounded-md border border-line bg-bg p-0.5">
      {options.map((o) => (
        <button key={o.value} type="button" title={o.title} onClick={() => onChange(o.value)}
          className={cn('inline-flex items-center gap-1.5 rounded px-2.5 whitespace-nowrap transition-colors', size === 'sm' ? 'h-6 text-[11px]' : 'h-7 text-xs',
            value === o.value ? 'bg-panel font-medium text-fg shadow-sm' : 'text-muted hover:text-fg')}>
          {o.label}
        </button>
      ))}
    </div>
  )
}

/** 세트 진행 막대: 확정(초록) · 보류(노랑) · 삭제(회색) · 미검수(빈칸) */
export function ProgressBar({ done, hold, deleted, total, className }: { done: number; hold: number; deleted: number; total: number; className?: string }) {
  const pct = (n: number) => `${total ? (n / total) * 100 : 0}%`
  return (
    <div className={cn('flex h-1.5 overflow-hidden rounded-full bg-line', className)}>
      <div className="bg-ok" style={{ width: pct(done) }} />
      <div className="bg-warn" style={{ width: pct(hold) }} />
      <div className="bg-faint" style={{ width: pct(deleted) }} />
    </div>
  )
}

export function Empty({ icon, title, children }: { icon?: ReactNode; title: ReactNode; children?: ReactNode }) {
  return (
    <div className="flex flex-1 flex-col items-center justify-center gap-2 p-10 text-center">
      {icon && <div className="mb-1 text-faint">{icon}</div>}
      <div className="text-sm font-medium">{title}</div>
      {children && <div className="max-w-md text-xs leading-relaxed text-muted">{children}</div>}
    </div>
  )
}
