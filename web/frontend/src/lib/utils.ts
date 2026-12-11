import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export const fmtInt = (n: number | null | undefined) => (n ?? 0).toLocaleString('ko-KR')

export function fmtEta(s: number | null | undefined) {
  if (s == null || !Number.isFinite(s)) return '계산 중'
  if (s < 60) return `${Math.max(1, Math.round(s))}초`
  const m = Math.round(s / 60)
  if (m < 60) return `${m}분`
  return `${Math.floor(m / 60)}시간 ${m % 60}분`
}

/** '2026-12-08 16:41:01' → '방금' / '5분 전' / '12-08 16:41' */
export function fmtAgo(t: string | null | undefined) {
  if (!t) return ''
  const d = new Date(t.replace(' ', 'T'))
  const s = (Date.now() - d.getTime()) / 1000
  if (!Number.isFinite(s)) return t
  if (s < 60) return '방금'
  if (s < 3600) return `${Math.floor(s / 60)}분 전`
  if (s < 86400) return `${Math.floor(s / 3600)}시간 전`
  return t.slice(5, 16)
}

export async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text)
    return true
  } catch {
    // http(비보안 컨텍스트)에서는 clipboard API 가 막혀 있어 textarea 로 대신한다
    const ta = document.createElement('textarea')
    ta.value = text
    ta.style.position = 'fixed'
    ta.style.opacity = '0'
    document.body.appendChild(ta)
    ta.select()
    const ok = document.execCommand('copy')
    ta.remove()
    return ok
  }
}

/** 입력창에 글을 쓰는 중이면 단축키를 무시한다 */
export function isTyping(e: KeyboardEvent): boolean {
  const t = e.target as HTMLElement | null
  if (!t) return false
  const tag = t.tagName
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || t.isContentEditable
}

/** 대화상자가 열려 있으면 화면 단축키를 쓰지 않는다 */
export function dialogOpen(): boolean {
  return !!document.querySelector('[role="dialog"][data-state="open"]')
}

export const lsNum = (k: string, d: number) => {
  try {
    const v = localStorage.getItem(k)
    const n = Number(v)
    return v != null && Number.isFinite(n) ? n : d
  } catch { return d }
}
export const lsStr = (k: string, d: string) => { try { return localStorage.getItem(k) ?? d } catch { return d } }
export const lsSet = (k: string, v: number | string | boolean) => { try { localStorage.setItem(k, String(v)) } catch { /* ignore */ } }

export const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v))

/** stem 이 길어 앞쪽이 같은 경우가 많다 — 화면에는 뒤쪽을 보여 준다 */
export function stemTail(stem: string, n = 34) {
  return stem.length <= n ? stem : '…' + stem.slice(-n)
}
