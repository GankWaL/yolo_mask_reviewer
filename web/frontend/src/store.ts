import { create } from 'zustand'
import { api, setApiUser } from './api'
import { lsSet, lsStr } from './lib/utils'
import type { Info, JobsOverview, MissingImages, ModelStatus, ProjectMeta, Row, Status, Summary } from './types'

// PyQt 검수 도구와 같은 클래스 색 (클래스 번호 % 10)
const PALETTE = ['#eb4040', '#fac828', '#3cc8eb', '#dc50dc', '#5082ff', '#46d264', '#ff8c00', '#aa6eff', '#00beaa', '#c8c8c8']
export const classColor = (cls: number) => PALETTE[((cls % PALETTE.length) + PALETTE.length) % PALETTE.length]

/** 셀렉터가 빈 배열을 돌려줄 때 쓰는 고정 값 (zustand v5: 매번 새 배열이면 무한 갱신) */
export const NONE: string[] = []

export const ROW_KEYS = ['stem', 'status', 'src', 'ex', 'code', 'ocode', 'asrc', 'score', 'diff', 'note', 'flags', 'split', 'upd', 'by'] as const
export function toRow(a: unknown[], keys: readonly string[] = ROW_KEYS): Row {
  const o: Record<string, unknown> = {}
  keys.forEach((k, i) => { o[k] = a[i] })
  return o as unknown as Row
}

export const STATUS_LABEL: Record<Status, string> = { pending: '미검수', ok: '확정', reject: '제외', discuss: '경계' }
export const STATUSES: Status[] = ['pending', 'ok', 'reject', 'discuss']
export const STATUS_HINT: Record<Status, string> = {
  pending: '아직 판정하지 않음', ok: '라벨 확정 (학습에 씀)', reject: '학습에서 제외', discuss: '클래스 분류가 애매함 — 나중에 여럿이 같이 보고 정함',
}
/** 목록 점·칩 색 */
export const STATUS_DOT: Record<Status, string> = { pending: 'border border-faint', ok: 'bg-ok', reject: 'bg-err', discuss: 'bg-warn' }
export const SRC_LABEL: Record<string, string> = { r: '편집본', a: '자동', o: '원본' }

export type SortKey = 'order' | 'code' | 'updated' | 'diff' | 'score'
export interface Filters {
  q: string
  status: Status | 'all'
  src: 'all' | 'r' | 'a' | 'o'
  ex: 'all' | 'yes' | 'no'
  code: string
  mine: boolean
  sort: SortKey
}
export const DEFAULT_FILTERS: Filters = { q: '', status: 'all', src: 'all', ex: 'all', code: '', mine: false, sort: 'order' }

export type Route = { kind: 'home' } | { kind: 'project'; pid: string; stem: string | null }

function parseHash(): Route {
  const h = decodeURIComponent(location.hash.replace(/^#\/?/, ''))
  const m = h.match(/^p\/([^/]+)(?:\/(.+))?$/)
  if (m) return { kind: 'project', pid: m[1], stem: m[2] ?? null }
  return { kind: 'home' }
}

interface State {
  user: string
  askName: boolean
  theme: 'dark' | 'light'
  route: Route
  info: Info | null
  model: ModelStatus | null
  jobs: JobsOverview | null
  jobsOpen: boolean
  helpOpen: boolean

  // 열린 프로젝트
  pid: string | null
  meta: ProjectMeta | null
  names: Record<number, string>
  keepHoles: boolean
  order: string[]                       // 프로젝트 순서
  rows: Map<string, Row>
  rowsTick: number
  version: number
  viewers: Record<string, string | null>
  busy: Set<string>
  summary: Summary | null
  missing: MissingImages | null         // 원본 파일이 없는 이미지 (깨진 링크)
  imgRev: number                        // 깨진 이미지가 살아났을 때 올림 → 실패했던 썸네일을 다시 받게
  filters: Filters
  selected: Set<string>
  anchor: string | null
  current: string | null

  setUser: (u: string) => void
  setAskName: (v: boolean) => void
  toggleTheme: () => void
  go: (r: Route, replace?: boolean) => void
  syncRoute: () => void
  loadInfo: () => Promise<void>
  loadModel: (force?: boolean) => Promise<void>
  loadJobs: () => Promise<void>
  setJobsOpen: (v: boolean) => void
  setHelpOpen: (v: boolean) => void

  openProject: (pid: string) => Promise<void>
  closeProject: () => void
  mergeRows: (rows: unknown[][], reset?: boolean) => void
  setFilters: (f: Partial<Filters>) => void
  setSelected: (s: Set<string>, anchor?: string | null) => void
  setCurrent: (stem: string | null) => void
}

const initialUser = lsStr('mr.user', '')
setApiUser(initialUser)

export const useStore = create<State>((set, get) => ({
  user: initialUser,
  askName: !initialUser,
  theme: document.documentElement.classList.contains('dark') ? 'dark' : 'light',
  route: parseHash(),
  info: null,
  model: null,
  jobs: null,
  jobsOpen: false,
  helpOpen: false,

  pid: null,
  meta: null,
  names: {},
  keepHoles: true,
  order: [],
  rows: new Map(),
  rowsTick: 0,
  version: 0,
  viewers: {},
  busy: new Set(),
  summary: null,
  missing: null,
  imgRev: 0,
  filters: DEFAULT_FILTERS,
  selected: new Set(),
  anchor: null,
  current: null,

  setUser: (u) => {
    const v = u.trim().slice(0, 40)
    lsSet('mr.user', v)
    setApiUser(v)
    set({ user: v, askName: !v })
  },
  setAskName: (v) => set({ askName: v }),
  toggleTheme: () => {
    const t = get().theme === 'dark' ? 'light' : 'dark'
    document.documentElement.classList.toggle('dark', t === 'dark')
    lsSet('mr.theme', t)
    set({ theme: t })
  },
  go: (r, replace = false) => {
    const h = r.kind === 'home' ? '#/' : `#/p/${encodeURIComponent(r.pid)}${r.stem ? `/${encodeURIComponent(r.stem)}` : ''}`
    if (location.hash !== h) {
      if (replace) history.replaceState(null, '', h)
      else history.pushState(null, '', h)
    }
    set({ route: r })
  },
  syncRoute: () => set({ route: parseHash() }),
  loadInfo: async () => {
    try { set({ info: await api.info() }) } catch { /* 화면에 연결 오류로 보임 */ }
  },
  loadModel: async (force = false) => {
    try { set({ model: await api.model(force) }) } catch { set({ model: null }) }
  },
  loadJobs: async () => {
    try { set({ jobs: await api.jobs() }) } catch { /* ignore */ }
  },
  setJobsOpen: (v) => set({ jobsOpen: v }),
  setHelpOpen: (v) => set({ helpOpen: v }),

  openProject: async (pid) => {
    const p = await api.project(pid)
    const rows = new Map<string, Row>()
    const order: string[] = []
    for (const a of p.rows) {
      const r = toRow(a, p.keys)
      rows.set(r.stem, r)
      order.push(r.stem)
    }
    const saved = (() => { try { return JSON.parse(localStorage.getItem(`mr.filters.${pid}`) || 'null') as Filters | null } catch { return null } })()
    set({
      pid, meta: p.meta, names: Object.fromEntries(Object.entries(p.names).map(([k, v]) => [Number(k), v])), keepHoles: p.keep_holes,
      order, rows, rowsTick: get().rowsTick + 1, version: p.version, viewers: p.viewers, busy: new Set(), summary: p.summary,
      missing: p.missing_images?.n ? p.missing_images : null,
      imgRev: (get().missing?.n ?? 0) !== (p.missing_images?.n ?? 0) ? get().imgRev + 1 : get().imgRev,
      filters: { ...DEFAULT_FILTERS, ...(saved ?? {}) }, selected: new Set(), anchor: null,
    })
  },
  closeProject: () => set({ pid: null, meta: null, order: [], rows: new Map(), selected: new Set(), current: null, summary: null, missing: null }),
  mergeRows: (list, reset = false) => {
    if (!list.length && !reset) return
    const rows = reset ? new Map<string, Row>() : new Map(get().rows)
    const order = reset ? [] as string[] : get().order
    for (const a of list) {
      const r = toRow(a)
      if (reset) order.push(r.stem)
      rows.set(r.stem, r)
    }
    set({ rows, order: reset ? order : get().order, rowsTick: get().rowsTick + 1 })
  },
  setFilters: (f) => {
    const nf = { ...get().filters, ...f }
    const pid = get().pid
    if (pid) lsSet(`mr.filters.${pid}`, JSON.stringify(nf))
    set({ filters: nf })
  },
  setSelected: (s, anchor) => set({ selected: s, anchor: anchor === undefined ? get().anchor : anchor }),
  setCurrent: (stem) => set({ current: stem }),
}))

export function requireUser(): string | null {
  const u = useStore.getState().user.trim()
  if (!u) {
    useStore.getState().setAskName(true)
    return null
  }
  return u
}

/** 필터·정렬을 적용한 목록 (편집기의 앞뒤 이동도 이 순서) */
export function visibleStems(s: Pick<State, 'order' | 'rows' | 'filters' | 'user'>): string[] {
  const f = s.filters
  const q = f.q.trim().toLowerCase()
  const out: string[] = []
  for (const stem of s.order) {
    const r = s.rows.get(stem)
    if (!r) continue
    if (f.status !== 'all' && r.status !== f.status) continue
    if (f.src !== 'all' && r.src !== f.src) continue
    if (f.ex === 'yes' && !r.ex) continue
    if (f.ex === 'no' && r.ex) continue
    if (f.code && r.code !== f.code) continue
    if (f.mine && r.by !== s.user && r.by !== `자동(${s.user})`) continue
    if (q && !stem.toLowerCase().includes(q) && !r.code.toLowerCase().includes(q) && !(r.note || '').toLowerCase().includes(q)) continue
    out.push(stem)
  }
  if (f.sort !== 'order') {
    const g = (st: string) => s.rows.get(st)!
    const cmp: Record<Exclude<SortKey, 'order'>, (a: string, b: string) => number> = {
      code: (a, b) => g(a).code.localeCompare(g(b).code) || a.localeCompare(b),
      updated: (a, b) => (g(b).upd || '').localeCompare(g(a).upd || ''),
      diff: (a, b) => (g(b).diff ?? -1) - (g(a).diff ?? -1),
      score: (a, b) => (g(a).score ?? 2) - (g(b).score ?? 2),
    }
    out.sort(cmp[f.sort])
  }
  return out
}
