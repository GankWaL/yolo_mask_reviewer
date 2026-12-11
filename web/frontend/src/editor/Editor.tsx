import {
  Brush, ChevronLeft, ChevronRight, Cpu, Eraser, Eye, EyeOff, Maximize, MousePointer2, Pentagon, Redo2, Scissors, Sparkles, Spline,
  Sun, Undo2, Users, Wand2,
} from 'lucide-react'
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import { ApiError, api, type SaveBody } from '../api'
import { confirmDialog } from '../components/confirm'
import { Kbd, Spinner } from '../components/ui'
import { clamp, cn, dialogOpen, isTyping, lsNum, lsSet, lsStr } from '../lib/utils'
import { classColor, toRow, useStore, visibleStems } from '../store'
import type { InstRow, ItemPayload, SamCand, Status } from '../types'
import { Inspector } from './Inspector'
import {
  applyRegion, areaOf, boxOf, centerDistance, fillHoles, fitInst, fromRegion, fromRow, hitTest, isEmpty, newInst, overlay, polygonRegion,
  regionCanvas, regionFromRle, snapshot, strokeSeg, toSave, unionInst, wandRegion, type Box, type Inst, type Region,
} from './model'
import { registerEditor } from './nav'

export type Tool = 'select' | 'brush' | 'eraser' | 'polygon' | 'wand' | 'sam' | 'vertex' | 'cut'
const TOOLS: { k: Tool; label: string; key: string; icon: typeof Brush }[] = [
  { k: 'select', label: '선택', key: 'V', icon: MousePointer2 },
  { k: 'brush', label: '브러시', key: 'B', icon: Brush },
  { k: 'eraser', label: '지우개', key: 'E', icon: Eraser },
  { k: 'polygon', label: '폴리곤', key: 'P', icon: Pentagon },
  { k: 'wand', label: '완드', key: 'M', icon: Wand2 },
  { k: 'sam', label: 'SAM', key: 'S', icon: Sparkles },
  { k: 'vertex', label: '꼭짓점', key: 'T', icon: Spline },
  { k: 'cut', label: '자르기', key: 'K', icon: Scissors },
]
const HINT: Record<Tool, string> = {
  select: '클릭: 인스턴스 선택 · 빈 곳 드래그: 화면 이동 · Tab: 다음 인스턴스 · Del: 삭제',
  brush: '왼쪽: 칠하기 · 오른쪽: 지우기 · [ ] 또는 Ctrl+휠: 크기 · 선택이 없으면 새 인스턴스',
  eraser: '드래그: 지우기 (선택이 없으면 모든 인스턴스에서)',
  polygon: '클릭: 점 · Enter/더블클릭/첫 점: 채우기 · Ctrl+Enter 또는 오른쪽 클릭: 빼기 · Backspace: 점 취소 · Esc: 취소',
  wand: '왼쪽: 비슷한 밝기 영역 더하기 · 오른쪽: 빼기',
  sam: '왼쪽: 포함 점 · 오른쪽: 제외 점 · 드래그: 상자 → Enter 더하기 · Ctrl+Enter 빼기 · Shift+Enter 교체 · Alt+Enter 새 인스턴스 · Tab 다른 후보 · Esc 취소',
  vertex: '꼭짓점 드래그: 옮기기 · 변 클릭: 꼭짓점 추가 · 오른쪽 클릭: 꼭짓점 삭제 (구멍은 그대로 유지)',
  cut: '선을 찍고 Enter/더블클릭 → 선택한 인스턴스를 둘로 · Backspace: 점 취소 · Esc: 취소',
}
const BRIGHT_GAIN = 2.4

interface SamSession {
  pts: [number, number][]
  lbl: number[]
  box: Box | null
  cands: Region[]
  info: SamCand[]
  pick: number
  busy: boolean
  ms: number | null
  model: string | null
  canvas: HTMLCanvasElement | null
}

type Pre = { stem: string; at: number; payload: ItemPayload | null; bmp: ImageBitmap | null; p: Promise<void> }

async function loadBitmap(url: string): Promise<ImageBitmap> {
  const r = await fetch(url)
  if (!r.ok) {
    let msg = `${r.status}`
    try { msg = (await r.json()).detail ?? msg } catch { /* ignore */ }
    throw new Error(msg)
  }
  return createImageBitmap(await r.blob())
}

export function Editor({ pid }: { pid: string }) {
  const stem = useStore((s) => (s.route.kind === 'project' ? s.route.stem : null))
  const names = useStore((s) => s.names)
  const go = useStore((s) => s.go)
  const viewersAll = useStore((s) => s.viewers)
  const me = useStore((s) => s.user)
  const busyStems = useStore((s) => s.busy)
  const modelSt = useStore((s) => s.model)

  const [data, setData] = useState<ItemPayload | null>(null)
  const [loading, setLoading] = useState(false)
  const [loadErr, setLoadErr] = useState<string | null>(null)
  const [, setTick] = useState(0)
  const rerender = () => setTick((t) => t + 1)
  const [saving, setSaving] = useState(false)
  const [note, setNote] = useState('')
  const [samUi, setSamUi] = useState<{ busy: boolean; n: number; pick: number; ms: number | null; has: boolean } | null>(null)
  const [opBusy, setOpBusy] = useState<string | null>(null)

  const insts = useRef<Inst[]>([])
  const undoS = useRef<Inst[][]>([])
  const redoS = useRef<Inst[][]>([])
  const sel = useRef<number | null>(null)
  const multi = useRef<Set<number>>(new Set())
  const dirty = useRef(false)
  const item = useRef<ItemPayload | null>(null)
  const lastUpd = useRef<string>('')
  const busy = useRef(false)
  const pre = useRef<Pre | null>(null)
  const navList = useRef<string[]>([])
  const sam = useRef<SamSession | null>(null)
  const samSeq = useRef(0)
  const vert = useRef<{ uid: number; polys: [number, number][][]; base: InstRow; drag: { pi: number; j: number } | null; pending: boolean } | null>(null)
  const vertSeq = useRef(0)

  const [tool, setToolS] = useState<Tool>(() => (lsStr('mr.tool', 'brush') as Tool))
  const [brush, setBrushS] = useState(() => lsNum('mr.brush', 8))
  const setBrush = (v: number) => { const n = clamp(Math.round(v), 1, 300); lsSet('mr.brush', n); setBrushS(n) }
  const [tol, setTolS] = useState(() => lsNum('mr.tol', 14))
  const [drawClass, setDrawClassS] = useState<number>(0)
  const [autoClass, setAutoClass] = useState(() => lsNum('mr.autoClass', 1) === 1)
  const [opacity, setOpacity] = useState(() => lsNum('mr.opacity', 0.35))
  const [fill, setFill] = useState(true)
  const [outline, setOutline] = useState(true)
  const [bright, setBright] = useState(() => lsNum('mr.bright', 1))
  const [norm, setNorm] = useState(() => lsNum('mr.samNorm', 0) === 1)
  const [autoFill, setAutoFillS] = useState(() => lsNum('mr.autoFillHoles', 0) === 1)
  const setAutoFill = (v: boolean) => { lsSet('mr.autoFillHoles', v ? 1 : 0); setAutoFillS(v) }

  const wrap = useRef<HTMLDivElement>(null)
  const cImg = useRef<HTMLCanvasElement>(null)
  const cOv = useRef<HTMLCanvasElement>(null)
  const cUi = useRef<HTMLCanvasElement>(null)
  const coordEl = useRef<HTMLSpanElement>(null)
  const zoomEl = useRef<HTMLSpanElement>(null)
  const img = useRef<ImageBitmap | null>(null)
  const gray = useRef<Uint8Array | null>(null)
  const view = useRef({ s: 1, tx: 0, ty: 0 })
  const size = useRef({ w: 0, h: 0, dpr: 1 })
  const mouse = useRef({ sx: 0, sy: 0, ix: 0, iy: 0, in: false })
  const drag = useRef<{
    mode: 'pan' | 'paint' | 'samp' | 'vert' | null; button: number; lx: number; ly: number; val: 0 | 1; cow: Set<number>; tgt: number | null
    sx0: number; sy0: number; ix0: number; iy0: number; moved: boolean; box: Box | null
  }>({ mode: null, button: 0, lx: 0, ly: 0, val: 1, cow: new Set(), tgt: null, sx0: 0, sy0: 0, ix0: 0, iy0: 0, moved: false, box: null })
  const poly = useRef<[number, number][]>([])
  const dim = useRef({ W: 0, H: 0 })

  const selected = () => insts.current.find((i) => i.uid === sel.current) ?? null
  const codeClass = (code: string | null | undefined): number | null => {
    if (!code) return null
    for (const [k, v] of Object.entries(names)) if (v === code) return Number(k)
    return null
  }
  const clsName = (c: number) => names[c] ?? `클래스 ${c}`

  // ------------------------------------------------------------------ 그리기 (3 층: 이미지 / 마스크 / 커서·미리보기)
  const sched = useRef({ img: false, ov: false, ui: false, raf: 0 })
  const paint = useRef<{ img: () => void; ov: () => void; ui: () => void }>({ img: () => {}, ov: () => {}, ui: () => {} })
  const schedule = (a: boolean, b: boolean, c: boolean) => {
    const q = sched.current
    q.img ||= a; q.ov ||= b; q.ui ||= c
    if (!q.raf) {
      q.raf = requestAnimationFrame(() => {
        q.raf = 0
        const p = paint.current
        if (q.img) { q.img = false; p.img() }
        if (q.ov) { q.ov = false; p.ov() }
        if (q.ui) { q.ui = false; p.ui() }
      })
    }
  }
  const redraw = () => schedule(true, true, true)
  const redrawOv = () => schedule(false, true, true)
  const redrawUi = () => schedule(false, false, true)
  useEffect(() => () => { if (sched.current.raf) cancelAnimationFrame(sched.current.raf) }, [])

  const begin = (c: HTMLCanvasElement | null) => {
    if (!c) return null
    const ctx = c.getContext('2d')!
    ctx.setTransform(1, 0, 0, 1, 0, 0)
    ctx.clearRect(0, 0, c.width, c.height)
    return ctx
  }
  const strokeBox = (ctx: CanvasRenderingContext2D, b: Box, color: string, dash: number[], lw: number) => {
    const { s, tx, ty } = view.current
    ctx.setLineDash(dash)
    ctx.lineWidth = lw
    ctx.strokeStyle = color
    ctx.strokeRect(Math.round(tx + b[0] * s) + 0.5, Math.round(ty + b[1] * s) + 0.5, Math.max(1, Math.round((b[2] - b[0]) * s)), Math.max(1, Math.round((b[3] - b[1]) * s)))
    ctx.setLineDash([])
  }

  paint.current.img = () => {
    const ctx = begin(cImg.current)
    if (!ctx || !img.current) return
    const { dpr } = size.current
    const { s, tx, ty } = view.current
    ctx.setTransform(dpr * s, 0, 0, dpr * s, dpr * tx, dpr * ty)
    ctx.imageSmoothingEnabled = s < 1.5
    ctx.drawImage(img.current, 0, 0)
  }
  paint.current.ov = () => {
    const ctx = begin(cOv.current)
    if (!ctx) return
    const { dpr } = size.current
    const { s, tx, ty } = view.current
    const cur = selected()
    ctx.setTransform(dpr * s, 0, 0, dpr * s, dpr * tx, dpr * ty)
    ctx.imageSmoothingEnabled = false
    if (fill || outline) {
      const order = [...insts.current.filter((i) => i !== cur), ...(cur ? [cur] : [])]
      for (const i of order) {
        if (vert.current && vert.current.uid === i.uid) continue       // 꼭짓점 편집 중에는 다각형으로
        const a = !fill ? 0 : i === cur ? Math.min(0.85, opacity + 0.2) : opacity
        const ov = overlay(i, classColor(i.cls), a, outline)
        if (ov) ctx.drawImage(ov, i.x, i.y)
      }
    }
    const ss = sam.current
    if (ss?.canvas && ss.cands[ss.pick]) {
      const r = ss.cands[ss.pick]
      ctx.drawImage(ss.canvas, r.x, r.y)
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    for (const i of insts.current) {
      if (!multi.current.has(i.uid) || i === cur) continue
      const b = boxOf(i)
      if (b) strokeBox(ctx, b, '#facc15', [4, 3], 1.2)
    }
    const cb = cur ? boxOf(cur) : null
    if (cur && cb && !vert.current) {
      strokeBox(ctx, cb, 'rgba(0,0,0,.55)', [], 3)
      strokeBox(ctx, cb, '#ffffff', [5, 4], 1.2)
      const label = `${clsName(cur.cls)} · ${areaOf(cur).toLocaleString('ko-KR')}px`
      ctx.font = '600 11px Pretendard, sans-serif'
      const lw = ctx.measureText(label).width + 8
      const lx = Math.max(2, tx + cb[0] * s)
      const ly = Math.max(2, ty + cb[1] * s - 20)
      ctx.fillStyle = 'rgba(0,0,0,.72)'
      ctx.fillRect(lx, ly, lw, 16)
      ctx.fillStyle = classColor(cur.cls)
      ctx.fillRect(lx, ly, 3, 16)
      ctx.fillStyle = '#fff'
      ctx.fillText(label, lx + 6, ly + 12)
    }
    const v = vert.current
    if (v) {
      ctx.lineWidth = 1.5
      for (const pl of v.polys) {
        ctx.beginPath()
        pl.forEach(([x, y], k) => { const X = tx + (x + 0.5) * s, Y = ty + (y + 0.5) * s; if (k) ctx.lineTo(X, Y); else ctx.moveTo(X, Y) })
        ctx.closePath()
        ctx.fillStyle = 'rgba(34,211,238,.18)'
        ctx.fill()
        ctx.strokeStyle = '#22d3ee'
        ctx.stroke()
        for (const [x, y] of pl) {
          ctx.fillStyle = '#fff'
          ctx.fillRect(tx + (x + 0.5) * s - 3, ty + (y + 0.5) * s - 3, 6, 6)
          ctx.strokeStyle = 'rgba(0,0,0,.8)'
          ctx.lineWidth = 1
          ctx.strokeRect(tx + (x + 0.5) * s - 3, ty + (y + 0.5) * s - 3, 6, 6)
        }
      }
    }
  }
  paint.current.ui = () => {
    const ctx = begin(cUi.current)
    if (!ctx) return
    const { dpr } = size.current
    const { s, tx, ty } = view.current
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    const d = drag.current
    if (d.mode === 'samp' && d.moved && d.box) {
      strokeBox(ctx, d.box, 'rgba(0,0,0,.6)', [], 3)
      strokeBox(ctx, d.box, '#22d3ee', [5, 3], 1.5)
    }
    const ss = sam.current
    if (ss && tool === 'sam') {
      if (ss.box && !(d.mode === 'samp' && d.moved)) strokeBox(ctx, ss.box, '#22d3ee', [5, 3], 1.5)
      for (const [k, [x, y]] of ss.pts.entries()) {
        ctx.beginPath()
        ctx.arc(tx + x * s, ty + y * s, 5, 0, Math.PI * 2)
        ctx.fillStyle = ss.lbl[k] ? '#22c55e' : '#ef4444'
        ctx.fill()
        ctx.lineWidth = 1.5
        ctx.strokeStyle = '#fff'
        ctx.stroke()
      }
    }
    if ((tool === 'polygon' || tool === 'cut') && poly.current.length) {
      const cur = selected()
      const col = tool === 'cut' ? '#f97316' : classColor(cur?.cls ?? drawClass)
      const pts = poly.current.map(([x, y]) => [tx + x * s, ty + y * s] as const)
      ctx.beginPath()
      pts.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)))
      if (mouse.current.in) ctx.lineTo(mouse.current.sx, mouse.current.sy)
      ctx.strokeStyle = col
      ctx.lineWidth = tool === 'cut' ? 2 : 1.5
      ctx.stroke()
      for (const [k, [x, y]] of pts.entries()) {
        ctx.fillStyle = k === 0 && tool === 'polygon' ? '#fff' : col
        ctx.fillRect(x - (k ? 2.5 : 4), y - (k ? 2.5 : 4), k ? 5 : 8, k ? 5 : 8)
      }
    }
    if ((tool === 'brush' || tool === 'eraser') && mouse.current.in) {
      const r = Math.max(1.5, (brush / 2) * s)
      ctx.beginPath()
      ctx.arc(mouse.current.sx, mouse.current.sy, r, 0, Math.PI * 2)
      ctx.lineWidth = 2.5
      ctx.strokeStyle = 'rgba(0,0,0,.6)'
      ctx.stroke()
      ctx.lineWidth = 1
      ctx.strokeStyle = tool === 'eraser' ? '#ff8a8a' : '#ffffff'
      ctx.stroke()
    }
  }
  useEffect(() => { redrawOv() }, [data, fill, outline, opacity, tool, brush, drawClass]) // eslint-disable-line react-hooks/exhaustive-deps

  useLayoutEffect(() => {
    const el = wrap.current
    if (!el) return
    const ro = new ResizeObserver(() => {
      const r = el.getBoundingClientRect()
      const dpr = window.devicePixelRatio || 1
      const first = size.current.w === 0
      size.current = { w: r.width, h: r.height, dpr }
      for (const c of [cImg.current, cOv.current, cUi.current]) {
        if (!c) continue
        c.width = Math.round(r.width * dpr)
        c.height = Math.round(r.height * dpr)
        c.style.width = `${r.width}px`
        c.style.height = `${r.height}px`
      }
      if (first && img.current) fitRef.current()
      redraw()
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  const setView = (s: number, tx: number, ty: number) => {
    view.current = { s, tx, ty }
    if (zoomEl.current) zoomEl.current.textContent = `${Math.round(s * 100)}%`
    redraw()
  }
  const fit = () => {
    const { w, h } = size.current
    const { W, H } = dim.current
    if (!W || !H || !w) return
    const s = Math.min(w / W, h / H) * 0.97
    setView(s, (w - W * s) / 2, (h - H * s) / 2)
  }
  const fitRef = useRef<() => void>(() => {})
  fitRef.current = fit
  const zoomTo = (i: Inst | null) => {
    const b = i ? boxOf(i) : null
    if (!b) return
    const { w, h } = size.current
    const bw = b[2] - b[0], bh = b[3] - b[1]
    const s = Math.min(32, Math.max(view.current.s, Math.min(w / (bw * 2.5), h / (bh * 2.5))))
    setView(s, w / 2 - (b[0] + bw / 2) * s, h / 2 - (b[1] + bh / 2) * s)
  }
  const visibleRect = (): number[] => {
    const { w, h } = size.current
    const { s, tx, ty } = view.current
    const { W, H } = dim.current
    return [clamp(-tx / s, 0, W), clamp(-ty / s, 0, H), clamp((w - tx) / s, 0, W), clamp((h - ty) / s, 0, H)]
  }

  // ------------------------------------------------------------------ 불러오기·저장
  const resetModel = (p: ItemPayload) => {
    insts.current = p.instances.map(fromRow)
    undoS.current = []
    redoS.current = []
    sel.current = null
    multi.current = new Set()
    dirty.current = false
    item.current = p
    lastUpd.current = p.updated ?? useStore.getState().rows.get(p.stem)?.upd ?? ''
    sam.current = null
    samSeq.current++
    setSamUi(null)
    vert.current = null
    poly.current = []
    setNote(p.note ?? '')
    if (autoClass) {
      const c = codeClass(p.code)
      if (c != null) setDrawClassS(c)
    }
  }

  const dropPre = () => { const p = pre.current; pre.current = null; if (p?.bmp) p.bmp.close() }
  const prefetch = (st: string) => {
    if (pre.current?.stem === st) return
    dropPre()
    const ent: Pre = { stem: st, at: Date.now(), payload: null, bmp: null, p: Promise.resolve() }
    pre.current = ent
    ent.p = (async () => {
      try {
        const [payload, bmp] = await Promise.all([api.item(pid, st), loadBitmap(api.imageUrl(pid, st))])
        if (pre.current !== ent) { bmp.close(); return }
        ent.payload = payload
        ent.bmp = bmp
      } catch {
        if (pre.current === ent) pre.current = null
      }
    })()
  }
  useEffect(() => () => dropPre(), [])

  const show = (p: ItemPayload, bmp: ImageBitmap, keepView = false) => {
    const old = img.current
    resetModel(p)
    setData(p)
    img.current = bmp
    if (old && old !== bmp) old.close()
    gray.current = null
    const same = dim.current.W === bmp.width && dim.current.H === bmp.height
    dim.current = { W: bmp.width, H: bmp.height }
    if (!keepView || !same) fit()
    setLoading(false)
    rerender()
    redraw()
  }

  const load = async (st: string, opts: { fresh?: boolean; keepView?: boolean } = {}) => {
    setLoadErr(null)
    const still = () => { const r = useStore.getState().route; return r.kind === 'project' && r.stem === st }
    try {
      let hit: Pre | null = null
      if (!opts.fresh && pre.current?.stem === st) {
        const ent = pre.current
        if (!ent.payload) { setLoading(true); await ent.p }
        if (pre.current === ent && ent.payload && ent.bmp && Date.now() - ent.at < 120_000) { hit = ent; pre.current = null }
      }
      if (!still()) { if (hit?.bmp) hit.bmp.close(); return }
      if (hit?.payload && hit.bmp) {
        // 미리 받은 뒤 바뀌었을 수 있다 — 바로 보여 주고 최신 rev 를 확인 (보는 사람 등록도 겸함)
        show(hit.payload, hit.bmp)
        const rev = hit.payload.rev
        api.item(pid, st).then((p) => {
          if (!still() || dirty.current) return
          if (p.rev !== rev || p.status !== item.current?.status) { resetModel(p); setData(p); rerender(); redrawOv() } else setData((d) => (d ? { ...d, viewers: p.viewers } : d))
        }).catch(() => {})
      } else {
        setLoading(true)
        const [p, bmp] = await Promise.all([api.item(pid, st), loadBitmap(api.imageUrl(pid, st)).catch((e: Error) => e)])
        if (!still()) { if (!(bmp instanceof Error)) bmp.close(); return }
        if (bmp instanceof Error) {
          resetModel(p)
          setData(p)
          setLoading(false)
          setLoadErr(`이미지를 불러오지 못했습니다: ${bmp.message}`)
          return
        }
        show(p, bmp, opts.keepView)
      }
      // 다음 이미지 미리 준비
      const list = visibleStems(useStore.getState())
      navList.current = list
      const k = list.indexOf(st)
      if (k >= 0 && k + 1 < list.length) prefetch(list[k + 1])
    } catch (e) {
      setLoading(false)
      setLoadErr((e as Error).message)
    }
  }

  // 프로젝트를 다시 읽은 뒤(깨진 이미지 링크를 다시 걸었을 수 있음) 못 열었던 이미지를 다시 시도
  const missing = useStore((s) => s.missing)
  useEffect(() => {
    if (loadErr && stem) void load(stem, { fresh: true })
  }, [missing]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    useStore.getState().setCurrent(stem)
    if (stem) void load(stem)
    else { setData(null); item.current = null }
  }, [stem, pid]) // eslint-disable-line react-hooks/exhaustive-deps

  /** 판정·메모만 바뀌면 PATCH (라벨 파일을 새로 만들지 않음), 마스크를 고쳤거나 대표 지정이면 PUT. 충돌이면 false */
  const save = async (extra: { status?: Status; exemplar?: boolean } = {}, force = false): Promise<boolean> => {
    const it = item.current
    if (!it) return true
    endSam()
    const noteCh = (note || '') !== (it.note || '')
    const stCh = extra.status != null && extra.status !== it.status
    if (!dirty.current && !noteCh && !stCh && extra.exemplar == null) return true
    setSaving(true)
    try {
      if (dirty.current || extra.exemplar) {
        const body: SaveBody = {
          instances: insts.current.map(toSave).filter((m): m is InstRow => m != null), base_rev: it.rev, force,
          ...(stCh ? { status: extra.status } : {}), ...(extra.exemplar != null ? { exemplar: extra.exemplar } : {}), ...(noteCh ? { note } : {}),
        }
        const r = await api.save(pid, it.stem, body)
        const row = toRow(r.row)
        lastUpd.current = row.upd
        useStore.getState().mergeRows([r.row])
        const nit = { ...it, rev: r.rev, src: 'reviewed', status: r.status, exemplar: r.exemplar, note: noteCh ? note : it.note, edited: true }
        item.current = nit
        for (const i of insts.current) { const s = toSave(i); if (s) { i.orig = s; i.rev = 0 } }
        dirty.current = false
        setData(nit)
      } else {
        const r = await api.patchItem(pid, it.stem, { ...(stCh ? { status: extra.status } : {}), ...(noteCh ? { note } : {}), ...(extra.exemplar === false ? { exemplar: false } : {}) })
        const row = toRow(r.row)
        lastUpd.current = row.upd
        useStore.getState().mergeRows([r.row])
        const nit = { ...it, status: r.status, exemplar: r.exemplar, note: noteCh ? note : it.note }
        item.current = nit
        setData(nit)
      }
      rerender()
      return true
    } catch (e) {
      if (e instanceof ApiError && e.status === 409) {
        const ok = await confirmDialog({
          title: '그 사이 라벨이 바뀌었습니다', confirm: '내 것으로 덮어쓰기', danger: true,
          body: <>{e.message}<br />덮어쓰면 그 변경(자동 라벨 또는 다른 창)이 사라집니다. 취소하면 바뀐 라벨을 다시 불러옵니다 (지금 고친 것은 버려집니다).</>,
        })
        if (ok) return save(extra, true)
        await load(it.stem, { fresh: true, keepView: true })
        return false
      }
      toast.error(`저장 실패: ${(e as Error).message}`)
      return false
    } finally {
      setSaving(false)
    }
  }
  const saveRef = useRef(save)
  saveRef.current = save
  useEffect(() => () => { if (dirty.current) void saveRef.current() }, [])
  useEffect(() => {
    const h = (e: BeforeUnloadEvent) => { if (dirty.current) { e.preventDefault(); e.returnValue = '' } }
    window.addEventListener('beforeunload', h)
    return () => window.removeEventListener('beforeunload', h)
  }, [])

  /** 다른 이미지 열기 (바뀐 것은 저장하고) */
  const openOther = async (st: string) => {
    if (busy.current) return
    busy.current = true
    try {
      if (item.current && !(await save())) return
      go({ kind: 'project', pid, stem: st })
    } finally {
      busy.current = false
    }
  }
  /** 앞뒤 이동: 지금 보이는 목록 순서. 판정으로 목록에서 빠졌으면 빠지기 전 순서에서 다음 */
  const step = async (d: 1 | -1) => {
    const cur = item.current?.stem ?? stem
    const list = visibleStems(useStore.getState())
    let k = cur ? list.indexOf(cur) : -1
    let nxt: string | undefined
    if (k >= 0) nxt = list[k + d]
    else if (cur) {
      const old = navList.current
      k = old.indexOf(cur)
      const set = new Set(list)
      for (let j = k + d; j >= 0 && j < old.length; j += d) if (set.has(old[j])) { nxt = old[j]; break }
      if (!nxt && k < 0) nxt = list[0]
    } else nxt = list[0]
    if (!nxt) { toast.info(d > 0 ? '목록의 마지막 이미지입니다' : '목록의 첫 이미지입니다'); if (item.current) await save(); return }
    await openOther(nxt)
  }

  useEffect(() => {
    registerEditor((st) => openOther(st), () => save())
    return () => registerEditor(null, null)
  }) // 매 렌더마다 최신 클로저로

  const decide = async (status: Status, advance: boolean) => {
    if (!item.current || busy.current) return
    busy.current = true
    let ok = false
    try { ok = await save({ status }) } finally { busy.current = false }
    if (ok && advance) await step(1)
  }
  const toggleExemplar = async () => {
    const it = item.current
    if (!it || busy.current) return
    if (!it.exemplar) {
      if (!insts.current.some((i) => !isEmpty(i))) { toast.info('인스턴스가 없는 이미지는 대표로 지정할 수 없습니다'); return }
      dirty.current = true            // 지금 라벨을 편집본으로 고정
      if (await save({ exemplar: true })) toast.success(`★ 대표 지정 — ${it.code} (같은 제품의 다른 이미지에 전파할 기준)`)
    } else if (await save({ exemplar: false })) toast.success('대표 해제')
  }

  // 다른 곳(자동 라벨·다른 창)에서 이 이미지가 바뀌면
  const rowNow = useStore((s) => (stem ? s.rows.get(stem) : undefined))
  useEffect(() => {
    if (!rowNow || !item.current || rowNow.stem !== item.current.stem) return
    if (!rowNow.upd || rowNow.upd === lastUpd.current) return
    lastUpd.current = rowNow.upd
    const who = rowNow.by || '다른 곳'
    if (!dirty.current && !sam.current && !drag.current.mode) {
      void load(rowNow.stem, { fresh: true, keepView: true })
      toast.info(`${who}에서 이 이미지를 바꿔 다시 불러왔습니다`)
    } else {
      toast.warning(`${who}에서 이 이미지를 바꿨습니다 — 저장하면 충돌을 묻습니다`, {
        action: { label: '다시 불러오기', onClick: () => void load(rowNow.stem, { fresh: true, keepView: true }) },
      })
    }
  }, [rowNow]) // eslint-disable-line react-hooks/exhaustive-deps

  // ------------------------------------------------------------------ 편집
  const pushUndo = () => {
    undoS.current.push(snapshot(insts.current))
    if (undoS.current.length > 80) undoS.current.shift()
    redoS.current = []
  }
  const touch = (i: Inst) => { i.rev++; dirty.current = true }
  const cow = (i: Inst) => { i.bits = i.bits.slice() }
  const replace = (old: Inst, nc: Inst) => { insts.current = insts.current.map((i) => (i === old ? nc : i)) }
  const changed = () => { rerender(); redrawOv() }
  /** 구멍 자동 채우기: 켜져 있으면 더한 편집 직후 그 인스턴스의 막힌 구멍을 채운다 (undo 는 그 편집과 한 단계) */
  const autoFillHoles = (uid: number | null | undefined) => {
    if (!autoFill || uid == null) return
    const t = insts.current.find((i) => i.uid === uid)
    if (!t || t.w <= 0) return
    const nt = { ...t }
    cow(nt)
    const n = fillHoles(nt)
    if (!n) return
    touch(nt)
    replace(t, nt)
    toast.message(`구멍 자동 채우기: +${n.toLocaleString('ko-KR')}px`, { duration: 1500 })
  }
  const undo = () => {
    endSam(); endVert()
    const p = undoS.current.pop()
    if (!p) return
    redoS.current.push(snapshot(insts.current))
    insts.current = p
    dirty.current = true
    if (!insts.current.some((i) => i.uid === sel.current)) sel.current = null
    changed()
  }
  const redo = () => {
    endSam(); endVert()
    const p = redoS.current.pop()
    if (!p) return
    undoS.current.push(snapshot(insts.current))
    insts.current = p
    dirty.current = true
    changed()
  }
  const select = (uid: number | null, opts: { zoom?: boolean; add?: boolean } = {}) => {
    if (opts.add && uid != null) {
      const m = new Set(multi.current)
      if (sel.current != null) m.add(sel.current)
      if (m.has(uid) && uid !== sel.current) m.delete(uid)
      else m.add(uid)
      multi.current = m
    } else multi.current = new Set()
    if (vert.current && vert.current.uid !== uid) endVert()
    sel.current = uid
    if (opts.zoom) zoomTo(selected())
    changed()
    if (tool === 'vertex' && uid != null) void startVert()
  }
  const cycle = (d: 1 | -1) => {
    const a = insts.current
    if (!a.length) return
    const k = a.findIndex((i) => i.uid === sel.current)
    const n = k < 0 ? (d > 0 ? 0 : a.length - 1) : (k + d + a.length) % a.length
    select(a[n].uid, { zoom: true })
  }
  const delSel = () => {
    const ids = new Set(multi.current)
    if (sel.current != null) ids.add(sel.current)
    if (!ids.size) return
    endSam(); endVert()
    pushUndo()
    insts.current = insts.current.filter((i) => !ids.has(i.uid))
    sel.current = null
    multi.current = new Set()
    dirty.current = true
    changed()
  }
  const setClass = (cls: number) => {
    const ids = new Set(multi.current)
    if (sel.current != null) ids.add(sel.current)
    setDrawClassS(cls)
    if (!ids.size) return
    pushUndo()
    insts.current = insts.current.map((i) => (ids.has(i.uid) && i.cls !== cls ? { ...i, cls, rev: i.rev + 1 } : i))
    dirty.current = true
    changed()
  }
  const clearSel = () => {
    const c = selected()
    if (!c) return
    pushUndo()
    replace(c, { ...c, w: 0, h: 0, bits: new Uint8Array(0), rev: c.rev + 1 })
    dirty.current = true
    changed()
  }
  const addNew = () => {
    endSam(); endVert()
    sel.current = null
    multi.current = new Set()
    toast.message(`다음에 칠하는 것이 새 인스턴스가 됩니다 (${clsName(drawClass)})`)
    if (tool === 'select' || tool === 'eraser' || tool === 'vertex' || tool === 'cut') setTool('brush')
    changed()
  }
  const targetForAdd = (): Inst => {
    let t = selected()
    if (!t) {
      t = newInst(drawClass)
      insts.current = [...insts.current, t]
      sel.current = t.uid
    }
    return t
  }
  const getGray = (): Uint8Array | null => {
    if (gray.current) return gray.current
    const im = img.current
    if (!im) return null
    const { W, H } = dim.current
    const c = document.createElement('canvas')
    c.width = W; c.height = H
    const ctx = c.getContext('2d', { willReadFrequently: true })!
    ctx.drawImage(im, 0, 0)
    const d = ctx.getImageData(0, 0, W, H).data
    const g = new Uint8Array(W * H)
    for (let k = 0, o = 0; k < g.length; k++, o += 4) g[k] = (d[o] * 77 + d[o + 1] * 150 + d[o + 2] * 29) >> 8
    gray.current = g
    return g
  }
  const regionOp = (reg: Region | null, add: boolean) => {
    if (!reg) return
    const { W, H } = dim.current
    pushUndo()
    if (add) {
      const t = targetForAdd()
      const nt = { ...t }
      cow(nt)
      applyRegion(nt, reg, true, W, H)
      fitInst(nt)
      touch(nt)
      replace(t, nt)
      autoFillHoles(nt.uid)
    } else {
      const c = selected()
      for (const t of c ? [c] : insts.current) {
        const nt = { ...t }
        cow(nt)
        if (applyRegion(nt, reg, false, W, H)) { fitInst(nt); touch(nt); replace(t, nt) }
      }
    }
    changed()
  }
  const closePoly = (add: boolean) => {
    const pts = poly.current
    poly.current = []
    if (pts.length >= 3) regionOp(polygonRegion(pts, dim.current.W, dim.current.H), add)
    redrawUi()
  }

  /** 서버 연산 (OpenCV): 결과 마스크로 선택 인스턴스를 바꾼다. 여러 개면 첫 조각이 그 자리, 나머지는 뒤에 */
  const serverOp = async (op: 'grabcut' | 'fill_holes' | 'keep_largest' | 'smooth' | 'split' | 'cut', line?: number[][]) => {
    const c = selected()
    const it = item.current
    if (!c || !it) { toast.info('인스턴스를 먼저 고르세요'); return }
    const row = toSave(c)
    if (!row) { toast.info('빈 인스턴스입니다'); return }
    endSam(); endVert()
    setOpBusy(op)
    try {
      const r = await api.op(pid, it.stem, op, row, line ? { line } : undefined)
      if (item.current !== it) return
      const masks = r.masks ?? []
      if ((op === 'split' || op === 'cut') && masks.length < 2) {
        toast.info(op === 'split' ? '떨어진 조각이 없습니다 — 붙어 있으면 자르기(K)로 선을 그어 나누세요' : '선이 마스크를 가르지 못했습니다 — 바깥에서 바깥까지 가로지르게 그어 주세요')
        return
      }
      if (!masks.length) { toast.info('결과가 비었습니다'); return }
      pushUndo()
      const parts = masks.map((m) => fromRegion(c.cls, regionFromRle(m)))
      parts[0] = { ...parts[0], uid: c.uid }
      const k = insts.current.indexOf(c)
      const list = [...insts.current]
      list.splice(k, 1, parts[0])
      list.push(...parts.slice(1))
      insts.current = list
      dirty.current = true
      changed()
      const label = { grabcut: 'GrabCut 보정', fill_holes: '구멍 채우기', keep_largest: '최대 조각만', smooth: '가장자리 정리', split: '조각 분리', cut: '자르기' }[op]
      toast.success(parts.length > 1 ? `${label}: ${parts.length}개 인스턴스로` : `${label}: ${areaOf(c).toLocaleString('ko-KR')} → ${areaOf(parts[0]).toLocaleString('ko-KR')}px`)
    } catch (e) {
      toast.error(`${op} 실패: ${(e as Error).message}`)
    } finally {
      setOpBusy(null)
    }
  }
  const mergeSel = () => {
    const ids = [...new Set([...(sel.current != null ? [sel.current] : []), ...multi.current])]
    if (ids.length < 2) { toast.info('인스턴스 목록에서 Ctrl+클릭으로 2개 이상 고른 뒤 병합하세요'); return }
    const { W, H } = dim.current
    const list = ids.map((u) => insts.current.find((i) => i.uid === u)!).filter(Boolean)
    pushUndo()
    let base = list[0]
    for (const o of list.slice(1)) base = unionInst(base, o, W, H)
    const drop = new Set(list.slice(1).map((i) => i.uid))
    insts.current = insts.current.filter((i) => !drop.has(i.uid)).map((i) => (i.uid === base.uid ? base : i))
    sel.current = base.uid
    multi.current = new Set()
    dirty.current = true
    changed()
    toast.success(`${list.length}개 병합`)
  }
  /** 제품코드에 맞추기 (PyQt J/Q/L 과 같음) */
  const codeClassOp = (mode: 'to_code' | 'keep_code' | 'keep_largest') => {
    const it = item.current
    if (!it) return
    const a = insts.current.filter((i) => !isEmpty(i))
    if (mode === 'keep_largest') {
      if (a.length < 2) { toast.info('최대 마스크만: 바꿀 것이 없습니다'); return }
      const big = a.reduce((x, y) => (areaOf(y) > areaOf(x) ? y : x))
      pushUndo()
      insts.current = [big]
      sel.current = big.uid
      dirty.current = true
      changed()
      toast.success(`최대 마스크만: ${areaOf(big).toLocaleString('ko-KR')}px 남김, 삭제 ${a.length - 1}개`)
      return
    }
    const cls = codeClass(it.code)
    if (cls == null) { toast.error(`제품코드 ${it.code || '(없음)'} 가 클래스 목록에 없습니다`); return }
    if (!a.length) { toast.info('인스턴스가 없습니다'); return }
    let keep = a
    if (mode === 'keep_code') {
      const same = a.filter((i) => i.cls === cls)
      if (same.length) keep = same
      else {
        const { W, H } = dim.current
        keep = [a.reduce((x, y) => { const dx = centerDistance(x, W, H), dy = centerDistance(y, W, H); return dy < dx || (dy === dx && areaOf(y) > areaOf(x)) ? y : x })]
      }
    }
    const nCls = keep.filter((i) => i.cls !== cls).length
    const nDel = insts.current.length - keep.length
    if (!nCls && !nDel) { toast.info(`바꿀 것이 없습니다 (${clsName(cls)})`); return }
    pushUndo()
    insts.current = keep.map((i) => (i.cls === cls ? i : { ...i, cls, rev: i.rev + 1 }))
    sel.current = null
    dirty.current = true
    changed()
    toast.success(`${mode === 'to_code' ? '클래스 → 제품코드' : '제품코드 마스크만'}: ${clsName(cls)} — 클래스 변경 ${nCls}개, 삭제 ${nDel}개`)
  }
  const revert = async () => {
    const it = item.current
    if (!it) return
    if (!(await confirmDialog({ title: '편집본 지우기', body: '이 이미지의 편집본을 지우고 자동 라벨(없으면 원본 라벨)로 되돌립니다. 대표였으면 대표도 해제됩니다.', confirm: '되돌리기', danger: true }))) return
    try {
      const p = await api.revert(pid, it.stem)
      dirty.current = false
      resetModel(p); setData(p); changed()
      toast.success('편집본을 지웠습니다')
    } catch (e) { toast.error((e as Error).message) }
  }
  const clearAuto = async () => {
    const it = item.current
    if (!it) return
    if (!(await confirmDialog({ title: '자동 라벨 지우기', body: '이 이미지의 자동 라벨(labels_auto)을 지웁니다. 편집본이 없으면 원본 라벨이 보입니다.', confirm: '지우기', danger: true }))) return
    try {
      const p = await api.clearAuto(pid, it.stem)
      dirty.current = false
      resetModel(p); setData(p); changed()
      toast.success('자동 라벨을 지웠습니다')
    } catch (e) { toast.error((e as Error).message) }
  }

  // ------------------------------------------------------------------ SAM (모델 서버, 대화형 우선)
  const runSam = async () => {
    const s = sam.current
    const it = item.current
    if (!s || !it) return
    if (!s.pts.length && !s.box) { s.cands = []; s.canvas = null; setSamUi({ busy: false, n: 0, pick: 0, ms: null, has: false }); redrawOv(); return }
    const seq = ++samSeq.current
    s.busy = true
    setSamUi({ busy: true, n: s.cands.length, pick: s.pick, ms: s.ms, has: s.cands.length > 0 })
    const slow = setTimeout(() => toast.loading('모델 준비 중… 처음 한 번은 GPU 에 올리느라 시간이 걸립니다', { id: 'sam-slow' }), 1500)
    try {
      const r = await api.sam(pid, {
        stem: it.stem, view: visibleRect(), points: s.pts, labels: s.lbl, box: s.box,
        multimask: s.pts.length === 1 && !s.box, norm,
      })
      if (seq !== samSeq.current || sam.current !== s) return
      s.info = r.candidates
      s.cands = r.candidates.map(regionFromRle)
      s.pick = 0
      s.ms = r.ms
      s.model = r.model
      s.canvas = s.cands[0] ? regionCanvas(s.cands[0], '#22d3ee', 0.45) : null
      s.busy = false
      setSamUi({ busy: false, n: s.cands.length, pick: 0, ms: r.ms, has: s.cands.length > 0 })
      if (!s.cands.length) toast.info('이 범위에서 영역을 찾지 못했습니다')
      redrawOv()
    } catch (e) {
      if (seq !== samSeq.current) return
      s.busy = false
      s.pts.pop(); s.lbl.pop()
      setSamUi({ busy: false, n: s.cands.length, pick: s.pick, ms: s.ms, has: s.cands.length > 0 })
      toast.error(`SAM 실패: ${(e as Error).message}`)
      if (e instanceof ApiError && e.status >= 500) void useStore.getState().loadModel(true)
      redrawUi()
    } finally {
      clearTimeout(slow)
      toast.dismiss('sam-slow')
    }
  }
  const samSession = (): SamSession => {
    if (!sam.current) sam.current = { pts: [], lbl: [], box: null, cands: [], info: [], pick: 0, busy: false, ms: null, model: null, canvas: null }
    return sam.current
  }
  function endSam() {
    if (!sam.current) return
    sam.current = null
    samSeq.current++
    setSamUi(null)
    redrawOv()
  }
  const samCycle = () => {
    const s = sam.current
    if (!s || s.cands.length < 2) return
    s.pick = (s.pick + 1) % s.cands.length
    s.canvas = regionCanvas(s.cands[s.pick], '#22d3ee', 0.45)
    setSamUi((u) => (u ? { ...u, pick: s.pick } : u))
    redrawOv()
  }
  const samBack = () => {
    const s = sam.current
    if (!s) return
    if (s.pts.length) { s.pts.pop(); s.lbl.pop() } else s.box = null
    redrawUi()
    void runSam()
  }
  /** 제안을 반영: add=선택(없으면 새) 인스턴스에 더하기, sub=빼기, replace=교체, new=늘 새 인스턴스 */
  const applySam = (mode: 'add' | 'sub' | 'replace' | 'new') => {
    const s = sam.current
    const reg = s?.cands[s.pick]
    if (!s || !reg) { toast.info('SAM 제안이 없습니다 (왼쪽 클릭 포함 점 / 오른쪽 제외 점 / 드래그 상자)'); return }
    const { W, H } = dim.current
    const cur = mode === 'new' ? null : selected()
    if (mode === 'sub') {
      if (!cur) { toast.info('뺄 인스턴스를 먼저 고르세요'); return }
      pushUndo()
      const nt = { ...cur }
      cow(nt)
      applyRegion(nt, reg, false, W, H)
      fitInst(nt)
      touch(nt)
      replace(cur, nt)
    } else if (mode === 'replace' && cur) {
      pushUndo()
      const nt = { ...fromRegion(cur.cls, reg), uid: cur.uid }
      replace(cur, nt)
      dirty.current = true
    } else {
      pushUndo()
      if (cur) {
        const nt = { ...cur }
        cow(nt)
        applyRegion(nt, reg, true, W, H)
        fitInst(nt)
        touch(nt)
        replace(cur, nt)
      } else {
        const ni = fromRegion(drawClass, reg)
        insts.current = [...insts.current, ni]
        sel.current = ni.uid
        dirty.current = true
      }
    }
    if (mode !== 'sub') autoFillHoles(sel.current)
    const n = reg.bits.reduce((a, b) => a + b, 0)
    toast.success(`SAM ${{ add: cur ? '더하기' : '새 인스턴스', sub: '빼기', replace: '교체', new: '새 인스턴스' }[mode]}: ${n.toLocaleString('ko-KR')}px`)
    endSam()
    changed()
  }

  // ------------------------------------------------------------------ 꼭짓점 (T)
  const startVert = async () => {
    const c = selected()
    const it = item.current
    endVert()
    if (!c || !it) return
    const row = toSave(c)
    if (!row) return
    const seq = ++vertSeq.current
    try {
      const r = await api.op(pid, it.stem, 'contours', row)
      if (seq !== vertSeq.current || sel.current !== c.uid) return
      vert.current = { uid: c.uid, polys: (r.polys ?? []).map((p) => p.map(([x, y]) => [x, y] as [number, number])), base: row, drag: null, pending: false }
      redrawOv()
    } catch (e) { toast.error(`외곽선 읽기 실패: ${(e as Error).message}`) }
  }
  function endVert() {
    vertSeq.current++
    if (vert.current) { vert.current = null; redrawOv() }
  }
  const rasterVert = async () => {
    const v = vert.current
    const it = item.current
    if (!v || !it) return
    v.pending = true
    try {
      const r = await api.op(pid, it.stem, 'polys', v.base, { polys: v.polys })
      if (vert.current !== v) return
      const c = insts.current.find((i) => i.uid === v.uid)
      if (!c) return
      const m = r.masks?.[0]
      const nt: Inst = m ? { ...fromRegion(c.cls, regionFromRle(m)), uid: c.uid } : { ...c, w: 0, h: 0, bits: new Uint8Array(0), rev: c.rev + 1 }
      replace(c, nt)
      dirty.current = true
      changed()
    } catch (e) { toast.error(`꼭짓점 반영 실패: ${(e as Error).message}`) } finally { v.pending = false }
  }
  const vertHit = (sx: number, sy: number): { pi: number; j: number } | null => {
    const v = vert.current
    if (!v) return null
    const { s, tx, ty } = view.current
    let best: { pi: number; j: number } | null = null
    let bd = 9
    v.polys.forEach((pl, pi) => pl.forEach(([x, y], j) => {
      const d = Math.hypot(tx + (x + 0.5) * s - sx, ty + (y + 0.5) * s - sy)
      if (d < bd) { bd = d; best = { pi, j } }
    }))
    return best
  }
  const edgeHit = (sx: number, sy: number): { pi: number; j: number } | null => {
    const v = vert.current
    if (!v) return null
    const { s, tx, ty } = view.current
    let best: { pi: number; j: number } | null = null
    let bd = 10
    v.polys.forEach((pl, pi) => pl.forEach(([x, y], j) => {
      const [x2, y2] = pl[(j + 1) % pl.length]
      const ax = tx + (x + 0.5) * s, ay = ty + (y + 0.5) * s, bx = tx + (x2 + 0.5) * s, by = ty + (y2 + 0.5) * s
      const L = (bx - ax) ** 2 + (by - ay) ** 2
      const t = L ? clamp(((sx - ax) * (bx - ax) + (sy - ay) * (by - ay)) / L, 0, 1) : 0
      const d = Math.hypot(ax + t * (bx - ax) - sx, ay + t * (by - ay) - sy)
      if (d < bd) { bd = d; best = { pi, j } }
    }))
    return best
  }

  const setTool = (t: Tool) => {
    lsSet('mr.tool', t)
    poly.current = []
    if (t !== 'sam') endSam()
    if (t !== 'vertex') endVert()
    setToolS(t)
    redrawUi()
    if (t === 'vertex') {
      if (selected()) void startVert()
      else toast.info('꼭짓점 편집: 인스턴스를 먼저 고르세요 (목록에서 클릭 또는 Tab)')
    }
  }

  // ------------------------------------------------------------------ 마우스
  const toImg = (ev: { clientX: number; clientY: number }) => {
    const r = cUi.current!.getBoundingClientRect()
    const sx = ev.clientX - r.left
    const sy = ev.clientY - r.top
    const { s, tx, ty } = view.current
    return { sx, sy, ix: (sx - tx) / s, iy: (sy - ty) / s }
  }
  const showCoord = (ix: number, iy: number) => {
    const el = coordEl.current
    if (!el) return
    const { W, H } = dim.current
    const x = Math.floor(ix), y = Math.floor(iy)
    if (!img.current || x < 0 || y < 0 || x >= W || y >= H) { el.textContent = ''; return }
    el.textContent = `x ${x}, y ${y}${gray.current ? ` · 밝기 ${gray.current[y * W + x]}` : ''}`
  }
  const onDown = (e: React.PointerEvent) => {
    if (!img.current) return
    const p = toImg(e)
    cUi.current!.setPointerCapture(e.pointerId)
    const d = drag.current
    d.button = e.button
    d.lx = p.ix; d.ly = p.iy
    d.sx0 = p.sx; d.sy0 = p.sy; d.ix0 = p.ix; d.iy0 = p.iy; d.moved = false; d.box = null
    if (e.button === 1 || (e.button === 0 && (e.ctrlKey || e.metaKey) && tool !== 'polygon')) { d.mode = 'pan'; d.lx = p.sx; d.ly = p.sy; return }
    if (tool === 'select') {
      if (e.button !== 0) return
      const h = hitTest(insts.current, p.ix, p.iy)
      if (h) { select(h.uid, { add: e.shiftKey }); d.mode = null } else { d.mode = 'pan'; d.lx = p.sx; d.ly = p.sy; if (sel.current != null) select(null) }
      return
    }
    if (tool === 'polygon' || tool === 'cut') {
      if (e.button === 2) { if (tool === 'polygon') closePoly(false); return }
      if (e.button !== 0) return
      const first = poly.current[0]
      if (tool === 'polygon' && first && poly.current.length >= 3) {
        const { s, tx, ty } = view.current
        if (Math.hypot(tx + first[0] * s - p.sx, ty + first[1] * s - p.sy) < 9) { closePoly(true); return }
      }
      if (tool === 'cut' && !selected()) { toast.info('자를 인스턴스를 먼저 고르세요 (Tab 또는 목록)'); return }
      poly.current = [...poly.current, [p.ix, p.iy]]
      redrawUi()
      return
    }
    if (tool === 'wand') {
      const g = getGray()
      if (!g) return
      regionOp(wandRegion(g, dim.current.W, dim.current.H, p.ix, p.iy, tol, 200), e.button !== 2)
      return
    }
    if (tool === 'sam') {
      if (e.button === 2) {
        const s = samSession()
        s.pts.push([p.ix, p.iy]); s.lbl.push(0)
        redrawUi(); void runSam()
      } else if (e.button === 0) d.mode = 'samp'
      return
    }
    if (tool === 'vertex') {
      const v = vert.current
      if (!v) {
        const h = hitTest(insts.current, p.ix, p.iy)
        if (h) select(h.uid)
        else { d.mode = 'pan'; d.lx = p.sx; d.ly = p.sy }
        return
      }
      if (v.pending) return
      const hit = vertHit(p.sx, p.sy)
      if (e.button === 2) {
        if (hit && v.polys[hit.pi].length > 3) {
          pushUndo()
          v.polys[hit.pi] = v.polys[hit.pi].filter((_, j) => j !== hit.j)
          void rasterVert()
          redrawOv()
        }
        return
      }
      if (hit) { pushUndo(); v.drag = hit; d.mode = 'vert'; return }
      const eh = edgeHit(p.sx, p.sy)
      if (eh) {
        pushUndo()
        v.polys[eh.pi].splice(eh.j + 1, 0, [p.ix - 0.5, p.iy - 0.5])
        v.drag = { pi: eh.pi, j: eh.j + 1 }
        d.mode = 'vert'
        redrawOv()
        return
      }
      const h = hitTest(insts.current, p.ix, p.iy)
      if (h && h.uid !== v.uid) select(h.uid)
      else { d.mode = 'pan'; d.lx = p.sx; d.ly = p.sy }
      return
    }
    // 브러시·지우개
    const val: 0 | 1 = tool === 'brush' && e.button === 0 ? 1 : 0
    pushUndo()
    d.mode = 'paint'
    d.val = val
    d.cow = new Set()
    d.tgt = null
    if (val) d.tgt = targetForAdd().uid
    else if (sel.current != null) d.tgt = sel.current
    paintTo(p.ix, p.iy)
  }
  const paintTo = (ix: number, iy: number) => {
    const d = drag.current
    const r = brush / 2
    const { W, H } = dim.current
    let any = false
    insts.current = insts.current.map((t) => {
      if (d.tgt != null && t.uid !== d.tgt) return t
      let nt = t
      if (!d.cow.has(t.uid)) {
        nt = { ...t }
        cow(nt)
        d.cow.add(t.uid)
      }
      if (strokeSeg(nt, d.lx, d.ly, ix, iy, r, d.val, W, H)) { touch(nt); any = true }
      return nt
    })
    d.lx = ix; d.ly = iy
    if (any) redrawOv()
  }
  const onMove = (e: React.PointerEvent) => {
    const p = toImg(e)
    mouse.current = { sx: p.sx, sy: p.sy, ix: p.ix, iy: p.iy, in: true }
    const d = drag.current
    showCoord(p.ix, p.iy)
    if (d.mode === 'pan') {
      const v = view.current
      setView(v.s, v.tx + p.sx - d.lx, v.ty + p.sy - d.ly)
      d.lx = p.sx; d.ly = p.sy
      return
    }
    if (d.mode === 'paint') { paintTo(p.ix, p.iy); redrawUi(); return }
    if (d.mode === 'vert' && vert.current?.drag) {
      const { pi, j } = vert.current.drag
      const { W, H } = dim.current
      vert.current.polys[pi][j] = [clamp(p.ix - 0.5, -0.5, W - 0.5), clamp(p.iy - 0.5, -0.5, H - 0.5)]
      d.moved = true
      redrawOv()
      return
    }
    if (d.mode === 'samp') {
      if (!d.moved && Math.hypot(p.sx - d.sx0, p.sy - d.sy0) > 5) d.moved = true
      if (d.moved) {
        d.box = [Math.floor(Math.min(d.ix0, p.ix)), Math.floor(Math.min(d.iy0, p.iy)), Math.ceil(Math.max(d.ix0, p.ix)), Math.ceil(Math.max(d.iy0, p.iy))]
        redrawUi()
      }
      return
    }
    if (tool === 'vertex' && cUi.current) cUi.current.style.cursor = vertHit(p.sx, p.sy) ? 'move' : edgeHit(p.sx, p.sy) ? 'copy' : ''
    if (tool === 'brush' || tool === 'eraser' || ((tool === 'polygon' || tool === 'cut') && poly.current.length)) redrawUi()
  }
  const onUp = () => {
    const d = drag.current
    const mode = d.mode
    d.mode = null
    if (mode === 'paint') {
      insts.current = insts.current.filter((i) => !(i.orig == null && isEmpty(i)))
      for (const i of insts.current) if (d.cow.has(i.uid)) fitInst(i)
      if (d.val === 1) autoFillHoles(d.tgt)
      if (!insts.current.some((i) => i.uid === sel.current)) sel.current = null
      changed()
    } else if (mode === 'vert') {
      if (vert.current) {
        vert.current.drag = null
        if (d.moved) void rasterVert()
        else undoS.current.pop()
      }
    } else if (mode === 'samp') {
      const s = samSession()
      const b = d.box
      d.box = null
      if (d.moved && b && b[2] - b[0] >= 3 && b[3] - b[1] >= 3) s.box = b
      else { s.pts.push([d.ix0, d.iy0]); s.lbl.push(1) }
      redrawUi()
      void runSam()
    }
  }
  const onWheel = (e: React.WheelEvent) => {
    if (!img.current) return
    if (e.ctrlKey || e.metaKey) { setBrush(brush * (e.deltaY < 0 ? 1.15 : 1 / 1.15) + (e.deltaY < 0 ? 1 : 0)); return }
    const p = toImg(e)
    const v = view.current
    const f = Math.exp(-e.deltaY * 0.0015)
    const s = clamp(v.s * f, 0.02, 64)
    setView(s, p.sx - (p.sx - v.tx) * (s / v.s), p.sy - (p.sy - v.ty) * (s / v.s))
  }
  useEffect(() => {
    const c = cUi.current
    if (!c) return
    const prevent = (e: WheelEvent) => e.preventDefault()
    c.addEventListener('wheel', prevent, { passive: false })
    return () => c.removeEventListener('wheel', prevent)
  }, [])

  // ------------------------------------------------------------------ 키보드 (한글 입력 상태에서도 되도록 e.code)
  const keyRef = useRef<(e: KeyboardEvent) => void>(() => {})
  keyRef.current = (e: KeyboardEvent) => {
    if (isTyping(e) || dialogOpen()) return
    if (useStore.getState().jobsOpen || useStore.getState().helpOpen) return
    if (!item.current) {
      // 아직 연 이미지가 없으면 이동만
      if (['KeyD', 'PageDown', 'KeyA', 'PageUp'].includes(e.code) && !e.ctrlKey && !e.metaKey) { e.preventDefault(); void step(e.code === 'KeyA' || e.code === 'PageUp' ? -1 : 1) }
      return
    }
    const ctrl = e.ctrlKey || e.metaKey
    const c = e.code
    const handled = () => { e.preventDefault(); e.stopPropagation() }
    const enter = c === 'Enter' || c === 'NumpadEnter'
    if (ctrl && c === 'KeyZ') { handled(); if (e.shiftKey) redo(); else undo(); return }
    if (ctrl && c === 'KeyY') { handled(); redo(); return }
    if (ctrl && c === 'KeyS') { handled(); void save().then((ok) => ok && toast.success('저장했습니다')); return }
    if (tool === 'sam' && sam.current) {
      if (enter) { handled(); applySam(e.altKey ? 'new' : ctrl ? 'sub' : e.shiftKey ? 'replace' : 'add'); return }
      if (c === 'Escape') { handled(); endSam(); return }
      if (c === 'Backspace') { handled(); samBack(); return }
      if (c === 'Tab') { handled(); samCycle(); return }
    }
    if ((tool === 'polygon' || tool === 'cut') && poly.current.length) {
      if (enter) {
        handled()
        if (tool === 'cut') { const line = poly.current.map(([x, y]) => [x, y]); poly.current = []; redrawUi(); void serverOp('cut', line) } else closePoly(!ctrl)
        return
      }
      if (c === 'Backspace') { handled(); poly.current = poly.current.slice(0, -1); redrawUi(); return }
      if (c === 'Escape') { handled(); poly.current = []; redrawUi(); return }
    }
    if (ctrl) return
    if (/^Digit[1-9]$/.test(c) || /^Numpad[1-9]$/.test(c)) { handled(); setClass(Number(c.slice(-1)) - 1); return }
    const map: Record<string, () => void> = {
      KeyV: () => setTool('select'), KeyB: () => setTool('brush'), KeyE: () => setTool('eraser'), KeyP: () => setTool('polygon'),
      KeyM: () => setTool('wand'), KeyS: () => setTool('sam'), KeyT: () => setTool('vertex'), KeyK: () => setTool('cut'),
      BracketLeft: () => setBrush(brush <= 4 ? brush - 1 : brush / 1.2), BracketRight: () => setBrush(brush < 4 ? brush + 1 : brush * 1.2),
      KeyF: () => fit(), KeyZ: () => zoomTo(selected()), KeyH: () => setFill((v) => !v), KeyO: () => setOutline((v) => !v),
      KeyU: () => { const v = bright === 1 ? BRIGHT_GAIN : 1; setBright(v); lsSet('mr.bright', v) },
      Tab: () => cycle(e.shiftKey ? -1 : 1), KeyN: addNew, Delete: delSel, KeyC: clearSel, KeyG: () => void serverOp('grabcut'),
      KeyJ: () => codeClassOp('to_code'), KeyQ: () => codeClassOp('keep_code'), KeyL: () => codeClassOp('keep_largest'),
      Space: () => void decide('ok', true), KeyX: () => void decide('reject', true), KeyW: () => void decide('pending', false), KeyI: () => void decide('discuss', true), KeyR: () => void toggleExemplar(),
      KeyA: () => void step(-1), KeyD: () => void step(1), PageUp: () => void step(-1), PageDown: () => void step(1),
      Escape: () => (sel.current != null ? select(null) : undefined),
      Backspace: () => delSel(),
    }
    const f = map[c]
    if (f) { handled(); f() }
  }
  useEffect(() => {
    const h = (e: KeyboardEvent) => keyRef.current(e)
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [])

  // ------------------------------------------------------------------ 화면
  const it = stem ? data : null
  const others = Object.entries(viewersAll).filter(([u, s]) => s === stem && u !== me).map(([u]) => u)
  const filter = bright !== 1 ? `brightness(${bright})` : undefined
  const dirtyNow = dirty.current || (it != null && (note || '') !== (it.note || ''))
  const list = visibleStems(useStore.getState())
  const pos = stem ? list.indexOf(stem) : -1
  const activeModel = modelSt?.active ? modelSt.models?.find((m) => m.id === modelSt.active) : null
  return (
    <div className="flex min-h-0 min-w-0 flex-1">
      <div className="flex min-w-0 flex-1 flex-col">
        {/* 도구 */}
        <div className="flex flex-wrap items-center gap-2 border-b border-line bg-panel px-2 py-1.5">
          <div className="flex items-center gap-0.5">
            <button type="button" className="rounded p-1 text-muted hover:bg-hover hover:text-fg" onClick={() => void step(-1)} title="이전 (A)"><ChevronLeft className="size-4" /></button>
            <span className="min-w-20 text-center font-mono text-[11px] text-muted">{pos >= 0 ? `${(pos + 1).toLocaleString('ko-KR')} / ${list.length.toLocaleString('ko-KR')}` : `- / ${list.length}`}</span>
            <button type="button" className="rounded p-1 text-muted hover:bg-hover hover:text-fg" onClick={() => void step(1)} title="다음 (D)"><ChevronRight className="size-4" /></button>
          </div>
          <div className="h-5 w-px bg-line" />
          <div className="flex items-center gap-0.5 rounded-md border border-line bg-bg p-0.5">
            {TOOLS.map((t) => (
              <button key={t.k} type="button" onClick={() => setTool(t.k)} title={`${t.label} (${t.key})`}
                className={cn('flex h-6 items-center gap-1 rounded px-1.5 text-[11px]', tool === t.k ? 'bg-accent text-accent-fg' : 'text-muted hover:bg-hover hover:text-fg')}>
                <t.icon className="size-3.5" /><span className="hidden xl:inline">{t.label}</span><span className="font-mono text-[9px] opacity-60">{t.key}</span>
              </button>
            ))}
          </div>
          {(tool === 'brush' || tool === 'eraser') && (
            <label className="flex items-center gap-1.5 text-[11px] text-muted" title="[ ] 또는 Ctrl+휠">크기
              <input type="range" min={1} max={100} value={Math.min(100, brush)} onChange={(e) => setBrush(Number(e.target.value))} className="w-24" />
              <span className="w-9 font-mono text-fg">{brush}px</span>
            </label>
          )}
          {tool === 'wand' && (
            <label className="flex items-center gap-1.5 text-[11px] text-muted" title="시작점과 밝기 차이 허용치 (0~255)">허용치
              <input type="range" min={1} max={80} value={tol} onChange={(e) => { setTolS(Number(e.target.value)); lsSet('mr.tol', e.target.value) }} className="w-24" />
              <span className="w-6 font-mono text-fg">{tol}</span>
            </label>
          )}
          {tool === 'sam' && (
            <div className="flex items-center gap-2 text-[11px] text-muted">
              <span className="flex items-center gap-1" title={modelSt?.active_reason ?? ''}><Cpu className="size-3.5" />{activeModel?.name ?? (modelSt?.ok === false ? '모델 서버 꺼짐' : '모델 없음')}</span>
              <label className="flex items-center gap-1" title="어두운 이미지는 밝기를 펼쳐 모델에 보냄"><input type="checkbox" checked={norm} onChange={(e) => { setNorm(e.target.checked); lsSet('mr.samNorm', e.target.checked ? 1 : 0) }} />밝기 펼치기</label>
            </div>
          )}
          <div className="h-5 w-px bg-line" />
          <label className="flex items-center gap-1 text-[11px] text-muted" title="새로 그리는 인스턴스의 클래스. 인스턴스를 고른 상태에서 바꾸면 그 인스턴스의 클래스가 바뀝니다 (1~9 = 클래스 0~8)">
            <span className="size-2.5 rounded-sm" style={{ background: classColor(selected()?.cls ?? drawClass) }} />
            <select value={selected()?.cls ?? drawClass} onChange={(e) => setClass(Number(e.target.value))} className="h-6 max-w-40 rounded border border-line bg-panel px-1 text-[11px] text-fg">
              {Object.entries(names).map(([k, v]) => <option key={k} value={k}>{k}: {v}</option>)}
            </select>
          </label>
          <label className="flex items-center gap-1 text-[11px] text-muted" title="이미지를 열 때 그리기 클래스를 그 이미지의 제품코드 클래스로">
            <input type="checkbox" checked={autoClass} onChange={(e) => { setAutoClass(e.target.checked); lsSet('mr.autoClass', e.target.checked ? 1 : 0) }} />제품코드로
          </label>
          <div className="ml-auto flex items-center gap-1">
            <button type="button" className="rounded p-1 text-muted hover:bg-hover hover:text-fg disabled:opacity-30" onClick={undo} disabled={!undoS.current.length} title="되돌리기 (Ctrl+Z)"><Undo2 className="size-3.5" /></button>
            <button type="button" className="rounded p-1 text-muted hover:bg-hover hover:text-fg disabled:opacity-30" onClick={redo} disabled={!redoS.current.length} title="다시 (Ctrl+Shift+Z)"><Redo2 className="size-3.5" /></button>
            <span className={cn('ml-1 w-32 text-right text-[11px]', saving ? 'text-accent' : dirtyNow ? 'text-warn' : 'text-faint')}>
              {saving ? '저장 중…' : dirtyNow ? '● 바뀜 (넘기면 저장)' : '저장됨'}
            </span>
          </div>
        </div>
        {/* 보기 */}
        <div className="flex flex-wrap items-center gap-3 border-b border-line bg-panel px-3 py-1 text-[11px] text-muted">
          <button type="button" onClick={() => setFill(!fill)} className="flex items-center gap-1 hover:text-fg" title="H">{fill ? <Eye className="size-3.5" /> : <EyeOff className="size-3.5" />}채움 <Kbd>H</Kbd></button>
          <label className="flex items-center gap-1"><input type="checkbox" checked={outline} onChange={(e) => setOutline(e.target.checked)} />외곽선 <Kbd>O</Kbd></label>
          <label className="flex items-center gap-1">투명도<input type="range" min={0.05} max={0.9} step={0.05} value={opacity} onChange={(e) => { setOpacity(Number(e.target.value)); lsSet('mr.opacity', e.target.value) }} className="w-16" /></label>
          <span className="h-3 w-px bg-line" />
          <button type="button" onClick={() => { const v = bright === 1 ? BRIGHT_GAIN : 1; setBright(v); lsSet('mr.bright', v) }} className={cn('flex items-center gap-1 hover:text-fg', bright !== 1 && 'text-accent')} title="U"><Sun className="size-3.5" />밝게 <Kbd>U</Kbd></button>
          <label className="flex items-center gap-1">밝기<input type="range" min={0.5} max={5} step={0.1} value={bright} onChange={(e) => { setBright(Number(e.target.value)); lsSet('mr.bright', e.target.value) }} className="w-20" /><span className="w-7 font-mono">{bright.toFixed(1)}</span></label>
          <div className="ml-auto flex items-center gap-2">
            <span ref={zoomEl} className="font-mono">100%</span>
            <button type="button" className="flex items-center gap-1 hover:text-fg" onClick={fit} title="화면 맞춤 (F)"><Maximize className="size-3.5" />맞춤</button>
          </div>
        </div>
        {/* 캔버스 */}
        <div ref={wrap} className="relative min-h-0 flex-1 overflow-hidden bg-canvas" onContextMenu={(e) => e.preventDefault()}>
          <canvas ref={cImg} className="pointer-events-none absolute inset-0" style={{ filter }} />
          <canvas ref={cOv} className="pointer-events-none absolute inset-0" />
          <canvas ref={cUi} onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={onUp}
            onPointerLeave={() => { mouse.current.in = false; if (coordEl.current) coordEl.current.textContent = ''; redrawUi() }} onWheel={onWheel}
            onDoubleClick={() => {
              if (tool === 'polygon') closePoly(true)
              if (tool === 'cut' && poly.current.length >= 2) { const line = poly.current.slice(0, -1).map(([x, y]) => [x, y]); poly.current = []; redrawUi(); void serverOp('cut', line) }
            }}
            className={cn('absolute inset-0 touch-none', tool === 'select' ? 'cursor-default' : tool === 'brush' || tool === 'eraser' ? 'cursor-none' : 'cursor-crosshair')} />
          {!stem && (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 bg-bg text-sm text-muted">
              <div>왼쪽 목록에서 이미지를 고르세요</div>
              <div className="text-xs text-faint">또는 <Kbd>D</Kbd> 로 첫 이미지부터</div>
              <button type="button" className="mt-2 text-xs text-accent hover:underline" onClick={() => void step(1)}>첫 이미지 열기</button>
            </div>
          )}
          {loading && <div className="absolute inset-0 grid place-items-center bg-black/30"><Spinner className="size-6 text-white" /></div>}
          {loadErr && <div className="absolute inset-0 grid place-items-center p-8 text-center text-sm text-err">{loadErr}</div>}
          <div className="pointer-events-none absolute top-2 left-2 flex flex-col items-start gap-1">
            {others.length > 0 && (
              <div className="flex items-center gap-1.5 rounded-md bg-warn/90 px-2 py-1 text-[11px] font-medium text-black">
                <Users className="size-3.5" />{others.join(', ')} 님도 이 이미지를 보고 있습니다
              </div>
            )}
            {stem && busyStems.has(stem) && (
              <div className="flex items-center gap-1.5 rounded-md bg-accent/90 px-2 py-1 text-[11px] font-medium text-white">
                <Spinner className="size-3 text-white" />자동 라벨이 이 이미지를 계산하고 있습니다
              </div>
            )}
            {opBusy && <div className="flex items-center gap-1.5 rounded-md bg-black/75 px-2 py-1 text-[11px] text-white"><Spinner className="size-3 text-white" />{opBusy}…</div>}
          </div>
          {tool === 'sam' && (
            <div className="absolute bottom-3 left-1/2 flex -translate-x-1/2 items-center gap-1.5 rounded-lg border border-white/10 bg-black/80 px-2 py-1.5 text-[11px] whitespace-nowrap text-white/90 shadow-xl">
              <Sparkles className="size-3.5 text-cyan-300" />
              {!samUi ? <span className="text-white/60">왼쪽 클릭 포함 · 오른쪽 클릭 제외 · 드래그 상자</span> : samUi.busy ? <><Spinner className="size-3 text-white" />계산 중</> : !samUi.has ? <span className="text-white/60">제안 없음</span> : (
                <>
                  {samUi.n > 1 && <button type="button" className="rounded bg-white/10 px-1.5 py-0.5 hover:bg-white/20" onClick={samCycle}>후보 {samUi.pick + 1}/{samUi.n} <span className="font-mono opacity-60">Tab</span></button>}
                  <SamBtn onClick={() => applySam('add')} k="Enter">{selected() ? '더하기' : '새 인스턴스'}</SamBtn>
                  <SamBtn onClick={() => applySam('sub')} k="Ctrl+Enter" disabled={!selected()}>빼기</SamBtn>
                  <SamBtn onClick={() => applySam('replace')} k="Shift+Enter" disabled={!selected()}>교체</SamBtn>
                  {selected() && <SamBtn onClick={() => applySam('new')} k="Alt+Enter">새로</SamBtn>}
                  <button type="button" className="rounded px-1.5 py-0.5 text-white/60 hover:bg-white/10 hover:text-white" onClick={endSam}>취소 <span className="font-mono opacity-60">Esc</span></button>
                  {samUi.ms != null && <span className="font-mono text-white/40">{Math.round(samUi.ms)}ms</span>}
                </>
              )}
            </div>
          )}
        </div>
        <div className="flex items-center gap-4 border-t border-line bg-panel px-3 py-1 text-[11px] text-faint">
          <span className="truncate text-muted">{HINT[tool]}</span>
          <span ref={coordEl} className="ml-auto shrink-0 font-mono" />
          <span className="shrink-0 font-mono">{dim.current.W ? `${dim.current.W}×${dim.current.H}` : ''}</span>
        </div>
      </div>
      <Inspector
        pid={pid} data={it} insts={insts.current} sel={sel.current} multi={multi.current} names={names} note={note} setNote={setNote}
        onSelect={(uid, add) => select(uid, { zoom: !add, add })} onClass={(uid, cls) => { select(uid); setClass(cls) }}
        onDelete={(uid) => { select(uid); delSel() }} onNew={addNew} onMerge={mergeSel} onOp={(op) => void serverOp(op)} onCut={() => setTool('cut')}
        onCodeClass={codeClassOp} onDecide={(s, adv) => void decide(s, adv)} onExemplar={() => void toggleExemplar()}
        onRevert={() => void revert()} onClearAuto={() => void clearAuto()} opBusy={opBusy}
        autoFill={autoFill} setAutoFill={setAutoFill}
        onCode={async (code, reset) => {
          const cur = item.current
          if (!cur) return
          try {
            const r = await api.patchItem(pid, cur.stem, reset ? { code_reset: true } : { code })
            useStore.getState().mergeRows([r.row])
            lastUpd.current = toRow(r.row).upd
            const nit = { ...cur, code: r.code, code_changed: r.code !== cur.orig_code }
            item.current = nit
            setData(nit)
            if (autoClass) { const c = codeClass(r.code); if (c != null) setDrawClassS(c) }
            toast.success(`제품코드: ${r.code}`)
          } catch (e) { toast.error((e as Error).message) }
        }}
        onOpenStem={(s) => void openOther(s)}
      />
    </div>
  )
}

function SamBtn({ children, onClick, k, disabled }: { children: React.ReactNode; onClick: () => void; k: string; disabled?: boolean }) {
  return (
    <button type="button" onClick={onClick} disabled={disabled} className="rounded bg-white/10 px-1.5 py-0.5 font-medium hover:bg-white/20 disabled:opacity-30">
      {children} <span className="font-mono text-[9px] opacity-60">{k}</span>
    </button>
  )
}
