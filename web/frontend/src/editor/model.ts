// 편집기 인스턴스 모델 (dxr-data-hub 결함 편집기와 같은 방식):
// 인스턴스마다 자기 상자 크기의 비트맵(행 우선 0/1)을 들고, 칠하면 상자를 키운다.
// 저장할 때 꽉 맞는 상자로 잘라 COCO 압축 RLE 로 보낸다. 손대지 않은 인스턴스는 받은 값을 그대로 돌려보낸다.
import { decodeMask, edgeMask, encodeMask, hexToRgb, tightBox } from '../lib/rle'
import type { InstRow } from '../types'

export interface Inst {
  uid: number
  cls: number
  x: number
  y: number
  w: number
  h: number
  bits: Uint8Array
  rev: number                    // 0 = 불러온 그대로
  orig: InstRow | null
}

/** [x0, y0, x1, y1) 이미지 좌표 */
export type Box = [number, number, number, number]
export interface Region { x: number; y: number; w: number; h: number; bits: Uint8Array }

let uidSeq = 1

export function fromRow(m: InstRow): Inst {
  return { uid: uidSeq++, cls: m.cls, x: m.x, y: m.y, w: m.w, h: m.h, bits: decodeMask(m.rle, m.h, m.w), rev: 0, orig: { ...m } }
}

export function newInst(cls: number): Inst {
  return { uid: uidSeq++, cls, x: 0, y: 0, w: 0, h: 0, bits: new Uint8Array(0), rev: 1, orig: null }
}

export function fromRegion(cls: number, r: Region): Inst {
  const i: Inst = { uid: uidSeq++, cls, x: r.x, y: r.y, w: r.w, h: r.h, bits: r.bits.slice(), rev: 1, orig: null }
  fitInst(i)
  return i
}

// 비트맵에서 계산하는 값(면적·꽉 맞는 상자)은 같은 비트맵·rev 이면 다시 세지 않는다
const statCache = new WeakMap<Uint8Array, { rev: number; w: number; area: number; tb: Box | null }>()
function stat(i: Inst) {
  const b = i.bits
  const hit = statCache.get(b)
  if (hit && hit.rev === i.rev && hit.w === i.w) return hit
  let a = 0
  for (let k = 0; k < b.length; k++) a += b[k]
  const tb = a ? tightBox(b, i.w, i.h) : null
  const v = { rev: i.rev, w: i.w, area: a, tb: tb as Box | null }
  statCache.set(b, v)
  return v
}

export const areaOf = (i: Inst) => (i.w > 0 ? stat(i).area : 0)

/** 마스크에 꽉 맞는 상자. 빈 마스크는 null */
export function boxOf(i: Inst): Box | null {
  if (i.w <= 0) return null
  const tb = stat(i).tb
  return tb ? [i.x + tb[0], i.y + tb[1], i.x + tb[2], i.y + tb[3]] : null
}

export const inBox = (b: Box | null, x: number, y: number) => !!b && x >= b[0] && y >= b[1] && x < b[2] && y < b[3]

/** 비트맵 틀을 마스크에 꽉 맞게 줄인다 */
export function fitInst(i: Inst) {
  if (i.w <= 0) return
  const tb = tightBox(i.bits, i.w, i.h)
  if (!tb) { i.w = 0; i.h = 0; i.bits = new Uint8Array(0); return }
  const [x0, y0, x1, y1] = tb
  if (x0 === 0 && y0 === 0 && x1 === i.w && y1 === i.h) return
  const w = x1 - x0, h = y1 - y0
  const nb = new Uint8Array(w * h)
  for (let y = 0; y < h; y++) nb.set(i.bits.subarray((y + y0) * i.w + x0, (y + y0) * i.w + x1), y * w)
  i.x += x0; i.y += y0; i.w = w; i.h = h; i.bits = nb
}

/** 막힌 구멍 채우기 (서버 fill_holes 와 같은 결과 — 바깥과 4-이웃으로 이어지지 않은 빈 칸을 칠한다).
 *  i.bits 를 그 자리에서 고친다 (부르는 쪽에서 복사해 둘 것). 채운 px 수 반환 */
export function fillHoles(i: Inst): number {
  const { w, h, bits } = i
  if (w < 3 || h < 3) return 0
  const out = new Uint8Array(w * h)            // 1 = 바깥과 이어진 빈 칸
  const st: number[] = []
  const seed = (k: number) => { if (!bits[k] && !out[k]) { out[k] = 1; st.push(k) } }
  for (let x = 0; x < w; x++) { seed(x); seed((h - 1) * w + x) }
  for (let y = 0; y < h; y++) { seed(y * w); seed(y * w + w - 1) }
  while (st.length) {
    const k = st.pop()!
    const x = k % w
    if (x > 0) seed(k - 1)
    if (x < w - 1) seed(k + 1)
    if (k >= w) seed(k - w)
    if (k < (h - 1) * w) seed(k + w)
  }
  let n = 0
  for (let k = 0; k < bits.length; k++) if (!bits[k] && !out[k]) { bits[k] = 1; n++ }
  return n
}

export function regionFromRle(c: { x: number; y: number; w: number; h: number; rle: string }): Region {
  return { x: c.x, y: c.y, w: c.w, h: c.h, bits: decodeMask(c.rle, c.h, c.w) }
}

export function isEmpty(i: Inst): boolean {
  if (i.w <= 0) return true
  for (let k = 0; k < i.bits.length; k++) if (i.bits[k]) return false
  return true
}

export function toSave(i: Inst): InstRow | null {
  if (i.rev === 0 && i.orig) return { ...i.orig, cls: i.cls }
  const tb = i.w > 0 ? tightBox(i.bits, i.w, i.h) : null
  if (!tb) return null
  const [x0, y0, x1, y1] = tb
  const w = x1 - x0, h = y1 - y0
  const sub = new Uint8Array(w * h)
  for (let y = 0; y < h; y++) sub.set(i.bits.subarray((y + y0) * i.w + x0, (y + y0) * i.w + x1), y * w)
  return { cls: i.cls, x: i.x + x0, y: i.y + y0, w, h, rle: encodeMask(sub, h, w) }
}

/** [x0,x1)×[y0,y1) 이 비트맵 안에 들어오게 상자를 키운다 (여유 32px, 이미지 밖으로는 안 나감) */
export function growTo(i: Inst, x0: number, y0: number, x1: number, y1: number, W: number, H: number) {
  if (i.w > 0 && x0 >= i.x && y0 >= i.y && x1 <= i.x + i.w && y1 <= i.y + i.h) return
  const M = 32
  const empty = i.w <= 0 || i.h <= 0
  const nx0 = Math.max(0, Math.min(empty ? x0 : i.x, x0 - M))
  const ny0 = Math.max(0, Math.min(empty ? y0 : i.y, y0 - M))
  const nx1 = Math.min(W, Math.max(empty ? x1 : i.x + i.w, x1 + M))
  const ny1 = Math.min(H, Math.max(empty ? y1 : i.y + i.h, y1 + M))
  const nw = nx1 - nx0, nh = ny1 - ny0
  const nb = new Uint8Array(nw * nh)
  if (!empty) for (let y = 0; y < i.h; y++) nb.set(i.bits.subarray(y * i.w, y * i.w + i.w), (y + i.y - ny0) * nw + (i.x - nx0))
  i.x = nx0; i.y = ny0; i.w = nw; i.h = nh; i.bits = nb
}

/** 원 하나 찍기. val=1 칠하기, 0 지우기. 바뀌었으면 true */
export function stamp(i: Inst, cx: number, cy: number, r: number, val: 0 | 1, W: number, H: number): boolean {
  let x0: number, y0: number, x1: number, y1: number
  const single = r < 0.75
  if (single) { x0 = Math.floor(cx); y0 = Math.floor(cy); x1 = x0 + 1; y1 = y0 + 1 } else {
    x0 = Math.floor(cx - r); y0 = Math.floor(cy - r); x1 = Math.ceil(cx + r); y1 = Math.ceil(cy + r)
  }
  x0 = Math.max(0, x0); y0 = Math.max(0, y0); x1 = Math.min(W, x1); y1 = Math.min(H, y1)
  if (x1 <= x0 || y1 <= y0) return false
  if (val) growTo(i, x0, y0, x1, y1, W, H)
  else {
    if (i.w <= 0) return false
    x0 = Math.max(x0, i.x); y0 = Math.max(y0, i.y); x1 = Math.min(x1, i.x + i.w); y1 = Math.min(y1, i.y + i.h)
    if (x1 <= x0 || y1 <= y0) return false
  }
  const b = i.bits
  const r2 = r * r
  let changed = false
  for (let py = y0; py < y1; py++) {
    const dy = py + 0.5 - cy
    const row = (py - i.y) * i.w - i.x
    for (let px = x0; px < x1; px++) {
      const dx = px + 0.5 - cx
      if (single || dx * dx + dy * dy <= r2) {
        if (b[row + px] !== val) { b[row + px] = val; changed = true }
      }
    }
  }
  return changed
}

export function strokeSeg(i: Inst, ax: number, ay: number, bx: number, by: number, r: number, val: 0 | 1, W: number, H: number): boolean {
  const d = Math.hypot(bx - ax, by - ay)
  const step = Math.max(0.5, r * 0.45)
  const n = Math.max(1, Math.ceil(d / step))
  let ch = false
  for (let k = 0; k <= n; k++) {
    const t = k / n
    ch = stamp(i, ax + (bx - ax) * t, ay + (by - ay) * t, r, val, W, H) || ch
  }
  return ch
}

/** 다각형 → 영역 (화소 중심이 안에 있으면 채움, 짝홀 규칙) */
export function polygonRegion(pts: [number, number][], W: number, H: number): Region | null {
  if (pts.length < 3) return null
  let minx = Infinity, miny = Infinity, maxx = -Infinity, maxy = -Infinity
  for (const [x, y] of pts) { minx = Math.min(minx, x); miny = Math.min(miny, y); maxx = Math.max(maxx, x); maxy = Math.max(maxy, y) }
  const x0 = Math.max(0, Math.floor(minx)), y0 = Math.max(0, Math.floor(miny))
  const x1 = Math.min(W, Math.ceil(maxx)), y1 = Math.min(H, Math.ceil(maxy))
  const w = x1 - x0, h = y1 - y0
  if (w <= 0 || h <= 0) return null
  const bits = new Uint8Array(w * h)
  const n = pts.length
  for (let py = y0; py < y1; py++) {
    const cy = py + 0.5
    const xs: number[] = []
    for (let k = 0; k < n; k++) {
      const [ax, ay] = pts[k]
      const [bx, by] = pts[(k + 1) % n]
      if ((ay > cy) !== (by > cy)) xs.push(ax + ((cy - ay) * (bx - ax)) / (by - ay))
    }
    xs.sort((a, b) => a - b)
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const sx = Math.max(x0, Math.ceil(xs[k] - 0.5))
      const ex = Math.min(x1, Math.ceil(xs[k + 1] - 0.5))
      for (let px = sx; px < ex; px++) bits[(py - y0) * w + (px - x0)] = 1
    }
  }
  return { x: x0, y: y0, w, h, bits }
}

/** 완드(밝기): 시작점과 밝기 차이가 tol 이하인 4-연결 영역 (반경 radius 안) */
export function wandRegion(gray: Uint8Array, W: number, H: number, sx: number, sy: number, tol: number, radius: number): Region | null {
  sx = Math.floor(sx); sy = Math.floor(sy)
  if (sx < 0 || sy < 0 || sx >= W || sy >= H) return null
  const x0 = Math.max(0, sx - radius), y0 = Math.max(0, sy - radius)
  const x1 = Math.min(W, sx + radius + 1), y1 = Math.min(H, sy + radius + 1)
  const w = x1 - x0, h = y1 - y0
  const bits = new Uint8Array(w * h)
  const seed = gray[sy * W + sx]
  const lo = seed - tol, hi = seed + tol
  const stack = [sx - x0 + (sy - y0) * w]
  bits[stack[0]] = 1
  while (stack.length) {
    const p = stack.pop()!
    const lx = p % w, ly = (p - lx) / w
    const nb = [[lx - 1, ly], [lx + 1, ly], [lx, ly - 1], [lx, ly + 1]]
    for (const [nx, ny] of nb) {
      if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue
      const q = ny * w + nx
      if (bits[q]) continue
      const v = gray[(ny + y0) * W + nx + x0]
      if (v >= lo && v <= hi) { bits[q] = 1; stack.push(q) }
    }
  }
  return { x: x0, y: y0, w, h, bits }
}

/** 영역을 인스턴스에 더하거나(add) 뺀다. 바뀌었으면 true */
export function applyRegion(i: Inst, reg: Region, add: boolean, W: number, H: number): boolean {
  if (add) growTo(i, reg.x, reg.y, reg.x + reg.w, reg.y + reg.h, W, H)
  if (i.w <= 0) return false
  let ch = false
  const b = i.bits
  for (let y = 0; y < reg.h; y++) {
    const iy = reg.y + y - i.y
    if (iy < 0 || iy >= i.h) continue
    for (let x = 0; x < reg.w; x++) {
      if (!reg.bits[y * reg.w + x]) continue
      const ix = reg.x + x - i.x
      if (ix < 0 || ix >= i.w) continue
      const k = iy * i.w + ix
      const v = add ? 1 : 0
      if (b[k] !== v) { b[k] = v; ch = true }
    }
  }
  return ch
}

/** 두 인스턴스 합치기 (a 에 b 를 더한 새 인스턴스) */
export function unionInst(a: Inst, b: Inst, W: number, H: number): Inst {
  const n: Inst = { ...a, bits: a.bits.slice(), rev: a.rev + 1 }
  applyRegion(n, { x: b.x, y: b.y, w: b.w, h: b.h, bits: b.bits }, true, W, H)
  fitInst(n)
  return n
}

/** (px, py) 를 덮는 인스턴스 중 가장 작은 것 */
export function hitTest(insts: Inst[], px: number, py: number): Inst | null {
  let best: Inst | null = null
  let bestA = Infinity
  const ix = Math.floor(px), iy = Math.floor(py)
  for (const i of insts) {
    if (ix < i.x || iy < i.y || ix >= i.x + i.w || iy >= i.y + i.h) continue
    if (!i.bits[(iy - i.y) * i.w + (ix - i.x)]) continue
    const a = areaOf(i)
    if (a < bestA) { best = i; bestA = a }
  }
  return best
}

/** 이미지 중심에서 마스크까지 거리 (덮으면 0) — 제품코드 마스크만(Q)에서 중앙 마스크 고르기 */
export function centerDistance(i: Inst, W: number, H: number): number {
  const cx = W / 2, cy = H / 2
  if (i.w <= 0) return Infinity
  let best = Infinity
  for (let y = 0; y < i.h; y++) {
    for (let x = 0; x < i.w; x++) {
      if (!i.bits[y * i.w + x]) continue
      const d = Math.hypot(i.x + x + 0.5 - cx, i.y + y + 0.5 - cy)
      if (d < best) best = d
    }
  }
  return best < 1 ? 0 : best
}

/** 인스턴스 겉모습 (클래스 색 반투명 채움 + 진한 외곽선) */
const overlayCache = new Map<number, { key: string; bits: Uint8Array; canvas: HTMLCanvasElement }>()
export function overlay(i: Inst, color: string, fill: number, outline: boolean): HTMLCanvasElement | null {
  if (i.w <= 0 || i.h <= 0) return null
  const key = `${i.rev}|${i.w}x${i.h}|${color}|${fill}|${outline}`
  const hit = overlayCache.get(i.uid)
  if (hit && hit.key === key && hit.bits === i.bits) return hit.canvas
  const c = hit?.canvas ?? document.createElement('canvas')
  c.width = i.w
  c.height = i.h
  const ctx = c.getContext('2d')!
  const im = ctx.createImageData(i.w, i.h)
  const [r, g, b] = hexToRgb(color)
  const e = outline ? edgeMask(i.bits, i.w, i.h) : null
  const fa = Math.round(fill * 255)
  for (let k = 0; k < i.bits.length; k++) {
    if (!i.bits[k]) continue
    const o = k * 4
    im.data[o] = r; im.data[o + 1] = g; im.data[o + 2] = b
    im.data[o + 3] = e && e[k] ? 255 : fa
  }
  ctx.putImageData(im, 0, 0)
  overlayCache.set(i.uid, { key, bits: i.bits, canvas: c })
  if (overlayCache.size > 4000) overlayCache.clear()
  return c
}

/** 영역 미리보기 (SAM 제안) */
export function regionCanvas(r: Region, color: string, fill: number): HTMLCanvasElement {
  const c = document.createElement('canvas')
  c.width = r.w
  c.height = r.h
  const ctx = c.getContext('2d')!
  const im = ctx.createImageData(r.w, r.h)
  const [cr, cg, cb] = hexToRgb(color)
  const e = edgeMask(r.bits, r.w, r.h)
  for (let k = 0; k < r.bits.length; k++) {
    if (!r.bits[k]) continue
    const o = k * 4
    im.data[o] = cr; im.data[o + 1] = cg; im.data[o + 2] = cb
    im.data[o + 3] = e[k] ? 255 : Math.round(fill * 255)
  }
  ctx.putImageData(im, 0, 0)
  return c
}

/** 되돌리기용 스냅숏: 인스턴스 객체는 복사, 비트맵은 공유 (칠하기 전에 대상 비트맵을 복사해 쓰므로 안전) */
export function snapshot(insts: Inst[]): Inst[] {
  return insts.map((i) => ({ ...i }))
}
