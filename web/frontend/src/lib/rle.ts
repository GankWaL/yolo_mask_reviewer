// COCO 압축 RLE (pycocotools 와 같은 형식) — 서버 mrweb/rle.py 와 같은 규칙.
// 마스크는 bbox 로컬, 크기 [h, w], 열 우선. 화면에서는 행 우선 Uint8Array(w*h, 0/1)로 다룬다.

export function decodeCounts(s: string): number[] {
  const cnts: number[] = []
  let p = 0
  while (p < s.length) {
    let x = 0
    let k = 0
    let more = true
    while (more) {
      if (p >= s.length) throw new Error('RLE 문자열이 중간에 끝났습니다')
      const c = s.charCodeAt(p) - 48
      x |= (c & 0x1f) << (5 * k)
      more = (c & 0x20) !== 0
      p++
      k++
      if (!more && (c & 0x10)) x |= -1 << (5 * k)
    }
    if (cnts.length > 2) x += cnts[cnts.length - 2]
    cnts.push(x)
  }
  return cnts
}

export function encodeCounts(cnts: number[]): string {
  let out = ''
  for (let i = 0; i < cnts.length; i++) {
    let x = cnts[i] - (i > 2 ? cnts[i - 2] : 0)
    let more = true
    while (more) {
      let c = x & 0x1f
      x >>= 5
      more = c & 0x10 ? x !== -1 : x !== 0
      if (more) c |= 0x20
      out += String.fromCharCode(c + 48)
    }
  }
  return out
}

/** 압축 RLE → 행 우선 비트맵 */
export function decodeMask(s: string, h: number, w: number): Uint8Array {
  const cnts = decodeCounts(s)
  const out = new Uint8Array(w * h)
  let i = 0
  let v = 0
  for (const c of cnts) {
    if (v) {
      for (let j = i; j < i + c && j < w * h; j++) {
        const col = Math.floor(j / h)
        const row = j - col * h
        out[row * w + col] = 1
      }
    }
    i += c
    v ^= 1
  }
  return out
}

/** 행 우선 비트맵 → 압축 RLE (열 우선으로 훑음) */
export function encodeMask(bits: Uint8Array, h: number, w: number): string {
  const cnts: number[] = []
  let cur = 0
  let run = 0
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) {
      const v = bits[y * w + x] ? 1 : 0
      if (v === cur) run++
      else {
        cnts.push(run)
        cur = v
        run = 1
      }
    }
  }
  cnts.push(run)
  return encodeCounts(cnts)
}

export function areaOf(s: string): number {
  const c = decodeCounts(s)
  let a = 0
  for (let i = 1; i < c.length; i += 2) a += c[i]
  return a
}

/** 비트맵의 꽉 맞는 상자 [x0, y0, x1, y1) — 비었으면 null */
export function tightBox(bits: Uint8Array, w: number, h: number): [number, number, number, number] | null {
  let x0 = w, y0 = h, x1 = -1, y1 = -1
  for (let y = 0; y < h; y++) {
    const row = y * w
    for (let x = 0; x < w; x++) {
      if (bits[row + x]) {
        if (x < x0) x0 = x
        if (x > x1) x1 = x
        if (y < y0) y0 = y
        y1 = y
      }
    }
  }
  return x1 < 0 ? null : [x0, y0, x1 + 1, y1 + 1]
}

/** 외곽선 화소 (4-이웃 중 하나라도 배경) */
export function edgeMask(bits: Uint8Array, w: number, h: number): Uint8Array {
  const e = new Uint8Array(w * h)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x
      if (!bits[i]) continue
      if (x === 0 || y === 0 || x === w - 1 || y === h - 1 || !bits[i - 1] || !bits[i + 1] || !bits[i - w] || !bits[i + w]) e[i] = 1
    }
  }
  return e
}

export function hexToRgb(hex: string): [number, number, number] {
  const n = parseInt(hex.slice(1), 16)
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255]
}
