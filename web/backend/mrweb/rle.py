"""COCO 압축 RLE (pycocotools 와 같은 형식, dxr-data-hub forge/rle.py 와 같은 규칙).

마스크는 상자 로컬(크기 [h, w]), 열 우선으로 훑는다. 화면(frontend/src/lib/rle.ts)과 같은 형식이라 그대로 주고받는다.
"""
from __future__ import annotations

import numpy as np


def decode_counts(s: str) -> list[int]:
    cnts: list[int] = []
    p, n = 0, len(s)
    while p < n:
        x = k = 0
        more = True
        while more:
            if p >= n:
                raise ValueError("RLE 문자열이 중간에 끝났습니다")
            c = ord(s[p]) - 48
            if c < 0 or c > 63:
                raise ValueError("RLE 문자열에 쓸 수 없는 문자가 있습니다")
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(cnts) > 2:
            x += cnts[-2]
        if x < 0:
            raise ValueError("RLE 문자열이 깨졌습니다")
        cnts.append(x)
    return cnts


def encode_counts(cnts) -> str:
    out = []
    for i, c in enumerate(cnts):
        x = int(c) - (int(cnts[i - 2]) if i > 2 else 0)
        more = True
        while more:
            ch = x & 0x1F
            x >>= 5
            more = (x != -1) if (ch & 0x10) else (x != 0)
            if more:
                ch |= 0x20
            out.append(chr(ch + 48))
    return "".join(out)


def counts_to_mask(cnts, h: int, w: int) -> np.ndarray:
    if sum(cnts) != h * w:
        raise ValueError(f"RLE 크기가 상자와 맞지 않습니다 ({sum(cnts)} != {h}×{w})")
    vals = np.zeros(len(cnts), np.uint8)
    vals[1::2] = 1
    flat = np.repeat(vals, np.asarray(cnts, dtype=np.int64))
    return np.ascontiguousarray(flat.reshape(w, h).T.astype(bool))


def mask_to_counts(m: np.ndarray) -> list[int]:
    flat = np.ascontiguousarray(np.asarray(m, bool).T).ravel()
    if flat.size == 0:
        return [0]
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    runs = np.diff(np.concatenate(([0], change, [flat.size]))).tolist()
    if flat[0]:
        runs = [0] + runs
    return runs


def decode(s: str, h: int, w: int) -> np.ndarray:
    return counts_to_mask(decode_counts(s), h, w)


def encode(m: np.ndarray) -> str:
    return encode_counts(mask_to_counts(m))


def tight_box(m: np.ndarray) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1) — x1, y1 은 끝(미포함). 비었으면 None."""
    rows = np.flatnonzero(m.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(m.any(axis=0))
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def pack_local(m: np.ndarray, ox: int = 0, oy: int = 0) -> dict | None:
    """bool 마스크 → 꽉 맞는 상자 + RLE {x, y, w, h, rle, area} (ox, oy 는 m 의 이미지 좌표 원점). 비면 None."""
    tb = tight_box(m)
    if tb is None:
        return None
    x0, y0, x1, y1 = tb
    sub = m[y0:y1, x0:x1]
    return {"x": ox + x0, "y": oy + y0, "w": x1 - x0, "h": y1 - y0, "rle": encode(sub), "area": int(sub.sum())}
