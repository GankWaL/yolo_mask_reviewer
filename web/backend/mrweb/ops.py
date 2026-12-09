"""편집기의 인스턴스 연산 (GUI 와 같은 mask_reviewer.maskops 함수). 화면은 상자 로컬 RLE 를 보내고 받는다.

브러시·지우개·폴리곤·완드는 화면에서 바로 하고, 여기서는 OpenCV 가 필요한 연산만 한다:
grabcut(이미지 필요) · fill_holes · keep_largest · smooth · split · cut · contours(꼭짓점 편집용 외곽선)
· polys(고친 꼭짓점으로 다시 채우기 — 원래 마스크의 관통 구멍은 그대로 둔다).
"""
from __future__ import annotations

import numpy as np
from fastapi import HTTPException

from mask_reviewer import maskops

from . import imgcache, labels, rle

VERTEX_EPS = 1.2       # 꼭짓점 편집용 외곽선 단순화 (px) — GUI 와 같음
GC_PAD = 25 + 20 + 2   # grabcut_refine 의 margin + band (+여유)


def run(ds, stem: str, op: str, inst: dict, line=None, k: int = 3, polys=None) -> dict:
    if not inst or not inst.get("rle"):
        raise HTTPException(400, "마스크가 없는 인스턴스입니다")
    m = labels.local_mask(inst)
    x, y = int(inst["x"]), int(inst["y"])

    def one(mask, ox=x, oy=y):
        p = rle.pack_local(mask, ox, oy)
        return {"masks": [p] if p else []}

    if op == "fill_holes":
        return one(maskops.fill_holes(m))
    if op == "keep_largest":
        return one(maskops.keep_largest(m))
    if op == "smooth":
        pad = k + 2
        mm = maskops.smooth(np.pad(m, pad), k)
        return one(mm, x - pad, y - pad)
    if op == "split":
        parts = maskops.split_components(m, min_area=16.0)
        return {"masks": [p for p in (rle.pack_local(c, x, y) for c in parts) if p]}
    if op == "cut":
        if not line or len(line) < 2:
            raise HTTPException(400, "자르기 선은 점 2개 이상입니다")
        pts = np.asarray(line, np.float64) - np.array([x, y], np.float64)
        parts = maskops.cut_mask(m, pts, thickness=3)
        return {"masks": [p for p in (rle.pack_local(c, x, y) for c in parts) if p]}
    if op == "contours":
        polys = []
        for c in maskops.mask_contours(m, min_area=4.0):
            poly = maskops.simplify(c, VERTEX_EPS)
            if len(poly) >= 3:
                polys.append((np.asarray(poly, np.float64) + np.array([x, y], np.float64)).round(2).tolist())
        return {"polys": polys}
    if op == "polys":
        ps = [np.asarray(q, np.float64) for q in (polys or []) if len(q) >= 3]
        if not ps:
            return {"masks": []}
        W, H = imgcache.size(ds.image_path(stem))
        allp = np.concatenate(ps)
        x0 = int(max(0, min(np.floor(allp[:, 0].min()), x)))
        y0 = int(max(0, min(np.floor(allp[:, 1].min()), y)))
        x1 = int(min(W, max(np.ceil(allp[:, 0].max()) + 1, x + m.shape[1])))
        y1 = int(min(H, max(np.ceil(allp[:, 1].max()) + 1, y + m.shape[0])))
        out = np.zeros((y1 - y0, x1 - x0), bool)
        for q in ps:
            maskops.fill_polygon(out, q - np.array([x0, y0]), True)
        holes = maskops.fill_holes(m) & ~m               # 원래 마스크의 구멍
        if holes.any():
            hy, hx = np.nonzero(holes)
            hy, hx = hy + y - y0, hx + x - x0
            ok = (hy >= 0) & (hx >= 0) & (hy < out.shape[0]) & (hx < out.shape[1])
            out[hy[ok], hx[ok]] = False
        return one(out, x0, y0)
    if op == "grabcut":
        img = imgcache.bgr(ds.image_path(stem))
        H, W = img.shape[:2]
        cx0, cy0 = max(0, x - GC_PAD), max(0, y - GC_PAD)
        cx1, cy1 = min(W, x + m.shape[1] + GC_PAD), min(H, y + m.shape[0] + GC_PAD)
        sub = np.zeros((cy1 - cy0, cx1 - cx0), bool)
        ax0, ay0 = max(x, 0), max(y, 0)
        ax1, ay1 = min(x + m.shape[1], W), min(y + m.shape[0], H)
        sub[ay0 - cy0:ay1 - cy0, ax0 - cx0:ax1 - cx0] = m[ay0 - y:ay1 - y, ax0 - x:ax1 - x]
        out = maskops.grabcut_refine(np.ascontiguousarray(img[cy0:cy1, cx0:cx1]), sub)
        return one(out, cx0, cy0)
    raise HTTPException(400, f"모르는 연산: {op}")
