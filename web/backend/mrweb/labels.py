"""YOLO-seg 라벨 텍스트 ↔ 화면용 인스턴스(상자 로컬 RLE).

mask_reviewer.dataset 과 같은 결과를 내되 이미지 전체 크기 마스크를 만들지 않는다 (2856×2848 이미지에서도 가볍게):
- 읽기: 폴리곤을 상자 안에서만 채운다 — maskops.polygon_to_mask 처럼 좌표를 반올림한 뒤 cv2.fillPoly (짝홀, 다리 폴리곤의 구멍 유지).
- 쓰기: 상자 로컬 마스크에서 윤곽을 잡아 원점만 더한다 — Dataset.instances_to_text 와 같은 단순화·구멍 규칙.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from mask_reviewer import maskops

from . import rle


def parse_local(text: str, W: int, H: int) -> list[dict]:
    """라벨 텍스트 → [{cls, x, y, w, h, rle, area}] (빈 인스턴스는 뺀다)."""
    out = []
    for line in (text or "").splitlines():
        r = maskops.parse_yolo_line(line, W, H)
        if r is None:
            continue
        cls, pts = r
        if len(pts) < 3:
            continue
        ip = np.round(pts).astype(np.int32)
        x0, y0 = max(0, int(ip[:, 0].min())), max(0, int(ip[:, 1].min()))
        x1, y1 = min(W, int(ip[:, 0].max()) + 1), min(H, int(ip[:, 1].max()) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [ip - np.array([x0, y0], np.int32)], 1)
        p = rle.pack_local(m.astype(bool), x0, y0)
        if p is not None:
            p["cls"] = int(cls)
            out.append(p)
    return out


def local_mask(inst: dict) -> np.ndarray:
    return rle.decode(inst["rle"], int(inst["h"]), int(inst["w"]))


def inst_line(cls: int, m: np.ndarray, ox: int, oy: int, W: int, H: int, keep_holes: bool,
              eps: float, min_area: float) -> str | None:
    """상자 로컬 마스크 하나 → YOLO 줄 (가장자리 윤곽이 잘리지 않게 1px 덧대어 잡는다)."""
    pad = np.pad(np.asarray(m, bool), 1)
    poly = maskops.mask_to_polygon_holes(pad, eps, min_area) if keep_holes else maskops.mask_to_polygon(pad, eps, min_area)
    if poly is None:
        return None
    poly = poly + np.array([ox - 1, oy - 1], np.float64)
    return maskops.yolo_line(cls, poly, W, H)


def to_text(instances: list[dict], W: int, H: int, keep_holes: bool, eps: float, min_area: float) -> str:
    lines = []
    for inst in instances:
        if not inst.get("rle") or int(inst.get("w", 0)) <= 0 or int(inst.get("h", 0)) <= 0:
            continue
        x, y = int(inst["x"]), int(inst["y"])
        m = local_mask(inst)
        # 이미지 밖으로 나간 부분은 잘라 낸다
        x0, y0 = max(0, -x), max(0, -y)
        x1, y1 = min(m.shape[1], W - x), min(m.shape[0], H - y)
        if x1 <= x0 or y1 <= y0:
            continue
        line = inst_line(int(inst["cls"]), m[y0:y1, x0:x1], x + x0, y + y0, W, H, keep_holes, eps, min_area)
        if line:
            lines.append(line)
    return "\n".join(lines) + ("\n" if lines else "")


def full_mask(inst: dict, W: int, H: int) -> np.ndarray:
    """상자 로컬 → 전체 크기 bool 마스크 (자동 라벨 등 mask_reviewer 함수에 넘길 때)."""
    out = np.zeros((H, W), bool)
    m = local_mask(inst)
    x, y = int(inst["x"]), int(inst["y"])
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + m.shape[1]), min(H, y + m.shape[0])
    if x1 > x0 and y1 > y0:
        out[y0:y1, x0:x1] = m[y0 - y:y1 - y, x0 - x:x1 - x]
    return out


def label_rev(ds, stem: str) -> str:
    """지금 유효한 라벨 파일의 버전 (동시 편집 확인용): 편집본 > 자동 > 원본 중 있는 것의 mtime."""
    for kind, p in (("r", ds.reviewed_label_path(stem)), ("a", ds.auto_label_path(stem)), ("o", ds.original_label_path(stem))):
        try:
            return f"{kind}{os.stat(p).st_mtime_ns}"
        except OSError:
            continue
    return "none"


def atomic_write(path: str, text: str) -> None:
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)
