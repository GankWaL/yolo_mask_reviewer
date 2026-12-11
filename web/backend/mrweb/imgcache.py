"""이미지 크기·디코딩 캐시와 썸네일.

- 크기는 PIL 로 머리만 읽는다 (라벨 폴리곤을 마스크로 풀 때 이미지를 디코딩하지 않음).
- 디코딩한 BGR 이미지는 (경로, mtime) 기준 LRU 로 몇 장만 둔다 (GrabCut·자동 라벨·SAM 크롭).
- 썸네일은 원본 경로 기준으로 공용 캐시 폴더에 둔다 — 같은 원본을 여러 프로젝트가 써도 한 번만 만든다.
"""
from __future__ import annotations

import hashlib
import os
import threading
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .config import CFG

THUMB_PX = 112

_lock = threading.Lock()
_imgs: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()
_sizes: dict[tuple[str, int], tuple[int, int]] = {}


def _key(path: str) -> tuple[str, int]:
    real = os.path.realpath(path)
    return real, os.stat(real).st_mtime_ns


def size(path: str) -> tuple[int, int]:
    """(w, h)"""
    k = _key(path)
    s = _sizes.get(k)
    if s is None:
        with Image.open(k[0]) as im:
            s = (int(im.width), int(im.height))
        if len(_sizes) > 200_000:
            _sizes.clear()
        _sizes[k] = s
    return s


def bgr(path: str) -> np.ndarray:
    """디코딩한 BGR 이미지 (읽기 전용으로 쓴다 — 고치려면 복사)."""
    k = _key(path)
    with _lock:
        im = _imgs.get(k)
        if im is not None:
            _imgs.move_to_end(k)
            return im
    im = cv2.imread(k[0], cv2.IMREAD_COLOR)
    if im is None:
        raise OSError(f"이미지를 읽을 수 없습니다: {path}")
    im.setflags(write=False)
    with _lock:
        _imgs[k] = im
        _sizes[k] = (im.shape[1], im.shape[0])
        while len(_imgs) > max(1, CFG.image_cache_items):
            _imgs.popitem(last=False)
    return im


def thumb(path: str) -> Path:
    """썸네일 jpg 경로 (없으면 만든다)."""
    real, mt = _key(path)
    h = hashlib.sha1(f"{real}|{mt}|{THUMB_PX}".encode()).hexdigest()
    out = CFG.cache / "thumbs" / h[:2] / f"{h}.jpg"
    if out.exists():
        return out
    img = cv2.imread(real, cv2.IMREAD_REDUCED_COLOR_4)
    if img is None:
        img = cv2.imread(real, cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"이미지를 읽을 수 없습니다: {path}")
    ih, iw = img.shape[:2]
    f = THUMB_PX / float(max(ih, iw))
    if f < 1.0:
        img = cv2.resize(img, (max(1, int(iw * f)), max(1, int(ih * f))), interpolation=cv2.INTER_AREA)
    out.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise OSError("썸네일을 만들지 못했습니다")
    tmp = out.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(buf.tobytes())
    tmp.replace(out)
    return out
