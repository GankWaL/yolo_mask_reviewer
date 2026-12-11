"""모델 서버(dxr-data-hub model_server, 기본 127.0.0.1:8782) 연결.

이 웹 서버는 torch 를 들이지 않는다. GPU 계산은 모두 모델 서버 한 곳에서 하고(허브 편집기와 같이 씀),
여기서는 이미지를 잘라 보내고 결과 마스크를 이미지 좌표로 되돌린다.

- 공용 모델 하나: 설정 model 이 auto 면 모델 서버에 이미 올라간 모델을 그대로 쓴다(메모리 추가 없음), 없으면 model_prefs 순서.
  작업자마다 다른 모델을 고르게 하지 않는다 — 모델마다 GPU 메모리를 따로 쓰기 때문.
- 크롭: 이미지가 sam_max_side(2048) 이하면 통째로 한 번만 임베딩(같은 이미지의 클릭은 디코더만 돈다).
  더 크면 보이는 화면 범위를 128px 격자에 맞춰 잘라(살짝 움직여도 같은 임베딩), 그래도 크면 줄여서 보낸다.
- 일괄 작업은 prio=batch 로 보낸다: 모델 서버가 편집기 클릭을 먼저 처리하고, 일괄 임베딩은 따로 캐시한다.
"""
from __future__ import annotations

import base64
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import cv2
import numpy as np
from fastapi import HTTPException

from . import config, rle
from .config import CFG

_st_lock = threading.Lock()
_st_cache: dict = {"at": 0.0, "val": None}
SAM_KINDS = ("sam2", "sam3")
GRID = 128


def _call(method: str, path: str, body: bytes | None = None, ctype: str = "application/json",
          timeout: float | None = None) -> tuple[int, dict]:
    if not CFG.model_url:
        raise HTTPException(503, "모델 서버를 쓰지 않도록 설정돼 있습니다 (config 의 model_url)")
    url = CFG.model_url.rstrip("/") + path
    rq = urllib.request.Request(url, data=body, method=method, headers={"Content-Type": ctype} if body is not None else {})
    try:
        with urllib.request.urlopen(rq, timeout=timeout or CFG.model_timeout_s) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except ValueError:
            return e.code, {"detail": str(e)}
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        raise HTTPException(503, f"모델 서버({CFG.model_url})에 닿지 않습니다 — {getattr(e, 'reason', e)}") from e


def _ok(code: int, j: dict) -> dict:
    if code >= 400:
        raise HTTPException(code if code < 500 else 502, j.get("detail") or f"모델 서버 오류 {code}")
    return j


def status(force: bool = False) -> dict:
    """모델 서버 상태 + 지금 쓸 모델 (3초 캐시). 꺼져 있어도 오류 대신 ok=False."""
    with _st_lock:
        if not force and _st_cache["val"] is not None and time.time() - _st_cache["at"] < 3:
            return _st_cache["val"]
    base = {"url": CFG.model_url, "setting": CFG.model}
    try:
        code, j = _call("GET", "/status", timeout=4)
        if code >= 400:
            raise HTTPException(code, j.get("detail") or f"오류 {code}")
        val = {**base, **j, "ok": True}
        val["features"] = j.get("features") or []
        val["max_side"] = int(j.get("max_side") or 2048)
        val["active"], val["active_reason"] = choose(val)
    except HTTPException as e:
        val = {**base, "ok": False, "error": e.detail, "models": [], "gpus": [], "features": [], "active": None,
               "active_reason": "모델 서버 없음"}
    with _st_lock:
        _st_cache.update(at=time.time(), val=val)
    return val


def choose(st: dict) -> tuple[str | None, str]:
    models = [m for m in st.get("models", []) if m.get("kind") in SAM_KINDS or m.get("kind") == "dummy"]
    usable = {m["id"]: m for m in models if m.get("available")}
    if CFG.model and CFG.model != "auto":
        if CFG.model in usable:
            return CFG.model, "설정"
        why = f"설정한 {CFG.model} 을(를) 쓸 수 없어 대신"
    else:
        loaded = [m for m in models if m.get("state") == "loaded" and m["id"] in usable]
        if loaded:
            order = {mid: i for i, mid in enumerate(CFG.model_prefs)}
            loaded.sort(key=lambda m: order.get(m["id"], 99))
            return loaded[0]["id"], "이미 올라간 모델 (메모리 추가 없음)"
        why = "자동"
    for mid in CFG.model_prefs:
        if mid in usable:
            return mid, why
    if usable:
        return next(iter(usable)), why
    return None, "쓸 수 있는 모델 없음"


def active(need: str | None = None) -> tuple[str, dict]:
    st = status()
    if not st.get("ok"):
        raise HTTPException(503, f"모델 서버를 쓸 수 없습니다: {st.get('error')}")
    mid = st.get("active")
    if not mid:
        raise HTTPException(503, "모델 서버에 쓸 수 있는 SAM 모델이 없습니다 (허브 모델 탭에서 가중치를 받으세요)")
    if need and need not in st.get("features", []):
        raise HTTPException(501, "모델 서버가 이 기능을 지원하지 않습니다 — dxr-data-hub model_server 를 새 버전으로 배포하세요"
                                 f" (필요: {need})")
    return mid, st


def set_choice(model: str) -> dict:
    CFG.model = model or "auto"
    config.save_model_choice(CFG.model)
    return status(force=True)


def action(mid: str, act: str) -> dict:
    if act not in ("load", "unload"):
        raise HTTPException(400, "load / unload 만 됩니다")
    r = _ok(*_call("POST", f"/models/{urllib.parse.quote(mid, safe='')}/{act}", b"{}", timeout=600))
    status(force=True)
    return r


def _unpack(c: dict) -> np.ndarray:
    w, h = int(c["w"]), int(c["h"])
    return np.unpackbits(np.frombuffer(base64.b64decode(c["bits"]), np.uint8))[: w * h].reshape(h, w).astype(bool)


# ================================================================ 점·상자 분할
def crop_plan(W: int, H: int, view, pts, box, max_side: int) -> tuple[tuple[int, int, int, int], float]:
    """(x0, y0, x1, y1), 배율 s (보내는 크기 = 크롭 × s)."""
    if max(W, H) <= max_side:
        return (0, 0, W, H), 1.0
    xs, ys = [], []
    if view:
        xs += [view[0], view[2]]
        ys += [view[1], view[3]]
    for p in pts:
        xs.append(p[0])
        ys.append(p[1])
    if box:
        xs += [box[0], box[2]]
        ys += [box[1], box[3]]
    if not xs:
        xs, ys = [0, W], [0, H]
    x0, x1 = max(0, min(xs)), min(W, max(xs))
    y0, y1 = max(0, min(ys)), min(H, max(ys))
    # 프롬프트가 화면 가장자리에 있어도 주변이 보이게 조금 넓히고, 너무 작으면 512 까지
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(512.0, (x1 - x0) * 1.15, (y1 - y0) * 1.15)
    x0, x1 = cx - side / 2, cx + side / 2
    y0, y1 = cy - side / 2, cy + side / 2
    x0 = int(max(0, np.floor(x0 / GRID) * GRID))
    y0 = int(max(0, np.floor(y0 / GRID) * GRID))
    x1 = int(min(W, np.ceil(x1 / GRID) * GRID))
    y1 = int(min(H, np.ceil(y1 / GRID) * GRID))
    s = min(1.0, max_side / float(max(x1 - x0, y1 - y0)))
    return (x0, y0, x1, y1), s


def _norm(c: np.ndarray) -> np.ndarray:
    """자동 대비 (채널마다 0.5% 잘라 늘림) — 어두운 이미지를 모델에 보낼 때."""
    out = np.empty_like(c)
    for k in range(c.shape[2]):
        lo, hi = np.percentile(c[:, :, k], (0.5, 99.5))
        out[:, :, k] = np.clip((c[:, :, k].astype(np.float32) - lo) * (255.0 / max(hi - lo, 1.0)), 0, 255).astype(np.uint8)
    return out


def segment(img_bgr: np.ndarray, key_base: str, view=None, points=(), labels=(), box=None, multimask=True,
            norm=False, prio="interactive", model: str | None = None, clip=None) -> dict:
    """이미지 좌표의 점·상자 → 후보 [{x, y, w, h, rle, area, score}] (이미지 좌표, 상자 로컬 RLE)."""
    t0 = time.perf_counter()
    mid, st = (model, status()) if model else active()
    H, W = img_bgr.shape[:2]
    pts = [list(map(float, p)) for p in points]
    (x0, y0, x1, y1), s = crop_plan(W, H, view, pts, box, int(st.get("max_side") or CFG.sam_max_side))
    cw, ch = x1 - x0, y1 - y0
    sw, sh = max(1, int(round(cw * s))), max(1, int(round(ch * s)))

    def cl(v: float, hi: int) -> float:
        return float(min(max(v, 0.0), hi - 0.01))

    ppts = [[cl((p[0] - x0) * s, sw), cl((p[1] - y0) * s, sh)] for p in pts]
    pbox = None
    if box is not None:
        bx0, by0, bx1, by1 = box
        pbox = [cl((min(bx0, bx1) - x0) * s, sw), cl((min(by0, by1) - y0) * s, sh),
                cl((max(bx0, bx1) - x0) * s, sw), cl((max(by0, by1) - y0) * s, sh)]
    key = f"{key_base}:{x0},{y0},{x1},{y1}:{s:.4f}:{int(norm)}"
    q = urllib.parse.quote(mid, safe="")
    body = json.dumps({"key": key, "points": ppts, "labels": [int(v) for v in labels], "box": pbox,
                       "multimask": bool(multimask)}).encode()
    embed_ms = None
    code, j = _call("POST", f"/models/{q}/predict?prio={prio}", body)
    if code == 428:
        c = np.ascontiguousarray(img_bgr[y0:y1, x0:x1, ::-1])
        if s < 1.0:
            c = cv2.resize(c, (sw, sh), interpolation=cv2.INTER_AREA)
        if norm:
            c = _norm(c)
        qs = urllib.parse.urlencode({"key": key, "w": sw, "h": sh, "prio": prio})
        je = _ok(*_call("POST", f"/models/{q}/embed?{qs}", np.ascontiguousarray(c).tobytes(), "application/octet-stream"))
        embed_ms = je.get("ms")
        code, j = _call("POST", f"/models/{q}/predict?prio={prio}", body)
    j = _ok(code, j)
    out = []
    for c in j.get("candidates", []):
        m = _unpack(c)
        gx, gy = int(c["x"]), int(c["y"])
        if s < 1.0:   # 줄여 보낸 크롭 → 원래 크기로 (상자 로컬만 키운다)
            fx0, fy0 = int(np.floor(gx / s)), int(np.floor(gy / s))
            fx1, fy1 = int(np.ceil((gx + m.shape[1]) / s)), int(np.ceil((gy + m.shape[0]) / s))
            fx1, fy1 = min(fx1, cw), min(fy1, ch)
            big = cv2.resize(m.astype(np.uint8) * 255, (fx1 - fx0, fy1 - fy0), interpolation=cv2.INTER_LINEAR) >= 128
            m, gx, gy = big, fx0, fy0
        gx, gy = gx + x0, gy + y0
        if clip is not None:
            cx0, cy0, cx1, cy1 = [int(v) for v in clip]
            ix0, iy0, ix1, iy1 = max(gx, cx0), max(gy, cy0), min(gx + m.shape[1], cx1), min(gy + m.shape[0], cy1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            m = m[iy0 - gy:iy1 - gy, ix0 - gx:ix1 - gx]
            gx, gy = ix0, iy0
        p = rle.pack_local(m, gx, gy)
        if p is not None:
            p["score"] = c.get("score")
            out.append(p)
    out.sort(key=lambda c: -(c.get("score") or 0))
    return {"candidates": out, "model": mid, "crop": [x0, y0, x1, y1], "scale": round(s, 4), "embed_ms": embed_ms,
            "predict_ms": j.get("ms"), "ms": round((time.perf_counter() - t0) * 1000, 1)}


# ================================================================ 쌍 전파
def propagate(ref_bgr: np.ndarray, ref_masks: list[np.ndarray], tgt_bgr: np.ndarray, model: str,
              max_side: int = 2048, prio: str = "batch") -> list[tuple[np.ndarray | None, float]]:
    """대표 → 대상. 인스턴스마다 (대상 크기 bool 마스크 또는 None, 객체 점수). 대표는 대상 크기로 맞추고, 크면 줄여 보낸다."""
    H, W = tgt_bgr.shape[:2]
    if not ref_masks:
        return []
    ref = ref_bgr
    masks = [np.asarray(m, bool) for m in ref_masks]
    if ref.shape[:2] != (H, W):
        ref = cv2.resize(ref, (W, H), interpolation=cv2.INTER_AREA)
        masks = [cv2.resize(m.astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_LINEAR) >= 128 for m in masks]
    s = min(1.0, max_side / float(max(W, H)))
    sw, sh = max(1, int(round(W * s))), max(1, int(round(H * s)))
    tgt = tgt_bgr
    if s < 1.0:
        ref = cv2.resize(ref, (sw, sh), interpolation=cv2.INTER_AREA)
        tgt = cv2.resize(tgt, (sw, sh), interpolation=cv2.INTER_AREA)
        masks = [cv2.resize(m.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_LINEAR) >= 128 for m in masks]
    body = (np.ascontiguousarray(ref[:, :, ::-1]).tobytes() + np.ascontiguousarray(tgt[:, :, ::-1]).tobytes()
            + b"".join(np.packbits(m.astype(np.uint8), axis=None).tobytes() for m in masks))
    qs = urllib.parse.urlencode({"w": sw, "h": sh, "n": len(masks), "prio": prio})
    j = _ok(*_call("POST", f"/models/{urllib.parse.quote(model, safe='')}/propagate?{qs}", body, "application/octet-stream"))
    out = []
    for c in j.get("masks", []):
        if not c:
            out.append((None, 0.0))
            continue
        m = _unpack(c)
        full = np.zeros((sh, sw), bool)
        full[c["y"]:c["y"] + m.shape[0], c["x"]:c["x"] + m.shape[1]] = m
        if s < 1.0:
            full = cv2.resize(full.astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_LINEAR) >= 128
        out.append((full, float(c.get("score") or 0.0)))
    return out


class RemoteSegmenter:
    """mask_reviewer.holes.HoleRefiner 에 끼우는 모델 서버판 sam2_helper.Sam2Segmenter (set_image → predict).
    구멍마다 작은 창을 잘라 보내므로 창 하나 = 임베딩 하나 (prio=batch)."""

    def __init__(self, model: str, key_base: str, prio: str = "batch"):
        self.model, self.key_base, self.prio = model, key_base, prio
        self.key = None
        self.img = None
        self.n = 0

    def set_image(self, img_bgr, cache_path=None):
        self.img = np.ascontiguousarray(img_bgr)
        self.n += 1
        return True

    def predict(self, points=(), labels=(), box=None):
        if self.img is None or (not points and box is None):
            return None, 0.0
        h, w = self.img.shape[:2]
        r = segment(self.img, f"{self.key_base}:{self.n}", view=[0, 0, w, h], points=points, labels=labels, box=box,
                    multimask=False, prio=self.prio, model=self.model)
        if not r["candidates"]:
            return np.zeros((h, w), bool), 0.0
        c = r["candidates"][0]
        m = np.zeros((h, w), bool)
        sub = rle.decode(c["rle"], c["h"], c["w"])
        m[c["y"]:c["y"] + c["h"], c["x"]:c["x"] + c["w"]] = sub
        return m, float(c.get("score") or 0.0)
