"""자동 라벨 작업 종류 (jobs 대기열에서 한 장씩 돈다). 결과는 GUI 와 같이 labels_auto/ + review_state 의 auto 메타.

- sam_box   SAM 다시 따기: 지금 라벨의 인스턴스 상자를 SAM 상자 프롬프트로 다시 분할한다. YOLO 의사 라벨처럼 경계가
            뭉툭한 마스크를 날카롭게 할 때. 원래 마스크와 IoU 가 낮거나 면적이 크게 다르면 원래 것을 둔다(게이트).
            모델 서버의 지금 기능만으로 된다.
- propagate ★ 대표 전파: 같은 제품의 ★ 대표 라벨을 SAM2 쌍 전파(대표+대상 두 프레임 영상)로 옮긴다 — GUI 'SAM2 대표 전파' 와 같다.
            대표가 여럿이면 원본 라벨과 겹침(채운 IoU)이 가장 큰 결과. 모델 서버에 propagate 기능이 있어야 한다.
- holes     ★ 대표 구멍 전파: 대표를 정합해 관통 구멍만 옮기고, 구멍마다 작은 창을 SAM 으로 다듬는다 (mask_reviewer.holes 그대로,
            SAM 만 모델 서버로).

공통 안전장치: 계산하는 동안 누가 그 이미지를 열고 있거나(편집 중) 라벨이 바뀌었으면 쓰지 않고 건너뛴다.
대상은 GUI 와 같이 '보류이고 편집본·대표가 아닌 이미지' 가 기본이다 (편집본 포함을 켜면 편집본을 지우고 자동 라벨로 대체).
"""
from __future__ import annotations

import time

import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel, Field

from mask_reviewer import holes as holes_mod
from mask_reviewer import maskops
from mask_reviewer.dataset import Instance
from mask_reviewer.propagate import MIN_AREA, _fill

from . import imgcache, jobs, labels, model, projects
from .config import CFG


class JobReq(BaseModel):
    kind: str = Field(pattern="^(sam_box|propagate|holes)$")
    stems: list[str] = Field(default_factory=list, max_length=200_000)   # 비면 프로젝트 전체
    include_auto: bool = True          # 이미 자동 라벨이 있는 이미지도 다시
    include_edited: bool = False       # 편집본이 있는 보류 이미지도 (편집본은 지우고 대체)
    include_done: bool = False         # sam_box: 확정·제외 이미지도
    max_exemplars: int = Field(default=3, ge=1, le=10)
    refine: bool = True                # holes: SAM 으로 구멍 경계 다듬기
    classes: list[int] = Field(default_factory=list)   # sam_box: 이 클래스만 (비면 전부)
    pad: float = Field(default=0.03, ge=0.0, le=0.5)   # sam_box: 상자를 이만큼(비율) 넓혀 프롬프트
    min_iou: float = Field(default=0.5, ge=0.0, le=1.0)  # sam_box: 원래 마스크와 이보다 덜 겹치면 원래 것 유지
    norm: bool = False                 # 모델에 자동 대비를 걸어 보냄 (어두운 이미지)


LABEL = {"sam_box": "SAM 다시 따기", "propagate": "★ 대표 전파", "holes": "★ 대표 구멍 전파"}


def targets(p: projects.Project, req: JobReq) -> tuple[list[str], dict]:
    """대상 이미지와 빠진 이유."""
    ds = p.ds
    pool = [s for s in (req.stems or ds.stems) if s in ds._img_path]
    out, why = [], {"done": 0, "exemplar": 0, "edited": 0, "auto": 0, "no_exemplar": 0}
    ex_codes = {ds.code(s) for s in ds.exemplars()}
    for s in pool:
        st = ds.state.status(s)
        if req.kind != "sam_box" or not req.include_done:
            if st != "pending":
                why["done"] += 1
                continue
        if ds.state.exemplar(s):
            why["exemplar"] += 1
            continue
        if ds.is_edited(s) and not req.include_edited:
            why["edited"] += 1
            continue
        if not req.include_auto and ds.has_auto(s):
            why["auto"] += 1
            continue
        if req.kind in ("propagate", "holes") and ds.code(s) not in ex_codes:
            why["no_exemplar"] += 1
            continue
        out.append(s)
    return out, {k: v for k, v in why.items() if v}


def preview(p: projects.Project, req: JobReq) -> dict:
    with p.lock:
        tg, why = targets(p, req)
    st = model.status()
    feats = st.get("features", [])
    need = "propagate" if req.kind == "propagate" else None
    ok = bool(st.get("ok") and st.get("active") and (need is None or need in feats))
    reason = None
    if not st.get("ok"):
        reason = f"모델 서버를 쓸 수 없습니다: {st.get('error')}"
    elif not st.get("active"):
        reason = "모델 서버에 쓸 수 있는 SAM 모델이 없습니다"
    elif need and need not in feats:
        reason = "모델 서버가 전파를 지원하지 않습니다 — dxr-data-hub model_server 를 새 버전으로 배포하세요"
    q = jobs.overview()
    return {"n": len(tg), "skipped": why, "model": st.get("active"), "ok": ok and len(tg) > 0, "reason": reason,
            "queue_images": q["queued_images"], "queue_users": q["active_users"]}


def submit(p: projects.Project, req: JobReq, user: str) -> dict:
    need = "propagate" if req.kind == "propagate" else None
    mid, _ = model.active(need)
    with p.lock:
        tg, _ = targets(p, req)
    params = req.model_dump(exclude={"stems"})
    params["model"] = mid
    return jobs.submit(p.id, p.meta.get("name", p.id), user, req.kind, LABEL[req.kind], params, tg)


# ================================================================ 공통
def _busy(p: projects.Project, stem: str) -> bool:
    return any(s == stem for s in p.viewers_now().values())


def _still_ok(p: projects.Project, stem: str, rev0: str, params: dict) -> str | None:
    """쓰기 직전 다시 확인. 문제가 있으면 건너뛸 이유."""
    ds = p.ds
    if labels.label_rev(ds, stem) != rev0:
        return "conflict"
    if _busy(p, stem):
        return "busy"
    if ds.state.exemplar(stem):
        return "exemplar"
    if (params.get("kind") != "sam_box" or not params.get("include_done")) and ds.state.status(stem) != "pending":
        return "done"
    if ds.is_edited(stem) and not params.get("include_edited"):
        return "edited"
    return None


def _write(p: projects.Project, j: dict, stem: str, insts: list[Instance], W: int, H: int, source: str,
           score: float | None, ref: str | None, rev0: str, extra: dict | None = None) -> str | None:
    params = dict(j["params"], kind=j["kind"])
    ds = p.ds
    with p.lock:
        why = _still_ok(p, stem, rev0, params)
        if why:
            return why
        if params.get("include_edited") and ds.is_edited(stem):
            ds.revert(stem)
        ds.write_auto(stem, insts, W, H, source=source, score=score, ref=ref, eps=CFG.save_eps, min_area=CFG.save_min_area)
        e = ds.state.data.setdefault(stem, {})
        e["auto"] = dict(e.get("auto") or {}, model=params.get("model"), by=j["user"])
        for k, v in (extra or {}).items():
            e[k] = v
        e["by"] = f"자동({j['user']})"
        ds.state.save()
        p.touch([stem])
    return None


def _skip(why: str) -> dict:
    return {"count": {f"skip_{why}": 1}, "info": {"busy": "누가 보고 있어 건너뜀", "conflict": "그 사이 라벨이 바뀌어 건너뜀",
                                                  "done": "확정·제외돼 건너뜀", "edited": "편집본이 생겨 건너뜀",
                                                  "exemplar": "대표라 건너뜀"}.get(why, why)}


# ================================================================ SAM 다시 따기
class SamBox:
    @staticmethod
    def run(j: dict, stem: str, ctx: dict) -> dict:
        prm = j["params"]
        p = projects.get(j["pid"])
        ds = p.ds
        if _busy(p, stem):
            return _skip("busy")
        rev0 = labels.label_rev(ds, stem)
        path = ds.image_path(stem)
        W, H = imgcache.size(path)
        insts = labels.parse_local(ds.label_text(stem), W, H)
        if not insts:
            return {"count": {"empty": 1}, "info": "인스턴스 없음"}
        img = imgcache.bgr(path)
        out: list[Instance] = []
        ious, n_new, n_kept = [], 0, 0
        for k, it in enumerate(insts):
            m0 = labels.full_mask(it, W, H)
            if prm.get("classes") and it["cls"] not in prm["classes"]:
                out.append(Instance(it["cls"], m0))
                continue
            px, py = max(2.0, it["w"] * prm["pad"]), max(2.0, it["h"] * prm["pad"])
            box = [max(0.0, it["x"] - px), max(0.0, it["y"] - py), min(W, it["x"] + it["w"] + px), min(H, it["y"] + it["h"] + py)]
            r = model.segment(img, f"mrjob:{j['pid']}:{stem}", view=None, box=box, multimask=False, norm=prm.get("norm", False),
                              prio="batch", model=prm["model"])
            if not r["candidates"]:
                out.append(Instance(it["cls"], m0))
                n_kept += 1
                continue
            c = r["candidates"][0]
            m1 = np.zeros((H, W), bool)
            m1[c["y"]:c["y"] + c["h"], c["x"]:c["x"] + c["w"]] = labels.local_mask(c)
            iou = maskops.iou(_fill(m1), _fill(m0))
            ratio = m1.sum() / max(m0.sum(), 1)
            if iou >= prm["min_iou"] and 0.5 <= ratio <= 2.0:
                out.append(Instance(it["cls"], m1))
                ious.append(iou)
                n_new += 1
            else:
                out.append(Instance(it["cls"], m0))
                n_kept += 1
        score = float(min(ious)) if ious else 0.0
        if not n_new:
            return {"count": {"unchanged": 1}, "info": f"게이트를 넘은 새 마스크 없음 (유지 {n_kept}개)"}
        why = _write(p, j, stem, out, W, H, f"sam-box:{prm['model']}", score, None, rev0,
                     {"note": f"auto sam-box iou_min={score:.2f} new={n_new} kept={n_kept}"} if n_kept else None)
        if why:
            return _skip(why)
        return {"count": {"written": 1, "inst_new": n_new, "inst_kept": n_kept},
                "info": f"새 마스크 {n_new}개 · 유지 {n_kept}개 · IoU 최소 {score:.2f}"}

    @staticmethod
    def finish(j: dict) -> None:
        pass


# ================================================================ ★ 대표 전파
def _refs(p: projects.Project, ctx: dict, ex: str):
    c = ctx.setdefault("refs", {})
    if ex not in c:
        img, insts = p.ds.load(ex)
        c[ex] = (img, insts)
        if len(c) > 24:
            c.pop(next(iter(c)))
    return c[ex]


class Propagate:
    @staticmethod
    def run(j: dict, stem: str, ctx: dict) -> dict:
        prm = j["params"]
        p = projects.get(j["pid"])
        ds = p.ds
        if _busy(p, stem):
            return _skip("busy")
        exs = ds.exemplars(ds.code(stem))[: prm["max_exemplars"]]
        if not exs:
            return {"count": {"skip_no_exemplar": 1}, "info": "대표 없음"}
        rev0 = labels.label_rev(ds, stem)
        tgt = imgcache.bgr(ds.image_path(stem))
        H, W = tgt.shape[:2]
        orig_u = ds.original_union(stem, W, H)
        orig_f = _fill(orig_u) if orig_u.any() else None
        st = model.status()
        best = None
        for ex in exs:
            ref_img, ref_insts = _refs(p, ctx, ex)
            if not ref_insts:
                continue
            res = model.propagate(ref_img, [i.mask for i in ref_insts], tgt, prm["model"], int(st.get("max_side") or 2048))
            got = [(ri.cls, m, sc) for ri, (m, sc) in zip(ref_insts, res) if m is not None and m.sum() >= MIN_AREA]
            if not got:
                continue
            if orig_f is not None:
                u = np.zeros((H, W), bool)
                for _, m, _ in got:
                    u |= m
                fu = _fill(u)
                sc = float((fu & orig_f).sum() / max((fu | orig_f).sum(), 1))
            else:
                sc = float(np.mean([g[2] for g in got]))
            if best is None or sc > best[0]:
                best = (sc, ex, got)
        if best is None:
            why = _write(p, j, stem, [], W, H, "sam2", 0.0, exs[0], rev0)
            return _skip(why) if why else {"count": {"written": 1, "empty": 1}, "info": "전파 결과 없음"}
        sc, ex, got = best
        insts = [Instance(c, m) for c, m, _ in got]
        why = _write(p, j, stem, insts, W, H, "sam2", sc, ex, rev0)
        if why:
            return _skip(why)
        d = ds.state.auto(stem).get("diff", 0.0)
        return {"count": {"written": 1, "changed": int(d >= 0.05)}, "info": f"{len(insts)}개 · 원본과 차이 {d:.2f} · 대표 {ex}"}

    @staticmethod
    def finish(j: dict) -> None:
        pass


# ================================================================ ★ 대표 구멍 전파
class Holes:
    @staticmethod
    def run(j: dict, stem: str, ctx: dict) -> dict:
        prm = j["params"]
        p = projects.get(j["pid"])
        ds = p.ds
        if _busy(p, stem):
            return _skip("busy")
        exs = ds.exemplars(ds.code(stem))[: prm["max_exemplars"]]
        if not exs:
            return {"count": {"skip_no_exemplar": 1}, "info": "대표 없음"}
        rev0 = labels.label_rev(ds, stem)
        refs = []
        for ex in exs:
            refs.extend(_refs(p, ctx, ex)[1])
        img, tgt = ds.load(stem)
        H, W = img.shape[:2]
        if not tgt or not refs:
            why = _write(p, j, stem, tgt, W, H, "holes-align", 0.0, exs[0], rev0,
                         {"note": "auto-none holes-align (대상 또는 대표 인스턴스 없음)"})
            return _skip(why) if why else {"count": {"written": 1, "empty": 1}, "info": "인스턴스 없음"}
        refiner = None
        if prm.get("refine", True):
            refiner = holes_mod.HoleRefiner(segmenter=model.RemoteSegmenter(prm["model"], f"mrjob:{j['pid']}:{stem}:hole"))
        new, r = holes_mod.apply_holes(img, refs, tgt, refiner)
        flags = []
        if r["n_ref"] and r["iou_min"] < holes_mod.ALIGN_WARN_IOU:
            flags.append("align-low")
        if r["n_ref"] == 0:
            flags.append("no-ref-class")
        note = (f'auto holes-align iou={r["iou_min"]:.2f} holes={r["holes"]} refined={r["n_refined"]}/{r["n_refined"] + r["n_kept"]}'
                + (" " + ",".join(flags) if flags else ""))
        why = _write(p, j, stem, new, W, H, "holes-align", r["iou_min"], exs[0], rev0,
                     {"cross_iou": r["iou_min"], "holes": r["holes"], "note": note})
        if why:
            return _skip(why)
        return {"count": {"written": 1, "align_low": int("align-low" in flags), "refined": r["n_refined"], "kept": r["n_kept"]},
                "info": f"정합 {r['iou_min']:.2f} · 구멍 {r['holes']}"}

    @staticmethod
    def finish(j: dict) -> None:
        pass


jobs.HANDLERS.update(sam_box=SamBox, propagate=Propagate, holes=Holes)
