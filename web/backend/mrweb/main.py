"""mask-reviewer-web: yolo_mask_reviewer 를 서버(dxr-core-desktop)에서 여러 작업자가 브라우저로 쓰게 한다.

  실행: web/run.sh  (기본 0.0.0.0:8785, 설정 ~/.config/mask-reviewer-web/config.json)
  작업자 이름은 화면 오른쪽 위에서 한 번 적으면 브라우저에 남고, 요청마다 X-User 머리글로 온다 (로그인 없음, 사무실 내부용).
"""
from __future__ import annotations

import logging
import os
import time
import urllib.parse
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.gzip import GZipMiddleware

from mask_reviewer import codeclass
from mask_reviewer.dataset import STATUSES
from mask_reviewer.export import COPY_MODES, export_dataset

from . import autolabel, config, imgcache, importer, jobs, labels, model, ops, projects, settings, tasks, uploads
from .config import CFG

log = logging.getLogger("mrweb")
DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"



@asynccontextmanager
async def _lifespan(_app):
    CFG.projects_dir.mkdir(parents=True, exist_ok=True)
    CFG.cache.mkdir(parents=True, exist_ok=True)
    jobs.start()
    yield


app = FastAPI(title="mask-reviewer-web", lifespan=_lifespan)


@app.exception_handler(FileNotFoundError)
def _missing_file(_req: Request, e: FileNotFoundError):
    """원본 이미지가 깨진 링크일 때 등: 500 대신 무엇이 없는지 알려 준다."""
    f = e.filename or ""
    img = os.path.splitext(str(f))[1].lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
    msg = f"원본 이미지 파일이 없습니다 (깨진 링크일 수 있음): {f}" if img else f"파일이 없습니다: {f or e}"
    return JSONResponse({"detail": msg}, status_code=404)


class _GZip(GZipMiddleware):
    """JSON 만 압축 (이미지·썸네일은 이미 압축돼 있어 CPU 만 쓴다)."""

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "") if scope.get("type") == "http" else ""
        if path.startswith("/api/") and "/image/" not in path and "/thumb/" not in path:
            return await super().__call__(scope, receive, send)
        return await self.app(scope, receive, send)


app.add_middleware(_GZip, minimum_size=2048)


def user_of(request: Request) -> str:
    u = request.headers.get("x-user") or ""
    try:
        u = urllib.parse.unquote(u)
    except Exception:  # noqa: BLE001
        pass
    return u.strip()[:40] or "이름 없음"


# ================================================================ 공통
@app.get("/api/health")
def health():
    return {"ok": True, "app": "mask-reviewer-web"}


@app.get("/api/info")
def info():
    ms = model.status()
    users = sorted({m.get("owner") for m in projects.list_projects() if m.get("owner")})
    return {"data_roots": [str(r) for r in CFG.roots], "projects_root": str(CFG.projects_dir), "users": users,
            "model": {k: ms.get(k) for k in ("ok", "active", "active_reason", "features", "error", "setting")},
            "statuses": list(STATUSES), "copy_modes": list(COPY_MODES), "config_path": str(config.CONFIG_PATH),
            "settings_editable": bool(CFG.settings_editable)}


# ================================================================ 설정
@app.get("/api/settings")
def get_settings():
    return settings.get()


@app.put("/api/settings")
def put_settings(req: settings.SettingsReq, request: Request):
    return settings.update(req, user_of(request))


# ================================================================ 이미지 폴더 가져오기
@app.get("/api/browse")
def browse(path: str | None = None):
    return importer.browse(path)


@app.post("/api/import/inspect")
def import_inspect(req: importer.InspectReq):
    return importer.inspect(req)


@app.post("/api/import")
def import_start(req: importer.ImportReq, request: Request):
    return importer.start(req, user_of(request))


# ================================================================ 작업자 PC → 서버로 올리기
@app.get("/api/uploads")
def uploads_list():
    return {"base": str(uploads.base()), "pending": uploads.pending(), "max_file": uploads.MAX_FILE,
            "exts": sorted(uploads.EXTS)}


@app.post("/api/uploads")
def uploads_start(req: uploads.StartReq, request: Request):
    return uploads.start(req, user_of(request))


@app.put("/api/uploads/{name}/file")
async def uploads_put(name: str, path: str, request: Request):
    return await uploads.put(name, path, request, user_of(request))


@app.post("/api/uploads/{name}/finish")
def uploads_finish(name: str, request: Request):
    return uploads.finish(name, user_of(request))


@app.delete("/api/uploads/{name}")
def uploads_cancel(name: str, request: Request):
    return uploads.cancel(name, user_of(request))


# ================================================================ 원본
@app.get("/api/sources")
def sources(force: bool = False):
    return {"roots": [str(r) for r in CFG.roots], "items": projects.scan_sources(force)}


@app.get("/api/sources/info")
def source_info(path: str):
    return projects.source_info(path)


# ================================================================ 프로젝트
class CreateReq(BaseModel):
    source: str
    name: str = Field(default="", max_length=120)
    owner: str | None = Field(default=None, max_length=40)
    desc: str = Field(default="", max_length=1000)
    codes: list[str] = Field(default_factory=list)
    statuses: list[str] = Field(default_factory=list)
    stems: list[str] = Field(default_factory=list, max_length=500_000)
    limit: int = Field(default=0, ge=0)
    sample: Literal["first", "random", "spread"] = "first"
    seed: int = 0
    inherit: bool = True
    with_exemplars: bool = True          # 같은 제품의 ★대표를 참고용으로 함께 (전파 기준)
    exclude_in_projects: bool = False
    parts: int = Field(default=1, ge=1, le=50)
    part_owners: list[str] = Field(default_factory=list)
    split_by: Literal["code", "order"] = "code"


@app.get("/api/projects")
def list_projects(archived: bool = True):
    return {"items": projects.list_projects(include_archived=archived)}


@app.post("/api/projects")
def create_project(req: CreateReq, request: Request):
    return {"items": projects.create(req, user_of(request))}


def _project_payload(p: projects.Project) -> dict:
    ds = p.ds
    return {"meta": p.meta, "summary": p.summary(), "names": {int(k): v for k, v in ds.names.items()},
            "keep_holes": ds.keep_holes, "dropped_names": ds.dropped_names, "version": p.version,
            "viewers": p.viewers_now(), "keys": projects.ROW_KEYS, "rows": p.rows(),
            "missing_images": projects.missing_images(ds)}


@app.get("/api/projects/{pid}")
def get_project(pid: str):
    return _project_payload(projects.get(pid))


class MetaReq(BaseModel):
    name: str | None = Field(default=None, max_length=120)
    owner: str | None = Field(default=None, max_length=40)
    desc: str | None = Field(default=None, max_length=1000)
    archived: bool | None = None


@app.patch("/api/projects/{pid}")
def patch_project(pid: str, req: MetaReq):
    return projects.update_meta(pid, req.model_dump())


@app.delete("/api/projects/{pid}")
def delete_project(pid: str, request: Request):
    jobs.cancel_project(pid, user_of(request))
    projects.delete(pid)
    return {"ok": True}


@app.post("/api/projects/{pid}/reload")
def reload_project(pid: str):
    p = projects.get(pid)
    n = projects.relink_missing(p)          # 원본을 고친 뒤면 깨진 이미지 링크도 같이 살린다
    p.reload()
    return {**_project_payload(p), "relinked": n}


class PollReq(BaseModel):
    since: int = 0
    stem: str | None = None


@app.post("/api/projects/{pid}/poll")
def poll(pid: str, req: PollReq, request: Request):
    """몇 초마다: 내가 보는 이미지를 알리고, 그 사이 바뀐 행(자동 라벨·다른 탭)과 보는 사람을 받는다."""
    p = projects.get(pid)
    u = user_of(request)
    with p.lock:
        if request.headers.get("x-user"):          # 이름 없는 요청(스크립트 등)은 보는 사람으로 치지 않음
            p.viewers[u] = (req.stem, time.time())
        reset = req.since <= 0 or p.changed.get("*", 0) > req.since
        stems = None if reset else [s for s, v in p.changed.items() if v > req.since and s != "*"]
        version = p.version
    rows = p.rows(stems) if (reset or stems) else []
    busy = jobs.busy_stems(pid)
    return {"version": version, "reset": reset, "rows": rows, "viewers": p.viewers_now(), "busy": sorted(busy),
            "summary": p.summary()}


# ================================================================ 이미지 한 장
def _item(p: projects.Project, stem: str, me: str | None = None) -> dict:
    ds = p.ds
    if stem not in ds._img_path:
        raise HTTPException(404, f"이미지가 없습니다: {stem}")
    path = ds.image_path(stem)
    W, H = imgcache.size(path)
    with p.lock:
        insts = labels.parse_local(ds.label_text(stem), W, H)
        e = dict(ds.state.get(stem))
        code = ds.code(stem)
        out = {"stem": stem, "w": W, "h": H, "rev": labels.label_rev(ds, stem), "src": ds.label_source(stem),
               "status": ds.state.status(stem), "note": ds.state.note(stem), "exemplar": ds.state.exemplar(stem),
               "code": code, "orig_code": ds.orig_code(stem), "code_changed": bool(ds.state.code(stem)),
               "model_code": ds.model_code(stem), "info": ds.info(stem), "has_auto": ds.has_auto(stem),
               "auto": (e.get("auto") or None) if ds.has_auto(stem) else None, "edited": ds.is_edited(stem),
               "has_original": os.path.exists(ds.original_label_path(stem)), "n_exemplars_code": len(ds.exemplars(code)),
               "train_round": e.get("train_round"), "train_split": e.get("train_split"),
               "train_exclude": e.get("train_exclude"), "refine_reasons": e.get("refine_reasons"),
               "updated": e.get("updated"), "by": e.get("by"), "discussed_in": e.get("discussed_in"), "instances": insts}
        og = p.origins().get(stem)
        if og:                                    # 논의 프로젝트: 이 이미지를 경계로 둔 원래 프로젝트들
            names = p.meta.get("origins") or {}
            out["origins"] = [{"id": o, "name": (names.get(o) or {}).get("name"), "owner": (names.get(o) or {}).get("owner")} for o in og]
    out["viewers"] = sorted(u for u, s in p.viewers_now().items() if s == stem and u != me)
    return out


@app.get("/api/projects/{pid}/item/{stem}")
def get_item(pid: str, stem: str, request: Request):
    p = projects.get(pid)
    u = user_of(request)
    with p.lock:
        if request.headers.get("x-user"):
            p.viewers[u] = (stem, time.time())
    return _item(p, stem, u)


class InstIn(BaseModel):
    cls: int = Field(ge=0)
    x: int
    y: int
    w: int = Field(ge=0)
    h: int = Field(ge=0)
    rle: str | None = None


class SaveReq(BaseModel):
    instances: list[InstIn] = Field(default_factory=list, max_length=2000)
    base_rev: str | None = None
    force: bool = False
    status: Literal["pending", "ok", "reject", "discuss"] | None = None
    exemplar: bool | None = None
    note: str | None = Field(default=None, max_length=2000)


def _row(p: projects.Project, stem: str) -> list:
    r = p.rows([stem])
    return r[0] if r else []


@app.put("/api/projects/{pid}/item/{stem}")
def save_item(pid: str, stem: str, req: SaveReq, request: Request):
    """편집본 저장 (+ 판정·대표·메모를 한 번에). 다른 곳에서 라벨이 바뀌었으면 409."""
    p = projects.get(pid)
    ds = p.ds
    if stem not in ds._img_path:
        raise HTTPException(404, f"이미지가 없습니다: {stem}")
    u = user_of(request)
    W, H = imgcache.size(ds.image_path(stem))
    insts = [i.model_dump() for i in req.instances if i.rle]
    if req.exemplar and not insts:
        raise HTTPException(400, "인스턴스가 없는 이미지는 대표로 지정할 수 없습니다")
    text = labels.to_text(insts, W, H, ds.keep_holes, CFG.save_eps, CFG.save_min_area)
    with p.lock:
        cur = labels.label_rev(ds, stem)
        if req.base_rev and cur != req.base_rev and not req.force:
            return JSONResponse({"detail": "그 사이 이 이미지의 라벨이 바뀌었습니다 (자동 라벨 또는 다른 창). 다시 불러오거나 덮어쓰세요.",
                                 "rev": cur}, status_code=409)
        labels.atomic_write(ds.reviewed_label_path(stem), text)
        kw = {}
        if req.status:
            kw["status"] = req.status
        if req.exemplar is not None:
            kw["exemplar"] = bool(req.exemplar)
            if req.exemplar:
                kw["status"] = "ok"
        if req.note is not None:
            kw["note"] = req.note
        p.set_state(stem, u, **kw)
        return {"rev": labels.label_rev(ds, stem), "row": _row(p, stem), "n": text.count("\n"), "src": "reviewed",
                "status": ds.state.status(stem), "exemplar": ds.state.exemplar(stem)}


class PatchItem(BaseModel):
    status: Literal["pending", "ok", "reject", "discuss"] | None = None
    note: str | None = Field(default=None, max_length=2000)
    exemplar: bool | None = None          # 여기서는 해제만 (지정은 라벨 저장과 함께 PUT)
    code: str | None = Field(default=None, max_length=40)
    code_reset: bool = False


@app.patch("/api/projects/{pid}/item/{stem}")
def patch_item(pid: str, stem: str, req: PatchItem, request: Request):
    p = projects.get(pid)
    ds = p.ds
    if stem not in ds._img_path:
        raise HTTPException(404, f"이미지가 없습니다: {stem}")
    u = user_of(request)
    with p.lock:
        kw = {}
        if req.status:
            kw["status"] = req.status
        if req.note is not None:
            kw["note"] = req.note
        if req.exemplar is False:
            kw["exemplar"] = False
        elif req.exemplar:
            raise HTTPException(400, "대표 지정은 라벨과 함께 저장합니다 (R)")
        if req.code is not None or req.code_reset:
            e = ds.state.data.setdefault(stem, {})
            code = "" if req.code_reset else (req.code or "").strip().upper()
            if not code or code == ds.orig_code(stem):
                e.pop("code", None)
            else:
                e["code"] = code
        p.set_state(stem, u, **kw)
        return {"row": _row(p, stem), "code": ds.code(stem), "status": ds.state.status(stem), "exemplar": ds.state.exemplar(stem)}


@app.post("/api/projects/{pid}/item/{stem}/revert")
def revert_item(pid: str, stem: str, request: Request):
    """편집본을 지우고 자동(없으면 원본) 라벨로. 대표였으면 대표 해제."""
    p = projects.get(pid)
    u = user_of(request)
    with p.lock:
        p.ds.revert(stem)
        kw = {"exemplar": False} if p.ds.state.exemplar(stem) else {}
        p.set_state(stem, u, **kw)
    return _item(p, stem, u)


@app.post("/api/projects/{pid}/item/{stem}/clear_auto")
def clear_auto_item(pid: str, stem: str, request: Request):
    p = projects.get(pid)
    u = user_of(request)
    with p.lock:
        p.ds.clear_auto(stem)
        p.set_state(stem, u)
    return _item(p, stem, u)


class BulkReq(BaseModel):
    stems: list[str] = Field(min_length=1, max_length=500_000)
    action: Literal["status", "code", "code_reset", "code_class", "clear_auto", "clear_exemplar"]
    value: str | None = None


@app.post("/api/projects/{pid}/bulk")
def bulk(pid: str, req: BulkReq, request: Request):
    """목록에서 여러 장을 골라 한 번에 (상태 파일은 끝에 한 번만 저장)."""
    p = projects.get(pid)
    ds = p.ds
    u = user_of(request)
    now = projects.now()
    stems = [s for s in dict.fromkeys(req.stems) if s in ds._img_path]
    result: dict = {"n": len(stems)}
    with p.lock:
        changed = []
        if req.action == "status":
            if req.value not in STATUSES:
                raise HTTPException(400, "판정은 pending / ok / reject / discuss 입니다")
            for s in stems:
                if ds.state.status(s) != req.value:
                    ds.state.data.setdefault(s, {}).update(status=req.value, updated=now, by=u)
                    changed.append(s)
        elif req.action in ("code", "code_reset"):
            code = "" if req.action == "code_reset" else (req.value or "").strip().upper()
            if req.action == "code" and not code:
                raise HTTPException(400, "제품코드를 입력하세요")
            for s in stems:
                e = ds.state.data.setdefault(s, {})
                before = ds.code(s)
                if not code or code == ds.orig_code(s):
                    e.pop("code", None)
                else:
                    e["code"] = code
                if ds.code(s) != before:
                    e.update(updated=now, by=u)
                    changed.append(s)
        elif req.action == "code_class":
            if req.value not in codeclass.MODES:
                raise HTTPException(400, f"모드는 {', '.join(codeclass.MODES)} 입니다")
            r = codeclass.apply_bulk(ds, stems, req.value)
            changed = list(r["changed"])
            for s in changed:
                ds.state.data.setdefault(s, {}).update(updated=now, by=u)
            result.update(same=r["same"], empty=r["empty"], no_class=r["no_class"])
        elif req.action == "clear_auto":
            for s in stems:
                if ds.has_auto(s):
                    os.remove(ds.auto_label_path(s))
                    e = ds.state.data.setdefault(s, {})
                    e.pop("auto", None)
                    e.update(updated=now, by=u)
                    changed.append(s)
        elif req.action == "clear_exemplar":
            for s in stems:
                if ds.state.exemplar(s):
                    ds.state.data.setdefault(s, {}).update(exemplar=False, updated=now, by=u)
                    changed.append(s)
        if changed:
            ds.state.save()
            p.touch(changed)
        result["changed"] = len(changed)
        return {"result": result, "rows": p.rows(stems)}


@app.get("/api/projects/{pid}/image/{stem}")
def image(pid: str, stem: str):
    p = projects.get(pid)
    if stem not in p.ds._img_path:
        raise HTTPException(404, "이미지가 없습니다")
    path = os.path.realpath(p.ds.image_path(stem))
    try:
        st = os.stat(path)
    except FileNotFoundError:
        raise HTTPException(404, f"원본 이미지 파일이 없습니다 (깨진 링크일 수 있음): {path}") from None
    return FileResponse(path, headers={"Cache-Control": "private, max-age=86400", "ETag": f'"{st.st_mtime_ns:x}-{st.st_size:x}"'})


@app.get("/api/projects/{pid}/thumb/{stem}")
def thumb(pid: str, stem: str):
    p = projects.get(pid)
    if stem not in p.ds._img_path:
        raise HTTPException(404, "이미지가 없습니다")
    try:
        t = imgcache.thumb(p.ds.image_path(stem))
    except OSError as e:
        raise HTTPException(404, str(e)) from e
    return FileResponse(t, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=604800"})


class OpReq(BaseModel):
    stem: str
    op: Literal["grabcut", "fill_holes", "keep_largest", "smooth", "split", "cut", "contours", "polys"]
    inst: InstIn
    line: list[list[float]] | None = Field(default=None, max_length=5000)
    polys: list[list[list[float]]] | None = Field(default=None, max_length=200)


@app.post("/api/projects/{pid}/ops")
def mask_op(pid: str, req: OpReq):
    p = projects.get(pid)
    if req.stem not in p.ds._img_path:
        raise HTTPException(404, "이미지가 없습니다")
    return ops.run(p.ds, req.stem, req.op, req.inst.model_dump(), req.line, polys=req.polys)


class SamReq(BaseModel):
    stem: str
    view: list[float] | None = None                  # [x0, y0, x1, y1] 지금 보이는 범위 (큰 이미지에서 크롭 기준)
    points: list[list[float]] = Field(default_factory=list, max_length=64)
    labels: list[int] = Field(default_factory=list, max_length=64)
    box: list[float] | None = None
    multimask: bool = True
    norm: bool = False


@app.post("/api/projects/{pid}/sam")
def sam(pid: str, req: SamReq):
    """편집기 SAM(S) — 대기열을 거치지 않고 바로 모델 서버로 (대화형 우선)."""
    p = projects.get(pid)
    if req.stem not in p.ds._img_path:
        raise HTTPException(404, "이미지가 없습니다")
    if len(req.points) != len(req.labels):
        raise HTTPException(400, "points 와 labels 의 개수가 다릅니다")
    if not req.points and req.box is None:
        raise HTTPException(400, "점이나 상자가 하나는 있어야 합니다")
    img = imgcache.bgr(p.ds.image_path(req.stem))
    return model.segment(img, f"mr:{pid}:{req.stem}", view=req.view, points=req.points, labels=req.labels, box=req.box,
                         multimask=req.multimask and len(req.points) <= 1 and req.box is None, norm=req.norm,
                         prio="interactive")


# ================================================================ 내보내기 · 원본 반영
class ExportReq(BaseModel):
    out: str
    statuses: list[str] = Field(default_factory=lambda: ["ok"])
    val_ratio: float = Field(default=0.1, ge=0.0, le=0.5)
    seed: int = 0
    copy_mode: Literal["copy", "hardlink", "symlink"] = "copy"
    eps: float = Field(default=0.7, ge=0.0, le=5.0)
    min_area: float = Field(default=16.0, ge=0.0)
    keep_excluded: bool = False
    round_name: str | None = Field(default=None, max_length=120)
    overwrite: bool = False


@app.post("/api/projects/{pid}/export")
def export(pid: str, req: ExportReq, request: Request):
    p = projects.get(pid)
    out = projects.safe_out(req.out)
    if out.exists() and any(out.iterdir()) and not req.overwrite:
        raise HTTPException(409, f"폴더가 비어 있지 않습니다: {out} (덮어쓰기를 켜세요)")
    sts = tuple(s for s in req.statuses if s in STATUSES)
    if not sts:
        raise HTTPException(400, "포함할 판정을 고르세요")
    u = user_of(request)

    def run(progress):
        r = export_dataset(p.ds, str(out), statuses=sts, val_ratio=req.val_ratio, seed=req.seed, copy_mode=req.copy_mode,
                           eps=req.eps, min_area=req.min_area, progress=progress, keep_excluded=req.keep_excluded)
        if req.round_name:
            with p.lock:
                import csv
                with open(out / "export_manifest.csv", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        e = p.ds.state.data.setdefault(row["stem"], {})
                        e["train_round"] = req.round_name
                        e["train_split"] = row["split"]
                p.ds.state.save()
                p.touch(p.ds.stems)
        return r

    return tasks.start(f"내보내기 → {out}", u, pid, run)


@app.get("/api/tasks/{tid}")
def task(tid: str):
    return tasks.get(tid)


class MergeReq(BaseModel):
    overwrite: bool = False
    dry_run: bool = True


@app.post("/api/projects/{pid}/merge")
def merge(pid: str, req: MergeReq, request: Request):
    return projects.merge(pid, user_of(request), overwrite=req.overwrite, dry_run=req.dry_run)


# ================================================================ 경계(클래스 논의)
@app.get("/api/discussions/candidates")
def discussion_candidates():
    return {"items": projects.discussion_candidates()}


class DiscussReq(BaseModel):
    source: str
    pids: list[str] = Field(default_factory=list, max_length=500)   # 비면 이 원본의 작업 프로젝트 전부
    name: str = Field(default="", max_length=120)
    desc: str = Field(default="", max_length=2000)
    skip_open: bool = True              # 이미 열린 논의 프로젝트에 들어간 이미지는 빼기


@app.post("/api/discussions")
def create_discussion(req: DiscussReq, request: Request):
    return projects.create_discussion(req, user_of(request))


@app.post("/api/projects/{pid}/writeback")
def writeback(pid: str, req: MergeReq, request: Request):
    return projects.writeback(pid, user_of(request), overwrite=req.overwrite, dry_run=req.dry_run)


# ================================================================ 자동 라벨 대기열
@app.post("/api/projects/{pid}/jobs/preview")
def job_preview(pid: str, req: autolabel.JobReq):
    return autolabel.preview(projects.get(pid), req)


@app.post("/api/projects/{pid}/jobs")
def job_submit(pid: str, req: autolabel.JobReq, request: Request):
    return autolabel.submit(projects.get(pid), req, user_of(request))


@app.get("/api/jobs")
def job_list(pid: str | None = None):
    return jobs.overview(pid)


@app.post("/api/jobs/{jid}/cancel")
def job_cancel(jid: str, request: Request):
    return jobs.cancel(jid, user_of(request))


class PauseReq(BaseModel):
    on: bool


@app.post("/api/jobs/pause")
def job_pause(req: PauseReq, request: Request):
    return jobs.set_paused(req.on, user_of(request))


# ================================================================ 모델
@app.get("/api/model")
def model_status(force: bool = False):
    return model.status(force)


class ChooseReq(BaseModel):
    model: str = Field(min_length=1, max_length=100)


@app.post("/api/model/choose")
def model_choose(req: ChooseReq):
    return model.set_choice(req.model)


@app.post("/api/model/{mid}/{act}")
def model_action(mid: str, act: str):
    return model.action(mid, act)


# ================================================================ 화면
class _Assets(StaticFiles):
    async def get_response(self, path, scope):
        r = await super().get_response(path, scope)
        r.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return r


if (DIST / "assets").is_dir():
    app.mount("/assets", _Assets(directory=DIST / "assets"), name="assets")


@app.get("/{full_path:path}", include_in_schema=False)
def spa(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(404, "없는 API 입니다")
    f = DIST / full_path
    if full_path and f.is_file() and DIST in f.resolve().parents:
        return FileResponse(f)
    if not (DIST / "index.html").exists():
        return JSONResponse({"detail": "화면이 빌드되지 않았습니다 (web/frontend 에서 npm run build)"}, status_code=503)
    return FileResponse(DIST / "index.html", headers={"Cache-Control": "no-cache"})


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log.info("mask-reviewer-web %s:%s (설정 %s, 데이터 %s, 프로젝트 %s, 모델 %s)", CFG.listen_host, CFG.listen_port,
             config.CONFIG_PATH, ", ".join(map(str, CFG.roots)), CFG.projects_dir, CFG.model_url or "끔")
    uvicorn.run(app, host=CFG.listen_host, port=CFG.listen_port, log_level="warning", timeout_keep_alive=30)


if __name__ == "__main__":
    main()
