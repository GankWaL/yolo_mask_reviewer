"""이미지 폴더 가져오기: data_roots 아래 폴더를 둘러보고, 이미지가 든 아무 폴더를 검수 데이터셋으로 바꾼다.

변환 자체는 mask_reviewer.folder_import (CLI `python -m mask_reviewer import` 와 같음). 여기서는 경로 확인·둘러보기·뒤 작업만.
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import HTTPException
from pydantic import BaseModel, Field

from mask_reviewer import folder_import as fi
from mask_reviewer.dataset import IMG_EXTS

from . import projects, tasks
from .config import CFG


def _in_roots(path: str) -> Path:
    p = Path(os.path.expanduser(path or "")).resolve()
    if not projects._under(p, CFG.roots):
        raise HTTPException(400, f"데이터 폴더({', '.join(map(str, CFG.roots))}) 안이어야 합니다: {p}")
    if projects._under(p, [CFG.projects_dir]):
        raise HTTPException(400, "작업자 프로젝트 폴더 안은 고를 수 없습니다")
    return p


def browse(path: str | None) -> dict:
    """폴더 하나의 하위 폴더 목록 (이미지 수는 바로 안의 것만 센다 — NAS 에서도 빠르게)."""
    if not path:
        return {"path": None, "parent": None, "roots": [str(r) for r in CFG.roots],
                "dirs": [_dir_entry(r, str(r)) for r in CFG.roots if r.is_dir()], "n_images": 0}
    p = _in_roots(path)
    if not p.is_dir():
        raise HTTPException(404, f"폴더가 없습니다: {p}")
    dirs, n_img = [], 0
    try:
        with os.scandir(p) as it:
            ents = sorted(it, key=lambda e: e.name)
    except OSError as e:
        raise HTTPException(400, f"폴더를 읽지 못했습니다: {e}") from e
    for e in ents:
        if e.name.startswith("."):
            continue
        if e.is_dir():
            if len(dirs) < 500:
                dirs.append(_dir_entry(Path(e.path), e.name))
        elif os.path.splitext(e.name)[1].lower() in IMG_EXTS:
            n_img += 1
    parent = str(p.parent) if any(p != r and projects._under(p.parent, [r]) for r in CFG.roots) else None
    return {"path": str(p), "parent": parent, "roots": [str(r) for r in CFG.roots], "dirs": dirs, "n_images": n_img,
            "is_dataset": (p / "images").is_dir()}


def _dir_entry(p: Path, name: str) -> dict:
    n = sub = 0
    try:
        with os.scandir(p) as it:
            for k, e in enumerate(it):
                if k > 20000:
                    break
                if e.name.startswith("."):
                    continue
                if e.is_dir():
                    sub += 1
                elif os.path.splitext(e.name)[1].lower() in IMG_EXTS:
                    n += 1
    except OSError:
        pass
    return {"name": name, "path": str(p), "n_images": n, "n_dirs": sub, "is_dataset": (p / "images").is_dir()}


class InspectReq(BaseModel):
    path: str
    recursive: bool = True
    labels_dir: str | None = None              # 라벨 폴더를 따로 고른 경우 — 짝지은 결과를 정확히 센다


def suggest_labels_dir(p: Path) -> str | None:
    """images/ 를 골랐고 옆에 labels/ 가 있거나, 고른 폴더 안에 labels/ 가 있으면 그것."""
    for c in ((p.parent / "labels") if p.name == "images" else None, p / "labels"):
        if c is not None and c.is_dir():
            return str(c)
    return None


def inspect(req: InspectReq) -> dict:
    p = _in_roots(req.path)
    if not p.is_dir():
        raise HTTPException(404, f"폴더가 없습니다: {p}")
    ld = str(_in_roots(req.labels_dir)) if req.labels_dir else None
    if ld and not Path(ld).is_dir():
        raise HTTPException(404, f"라벨 폴더가 없습니다: {ld}")
    info = fi.inspect(str(p), req.recursive, labels_dir=ld)
    info["suggest_labels_dir"] = suggest_labels_dir(p)
    name = p.parent.name if p.name == "images" else p.name       # .../SEGMENTATION/images → SEGMENTATION
    base = Path(os.path.expanduser(CFG.import_root)).resolve() if CFG.import_root else CFG.roots[0]
    out = base / name
    if out == p or out.exists():
        out = base / f"{name}_ds"                 # 원본이 데이터 폴더 바로 아래면 이름이 같아진다
    k = 2
    while out.exists():
        out = base / f"{name}_ds{k}"
        k += 1
    info["default_out"] = str(out)
    hid = projects.inside_dataset(base)
    info["out_hidden_in"] = str(hid) if hid else None     # 거기 만들면 원본 목록에 안 보임 (화면에서 경고)
    return info


class ImportReq(BaseModel):
    src: str
    out: str
    recursive: bool = True
    link_mode: str = Field(default="symlink", pattern="^(symlink|hardlink|copy)$")
    labels: str = Field(default="auto", pattern="^(auto|none)$")
    names: dict[int, str] | None = None        # 직접 적은 클래스 이름 (None 이면 names_from, 그것도 없으면 폴더에서 찾은 것)
    names_from: str | None = None              # 이름을 가져올 데이터셋 폴더
    code_from: str = Field(default="stem", pattern="^(stem|folder|none)$")
    keep_holes: bool = True
    labels_dir: str | None = None              # 라벨 폴더 따로 지정 (주면 그 안에서만 짝지음)


def start(req: ImportReq, user: str) -> dict:
    src = _in_roots(req.src)
    out = projects.safe_out(req.out)
    if not src.is_dir():
        raise HTTPException(404, f"폴더가 없습니다: {src}")
    if out == src or projects._under(src, [out]):
        raise HTTPException(400, "출력 폴더가 원본 폴더이거나 그 위입니다")
    if out.exists() and any(out.iterdir()):
        raise HTTPException(409, f"출력 폴더가 이미 있고 비어 있지 않습니다: {out}")
    ld = None
    if req.labels_dir:
        ld = _in_roots(req.labels_dir)
        if not ld.is_dir():
            raise HTTPException(404, f"라벨 폴더가 없습니다: {ld}")
    names = req.names
    if names is None and req.names_from:
        names = fi.read_names_file(str(projects.safe_source(req.names_from) / "dataset.yaml")) or None
    if names is not None:
        names = {int(k): str(v).strip() for k, v in names.items() if str(v).strip()}

    def run(progress):
        try:
            r = fi.convert(str(src), str(out), recursive=req.recursive, link_mode=req.link_mode, labels=req.labels,
                           names=names, code_from=req.code_from, keep_holes=req.keep_holes, progress=progress,
                           labels_dir=str(ld) if ld else None)
        except (FileExistsError, FileNotFoundError, PermissionError) as e:
            raise HTTPException(400, str(e)) from e
        projects._scan_cache["at"] = 0           # 원본 목록에 바로 보이게
        r["by"] = user
        return r

    return tasks.start(f"가져오기 {src.name}", user, None, run)
