"""작업자 PC → 서버로 폴더 올리기.

브라우저(폴더 고르기)나 데스크톱 판(`python -m mask_reviewer upload`)이 같은 API 를 쓴다.
- 파일을 하나씩 PUT 한다. 끊겨도 같은 이름으로 다시 시작하면 이미 받은 파일(크기가 같은 것)은 건너뛴다.
- 받는 동안은 `<가져오기 폴더>/.uploads/<이름>/` (숨김 — 원본 목록·둘러보기에 안 보임)에 모으고,
  끝내기를 누르면 `<가져오기 폴더>/<이름>/` 으로 옮긴다.
- 링크가 아니라 파일 내용을 받으므로, 작업자 PC 에서 링크로 된 이미지도 실제 파일로 올라온다.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path, PurePosixPath

import anyio
from fastapi import HTTPException, Request
from pydantic import BaseModel, Field

from mask_reviewer.dataset import IMG_EXTS

from . import projects
from .config import CFG

EXTS = set(IMG_EXTS) | {".tif", ".tiff", ".webp", ".txt", ".yaml", ".yml", ".csv", ".json"}
MAX_FILE = 512 << 20                 # 파일 하나 최대 512MB
MARGIN = 1 << 30                     # 디스크에 이만큼은 남긴다
META = ".upload.json"
_NAME_BAD = re.compile(r"[^\w.\-가-힣 ()]")


def base() -> Path:
    """올린 폴더가 놓일 곳 = 가져오기 폴더 (비었으면 첫 데이터 폴더)."""
    return Path(os.path.expanduser(CFG.import_root)).resolve() if CFG.import_root else CFG.roots[0]


def clean_name(name: str) -> str:
    n = _NAME_BAD.sub("_", (name or "").strip()).strip(" .")
    if not n or len(n) > 80:
        raise HTTPException(400, "폴더 이름은 1~80자로 적어 주세요")
    return n


def clean_rel(rel: str) -> PurePosixPath:
    r = PurePosixPath((rel or "").replace("\\", "/"))
    if r.is_absolute() or not r.parts or any(p in ("", ".", "..") or p.startswith(".") for p in r.parts):
        raise HTTPException(400, f"올릴 수 없는 경로입니다: {rel}")
    if r.suffix.lower() not in EXTS:
        raise HTTPException(400, f"이 종류의 파일은 받지 않습니다: {rel} (이미지·txt·yaml·csv·json 만)")
    return r


def _stage(name: str) -> Path:
    return base() / ".uploads" / name


def _read_meta(stage: Path) -> dict | None:
    try:
        return json.loads((stage / META).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _have(stage: Path) -> dict[str, int]:
    out = {}
    for d, dirs, files in os.walk(stage):
        dirs[:] = [x for x in dirs if not x.startswith(".")]
        for f in files:
            if f.startswith(".") or f.endswith(".part"):
                continue
            p = os.path.join(d, f)
            out[os.path.relpath(p, stage).replace(os.sep, "/")] = os.path.getsize(p)
    return out


class StartReq(BaseModel):
    name: str = Field(max_length=200)
    n_files: int = Field(ge=1, le=2_000_000)
    total_bytes: int = Field(ge=0)


def start(req: StartReq, user: str) -> dict:
    """새로 시작하거나, 같은 사람이 같은 이름으로 하던 것을 이어 간다. 이미 받은 파일 목록을 돌려준다."""
    name = clean_name(req.name)
    b = base()
    if not projects._under(b, CFG.roots):
        raise HTTPException(400, f"가져오기 폴더가 데이터 폴더 밖입니다: {b} — 설정을 확인하세요")
    ds = projects.inside_dataset(b)
    if ds is not None:
        raise HTTPException(400, f"서버의 가져오기 폴더({b})가 데이터셋 {ds} 안이라, 올려도 원본 목록에 보이지 않습니다 — "
                                 "웹의 설정(톱니바퀴)에서 가져오기 폴더를 데이터셋 밖으로 바꾼 뒤 올리세요")
    dest = b / name
    if dest.exists():
        raise HTTPException(409, f"서버에 같은 이름의 폴더가 이미 있습니다: {dest} — 다른 이름으로 올리세요")
    stage = _stage(name)
    meta = _read_meta(stage) if stage.exists() else None
    if meta and meta.get("by") != user:
        raise HTTPException(409, f"{meta.get('by')} 님이 같은 이름으로 올리는 중입니다 — 다른 이름으로 올리세요")
    have = _have(stage) if stage.exists() else {}
    need = max(0, req.total_bytes - sum(have.values()))
    b.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(b).free
    if need + MARGIN > free:
        raise HTTPException(507, f"서버 디스크 자리가 모자랍니다: 필요 {need / 1e9:.1f}GB, 남은 {free / 1e9:.1f}GB")
    stage.mkdir(parents=True, exist_ok=True)
    meta = {**(meta or {}), "name": name, "by": user, "n_files": req.n_files, "total_bytes": req.total_bytes,
            "started": (meta or {}).get("started") or projects.now(), "touched": projects.now()}
    (stage / META).write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"name": name, "dest": str(dest), "have": have, "resumed": bool(have)}


async def put(name: str, rel: str, request: Request, user: str) -> dict:
    """파일 하나 받기 (본문 = 파일 내용). 받는 중에는 .part 로 두었다가 다 받으면 이름을 바꾼다."""
    name = clean_name(name)
    r = clean_rel(rel)
    stage = _stage(name)
    meta = _read_meta(stage)
    if not meta:
        raise HTTPException(404, "올리기를 먼저 시작하세요")
    if meta.get("by") != user:
        raise HTTPException(409, f"{meta.get('by')} 님이 올리는 중인 폴더입니다")
    n = int(request.headers.get("content-length") or 0)
    if n > MAX_FILE:
        raise HTTPException(413, f"파일이 너무 큽니다 ({n >> 20}MB > {MAX_FILE >> 20}MB): {rel}")
    dst = stage.joinpath(*r.parts)
    part = dst.with_name(dst.name + ".part")
    await anyio.to_thread.run_sync(lambda: dst.parent.mkdir(parents=True, exist_ok=True))
    got = 0
    f = await anyio.to_thread.run_sync(lambda: open(part, "wb"))
    try:
        async for chunk in request.stream():
            got += len(chunk)
            if got > MAX_FILE:
                raise HTTPException(413, f"파일이 너무 큽니다: {rel}")
            await anyio.to_thread.run_sync(f.write, chunk)
    except BaseException:
        f.close()
        part.unlink(missing_ok=True)
        raise
    f.close()
    if n and got != n:
        part.unlink(missing_ok=True)
        raise HTTPException(400, f"받은 크기가 다릅니다 ({got} != {n}): {rel}")
    os.replace(part, dst)
    try:
        os.utime(stage / META)                   # 마지막으로 받은 때 (이어 올리기 목록에 보임)
    except OSError:
        pass
    return {"path": str(r), "size": got}


def finish(name: str, user: str) -> dict:
    """받은 폴더를 가져오기 폴더로 옮긴다. 데이터셋 형식이면 바로 프로젝트를 만들 수 있다."""
    name = clean_name(name)
    stage = _stage(name)
    meta = _read_meta(stage)
    if not meta:
        raise HTTPException(404, "올리는 중인 폴더가 없습니다")
    if meta.get("by") != user:
        raise HTTPException(409, f"{meta.get('by')} 님이 올리는 중인 폴더입니다")
    have = _have(stage)
    if not have:
        raise HTTPException(400, "받은 파일이 없습니다")
    dest = base() / name
    if dest.exists():
        raise HTTPException(409, f"서버에 같은 이름의 폴더가 이미 있습니다: {dest}")
    for p in stage.rglob("*.part"):              # 끊긴 채 남은 조각
        p.unlink(missing_ok=True)
    meta.update({"finished": projects.now(), "n_received": len(have), "bytes_received": sum(have.values())})
    (stage / META).write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    os.rename(stage, dest)
    projects._scan_cache["at"] = 0               # 원본 목록에 바로 보이게
    n_img = sum(1 for k in have if os.path.splitext(k)[1].lower() in IMG_EXTS)
    return {"path": str(dest), "n_files": len(have), "n_images": n_img, "bytes": sum(have.values()),
            "is_dataset": (dest / "images").is_dir(), "has_state": (dest / "review_state.json").exists(),
            "missing": max(0, int(meta.get("n_files", 0)) - len(have))}


def cancel(name: str, user: str) -> dict:
    name = clean_name(name)
    stage = _stage(name)
    meta = _read_meta(stage)
    if not meta:
        return {"ok": True}
    if meta.get("by") != user:
        raise HTTPException(409, f"{meta.get('by')} 님이 올리는 중인 폴더입니다")
    shutil.rmtree(stage, ignore_errors=True)
    return {"ok": True}


def pending() -> list[dict]:
    """끝내지 않은 올리기 (이어 올리기 안내용)."""
    d = base() / ".uploads"
    out = []
    if d.is_dir():
        for s in sorted(d.iterdir()):
            m = _read_meta(s)
            if m:
                h = _have(s)
                out.append({"name": m.get("name", s.name), "by": m.get("by"), "n_files": m.get("n_files"),
                            "n_received": len(h), "total_bytes": m.get("total_bytes"), "bytes_received": sum(h.values()),
                            "started": m.get("started"), "touched": m.get("touched"),
                            "idle_s": int(time.time() - (s / META).stat().st_mtime)})
    return out
