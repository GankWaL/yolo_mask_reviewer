"""화면에서 바꾸는 서버 설정 (데이터 폴더·프로젝트 폴더·모델 서버 등). 바꾸면 바로 적용하고 설정 파일에 남긴다.

로그인이 없는 사무실 내부 도구라 누구나 바꿀 수 있다 — 그래서 시스템 폴더는 막고, 설정 파일의 settings_editable: false 로 잠글 수 있다.
"""
from __future__ import annotations

import logging
import os
import urllib.parse
from dataclasses import asdict
from pathlib import Path

from fastapi import HTTPException
from pydantic import BaseModel, Field

from . import config, jobs, model, projects
from .config import CFG

log = logging.getLogger("mrweb.settings")
_SYSTEM = {"/", "/bin", "/boot", "/dev", "/etc", "/lib", "/lib64", "/proc", "/root", "/run", "/sbin", "/sys", "/usr", "/var", "/tmp"}


def get() -> dict:
    d = asdict(CFG)
    up = {}
    try:
        import json
        up = json.loads(config.CONFIG_PATH.read_text(encoding="utf-8")).get("_updated") or {}
    except (OSError, ValueError):
        pass
    return {"values": d, "resolved": {"data_roots": [str(r) for r in CFG.roots], "projects_root": str(CFG.projects_dir),
                                      "import_root": str(Path(os.path.expanduser(CFG.import_root)).resolve()) if CFG.import_root else str(CFG.roots[0]) if CFG.roots else "",
                                      "cache_dir": str(CFG.cache)},
            "editable": list(config.EDITABLE), "env_locked": config.env_locked(), "settings_editable": bool(CFG.settings_editable),
            "config_path": str(config.CONFIG_PATH), "updated": up}


def _dir(p: str, what: str, create: bool = False, check=None) -> Path:
    """check(경로): 폴더를 만들기 전에 할 검사 (거절할 폴더를 만들어 두지 않게)."""
    if not p or not p.strip():
        raise HTTPException(400, f"{what}: 비어 있습니다")
    r = Path(os.path.expanduser(p.strip())).resolve()
    home = Path.home().resolve()
    if str(r) in _SYSTEM or r == home or r in home.parents:
        raise HTTPException(400, f"{what}: 시스템 폴더나 홈 폴더 자체는 쓸 수 없습니다 ({r})")
    if check:
        check(r)
    if not r.exists():
        if not create:
            raise HTTPException(400, f"{what}: 폴더가 없습니다 ({r})")
        try:
            r.mkdir(parents=True)
        except OSError as e:
            raise HTTPException(400, f"{what}: 폴더를 만들지 못했습니다 ({r}): {e}") from e
    if not r.is_dir():
        raise HTTPException(400, f"{what}: 폴더가 아닙니다 ({r})")
    return r


class SettingsReq(BaseModel):
    data_roots: list[str] | None = Field(default=None, max_length=20)
    projects_root: str | None = None
    import_root: str | None = None
    scan_depth: int | None = Field(default=None, ge=1, le=6)
    model_url: str | None = None
    model: str | None = Field(default=None, max_length=80)
    model_timeout_s: float | None = Field(default=None, ge=5, le=1800)


def update(req: SettingsReq, user: str) -> dict:
    if not CFG.settings_editable:
        raise HTTPException(403, f"설정이 잠겨 있습니다 (설정 파일 {config.CONFIG_PATH} 의 settings_editable)")
    ch = {k: v for k, v in req.model_dump().items() if v is not None and v != getattr(CFG, k)}
    locked = [k for k in ch if k in config.env_locked()]
    if locked:
        raise HTTPException(400, f"환경변수로 정해져 있어 바꿀 수 없습니다: {', '.join(locked)} (서비스 설정에서 빼야 함)")
    roots = CFG.roots
    if "data_roots" in ch:
        vals = [v.strip() for v in ch["data_roots"] if v.strip()]
        if not vals:
            raise HTTPException(400, "데이터 폴더를 하나 이상 정하세요")
        roots = [_dir(v, "데이터 폴더") for v in vals]
        ch["data_roots"] = list(dict.fromkeys(vals))
    proj = CFG.projects_dir
    if "projects_root" in ch:
        if jobs_busy():
            raise HTTPException(409, "자동 라벨 대기열에 남은 작업이 있어 프로젝트 폴더를 바꿀 수 없습니다 (끝나거나 취소한 뒤에)")
        proj = _dir(ch["projects_root"], "프로젝트 폴더", create=True)
        if not os.access(proj, os.W_OK):
            raise HTTPException(400, f"프로젝트 폴더에 쓸 수 없습니다: {proj}")
    if "data_roots" in ch or "projects_root" in ch:
        for r in roots:
            if projects._under(proj, [r]) or projects._under(r, [proj]):
                raise HTTPException(400, f"프로젝트 폴더와 데이터 폴더는 서로 안에 있으면 안 됩니다 ({proj} / {r}) — 프로젝트가 원본 목록에 섞입니다")
    if "import_root" in ch or "data_roots" in ch:
        ir = ch.get("import_root", CFG.import_root)
        if ir:
            def _check(p: Path) -> None:
                if not projects._under(p, roots):
                    raise HTTPException(400, f"가져오기 폴더는 데이터 폴더 안이어야 합니다: {p}")
                ds = projects.inside_dataset(p, roots)
                if ds is not None:
                    raise HTTPException(400, f"가져오기 폴더가 데이터셋 {ds} 안입니다 — 거기 만든 폴더는 원본 목록에 보이지 않습니다. "
                                             f"데이터셋 밖(예: {ds.parent / 'uploads'})으로 정하세요")
            _dir(ir, "가져오기 폴더", create=True, check=_check)
    if "model_url" in ch and ch["model_url"]:
        u = urllib.parse.urlparse(ch["model_url"].strip())
        if u.scheme not in ("http", "https") or not u.netloc:
            raise HTTPException(400, "모델 서버 주소는 http://주소:포트 형식이어야 합니다 (비우면 모델 기능을 끔)")
        ch["model_url"] = ch["model_url"].strip().rstrip("/")
    if not ch:
        return get()
    for k, v in ch.items():
        setattr(CFG, k, v)
    config.save_settings(ch, user)
    # 바로 적용: 캐시 비우기
    projects._scan_cache["at"] = 0
    if "projects_root" in ch:
        with projects._cache_lock:
            projects._cache.clear()
        projects._sum_cache.clear()
    model._st_cache.update(at=0.0, val=None)
    log.info("설정 변경 by %s: %s", user, ch)
    return get()


def jobs_busy() -> bool:
    return bool(jobs._runnable())
