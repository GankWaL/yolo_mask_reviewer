"""자동 라벨 대기열 — 여러 작업자가 동시에 걸어도 모델 서버(GPU)에는 한 장씩.

설계 (2026-12-08 검토):
- 워커 1개 + 공용 모델 1개. GPU 계산은 모델 서버의 잠금으로 어차피 한 번에 하나라, 작업을 동시에 돌려도 처리량은 늘지 않고
  (전파·임베딩이 서로 줄을 설 뿐) 임베딩 캐시만 밀어내며 모두 늦게 끝난다. 모델을 작업마다 올리면 GPU 메모리만 늘어난다.
- 공정 순번: 순수 FIFO 면 5,000장 작업 뒤에 10장 작업이 몇 시간 기다린다. 이미지 한 장 단위로 작업자를 돌아가며(라운드로빈)
  처리해 작은 작업은 금방 끝나게 한다. 총 GPU 부하·처리량은 FIFO 와 같다.
- 미리 읽기: 다음 차례 이미지를 디스크에서 미리 읽어(디코딩 캐시) GPU 가 쉬는 시간을 줄인다.
- 편집기 클릭(SAM 점·상자)은 이 대기열을 거치지 않고 바로 모델 서버로 간다(prio=interactive). 일괄 요청은 prio=batch 라
  모델 서버가 클릭을 먼저 처리한다 → 대기열이 돌고 있어도 클릭 응답은 일괄 1건 처리 시간 이상 늦어지지 않는다.
- 기록은 cache_dir/jobs.json 에 남겨 서버를 다시 켜도 남은 장부터 이어서 한다 (이미 쓴 결과는 장마다 저장돼 있음).
"""
from __future__ import annotations

import json
import logging
import secrets
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from fastapi import HTTPException

from . import imgcache
from .config import CFG

log = logging.getLogger("mrweb.jobs")

FAIL_STOP = 3            # 모델 서버 오류가 이만큼 이어지면 그 작업을 멈춤
KEEP_DONE = 60           # 끝난 작업 기록을 이만큼만 남김

_cv = threading.Condition()
_jobs: dict[str, dict] = {}
_ctx: dict[str, dict] = {}          # 작업별 임시 캐시 (대표 이미지 등, 저장 안 함)
_state = {"paused": False, "paused_by": None, "current": None, "last_user": None, "saved_at": 0.0, "started": False}
_pre = ThreadPoolExecutor(1, thread_name_prefix="mr-prefetch")
HANDLERS: dict = {}                 # kind → 처리기 (autolabel.py 가 채운다)


def _pub(j: dict) -> dict:
    return {k: v for k, v in j.items() if k != "stems"} | {"total": len(j["stems"])}


def _save(force: bool = False) -> None:
    if not force and time.time() - _state["saved_at"] < 3:
        return
    _state["saved_at"] = time.time()
    p = CFG.cache / "jobs.json"
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"jobs": list(_jobs.values()), "paused": _state["paused"]}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)
    except OSError as e:
        log.warning("작업 기록 저장 실패: %s", e)


def _load() -> None:
    p = CFG.cache / "jobs.json"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    for j in data.get("jobs", []):
        if j.get("state") in ("queued", "running"):
            j["state"] = "queued"          # 다시 켜면 남은 장부터
            j["resumed"] = True
        _jobs[j["id"]] = j
    _state["paused"] = bool(data.get("paused"))


def start() -> None:
    with _cv:
        if _state["started"]:
            return
        _state["started"] = True
        _load()
    threading.Thread(target=_worker, name="mr-jobs", daemon=True).start()


def _runnable() -> list[dict]:
    return [j for j in _jobs.values() if j["state"] in ("queued", "running") and j["done"] < len(j["stems"])]


def _pick(peek: bool = False) -> dict | None:
    """다음 장을 처리할 작업: 작업자를 돌아가며, 한 작업자 안에서는 먼저 건 작업부터."""
    run = sorted(_runnable(), key=lambda j: j["created_ts"])
    if not run:
        return None
    users: list[str] = []
    for j in run:
        if j["user"] not in users:
            users.append(j["user"])
    last = _state["last_user"]
    u = users[(users.index(last) + 1) % len(users)] if last in users else users[0]
    if not peek:
        _state["last_user"] = u
    return next(j for j in run if j["user"] == u)


def _prefetch(j: dict) -> None:
    try:
        from . import projects
        p = projects.get(j["pid"])
        stem = j["stems"][j["done"]]
        imgcache.bgr(p.ds.image_path(stem))
    except Exception:  # noqa: BLE001  미리 읽기 실패는 본 처리에서 다시 만남
        pass


def _worker() -> None:
    while True:
        with _cv:
            while True:
                j = None if _state["paused"] else _pick()
                if j is not None:
                    break
                _state["current"] = None
                _save(force=True)
                _cv.wait(timeout=10)
            stem = j["stems"][j["done"]]
            if j["state"] == "queued":
                j["state"] = "running"
                j["started"] = j.get("started") or time.time()
            _state["current"] = {"job": j["id"], "stem": stem, "since": time.time()}
            nxt = _pick(peek=True)
        if nxt is not None and nxt is not j or (nxt is j and j["done"] + 1 < len(j["stems"])):
            nj = dict(nxt) if nxt is not j else dict(j, done=j["done"] + 1)
            _pre.submit(_prefetch, nj)
        t0 = time.time()
        ctx = _ctx.setdefault(j["id"], {})
        res = None
        err = None
        try:
            h = HANDLERS[j["kind"]]
            res = h.run(j, stem, ctx)
            j["streak"] = 0
        except HTTPException as e:
            err = f"{stem}: {e.detail}"
            if e.status_code >= 500 or e.status_code in (501, 503):
                j["streak"] = j.get("streak", 0) + 1
        except Exception as e:  # noqa: BLE001
            err = f"{stem}: {type(e).__name__}: {e}"
            log.warning("자동 라벨 %s 실패: %s\n%s", j["id"], err, traceback.format_exc()[-1500:])
        dt = time.time() - t0
        with _cv:
            j["done"] += 1
            j["spent"] = round(j.get("spent", 0.0) + dt, 3)
            st = j.setdefault("stats", {})
            if err:
                j["errors"] = j.get("errors", 0) + 1
                j["last_error"] = err[:500]
            elif res:
                for k, v in (res.get("count") or {}).items():
                    st[k] = st.get(k, 0) + v
                if res.get("info"):
                    j["last_info"] = f"{stem}: {res['info']}"[:300]
            if j.get("streak", 0) >= FAIL_STOP:
                j["state"] = "error"
                j["last_error"] = f"모델 서버 오류가 {FAIL_STOP}번 이어져 멈췄습니다 — {j.get('last_error')}"
            if j["state"] == "running" and j["done"] >= len(j["stems"]):
                j["state"] = "done"
            if j["state"] in ("done", "error", "cancelled"):
                j["finished"] = time.time()
                _ctx.pop(j["id"], None)
                try:
                    HANDLERS[j["kind"]].finish(j)
                except Exception:  # noqa: BLE001
                    pass
                _trim()
                _save(force=True)
            else:
                _save()
            _state["current"] = None


def _trim() -> None:
    old = sorted((j for j in _jobs.values() if j["state"] in ("done", "error", "cancelled")), key=lambda j: j["created_ts"])
    for j in old[:-KEEP_DONE]:
        _jobs.pop(j["id"], None)


def submit(pid: str, project_name: str, user: str, kind: str, label: str, params: dict, stems: list[str]) -> dict:
    if kind not in HANDLERS:
        raise HTTPException(400, f"모르는 작업 종류: {kind}")
    if not stems:
        raise HTTPException(400, "대상 이미지가 없습니다")
    j = {"id": secrets.token_hex(5), "pid": pid, "project": project_name, "user": user or "이름 없음", "kind": kind,
         "label": label, "params": params, "stems": list(stems), "done": 0, "state": "queued",
         "created": time.strftime("%Y-%m-%d %H:%M:%S"), "created_ts": time.time(), "started": None, "finished": None,
         "spent": 0.0, "errors": 0, "last_error": None, "last_info": None, "stats": {}}
    with _cv:
        _jobs[j["id"]] = j
        _save(force=True)
        _cv.notify_all()
    log.info("자동 라벨 대기 %s %s %s %d장 by %s", j["id"], kind, pid, len(stems), user)
    return _pub(j)


def cancel(jid: str, user: str) -> dict:
    with _cv:
        j = _jobs.get(jid)
        if j is None:
            raise HTTPException(404, "그런 작업이 없습니다")
        if j["state"] in ("queued", "running"):
            j["state"] = "cancelled"
            j["finished"] = time.time()
            j["cancelled_by"] = user
            _ctx.pop(jid, None)
            _save(force=True)
        return _pub(j)


def set_paused(on: bool, user: str) -> dict:
    with _cv:
        _state["paused"] = bool(on)
        _state["paused_by"] = user if on else None
        _save(force=True)
        _cv.notify_all()
    return overview()


def cancel_project(pid: str, user: str) -> None:
    with _cv:
        for j in _jobs.values():
            if j["pid"] == pid and j["state"] in ("queued", "running"):
                j["state"] = "cancelled"
                j["finished"] = time.time()
                j["cancelled_by"] = user
        _save(force=True)


def busy_stems(pid: str) -> set[str]:
    """이 프로젝트에서 지금 자동 라벨이 계산 중인 이미지."""
    cur = _state.get("current")
    if not cur:
        return set()
    j = _jobs.get(cur["job"])
    return {cur["stem"]} if j and j["pid"] == pid else set()


def overview(pid: str | None = None) -> dict:
    with _cv:
        run = sorted(_runnable(), key=lambda j: j["created_ts"])
        users = list(dict.fromkeys(j["user"] for j in run))
        out = []
        for j in sorted(_jobs.values(), key=lambda j: -j["created_ts"]):
            if pid and j["pid"] != pid:
                continue
            d = _pub(j)
            left = len(j["stems"]) - j["done"]
            if j["state"] in ("queued", "running") and left > 0:
                per = j["spent"] / j["done"] if j["done"] else None
                d["eta_s"] = round(per * left * max(1, len(users)), 0) if per else None
                d["share"] = len(users)
            out.append(d)
        cur = _state.get("current")
        return {"jobs": out[:80], "paused": _state["paused"], "paused_by": _state["paused_by"],
                "current": dict(cur) if cur else None, "active_users": users,
                "queued_images": sum(len(j["stems"]) - j["done"] for j in run)}
