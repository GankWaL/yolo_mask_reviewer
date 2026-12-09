"""오래 걸리는 CPU 작업(내보내기)을 뒤에서 돌리고 진행을 보여 준다. GPU 대기열(jobs)과는 따로 — 내보내기가 자동 라벨을 막지 않게."""
from __future__ import annotations

import logging
import secrets
import threading
import time
import traceback

from fastapi import HTTPException

log = logging.getLogger("mrweb.tasks")
_tasks: dict[str, dict] = {}
_lock = threading.Lock()


def start(name: str, user: str, pid: str | None, fn) -> dict:
    t = {"id": secrets.token_hex(5), "name": name, "user": user, "pid": pid, "state": "running", "i": 0, "n": 0,
         "result": None, "error": None, "started": time.time(), "finished": None}

    def progress(i, n, *_):
        t["i"], t["n"] = i + 1, n

    def run():
        try:
            t["result"] = fn(progress)
            t["state"] = "done"
        except HTTPException as e:
            t["state"], t["error"] = "error", str(e.detail)
        except Exception as e:  # noqa: BLE001
            log.warning("작업 %s 실패\n%s", name, traceback.format_exc())
            t["state"], t["error"] = "error", f"{type(e).__name__}: {e}"
        t["finished"] = time.time()

    with _lock:
        _tasks[t["id"]] = t
        for old in sorted(_tasks.values(), key=lambda x: x["started"])[:-50]:
            _tasks.pop(old["id"], None)
    threading.Thread(target=run, name=f"task-{t['id']}", daemon=True).start()
    return t


def get(tid: str) -> dict:
    t = _tasks.get(tid)
    if t is None:
        raise HTTPException(404, "그런 작업이 없습니다")
    return t


def for_project(pid: str) -> list[dict]:
    return sorted((t for t in _tasks.values() if t["pid"] == pid), key=lambda t: -t["started"])[:10]
