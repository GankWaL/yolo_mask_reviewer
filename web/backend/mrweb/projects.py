"""작업자 프로젝트: 원본 데이터셋의 일부(또는 전부)를 작업자마다 따로 검수하는 폴더.

<projects_root>/<id>/ 는 그 자체로 mask_reviewer 데이터셋이다 (CLI·스크립트도 그대로 연다):
  project.json                 이름·작업자·원본·범위·반영 기록
  images/[<split>/]<파일>       원본 이미지로 가는 심볼릭 링크 (복사하지 않음)
  labels/[<split>/]<stem>.txt  원본 의사 라벨로 가는 심볼릭 링크 (원본 labels/ 는 누구도 고치지 않음)
  manifest.csv, dataset.yaml   원본에서 이 프로젝트 이미지만
  labels_reviewed/ labels_auto/ review_state.json   이 프로젝트의 검수 결과 (작업자마다 따로 → 동시에 작업해도 서로 안 겹침)
  .base/source.json .base/project.json             만든 시점의 원본·프로젝트 상태 (원본 반영 때 3자 비교)

경계(클래스 논의): 작업자들이 각자 프로젝트에서 '경계'(discuss)로 둔 이미지를 논의 프로젝트(kind=discuss) 하나로 모아
여럿이 같이 보며 정하고, 정한 결과를 원래 프로젝트들로 돌려보낸다(.base/origins.json 으로 3자 비교). 원본 반영은 각 프로젝트에서 평소대로.

원본에 반영: 프로젝트에서 바뀐 이미지만 원본으로 옮긴다. 원본도 그 사이 바뀌었으면(다른 프로젝트가 먼저 반영 등) 충돌로 보고
기본은 건너뛴다. 원본 labels/ 는 건드리지 않고 원본의 labels_reviewed/·labels_auto/·review_state.json 만 바꾼다.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import random
import re
import secrets
import shutil
import threading
import time
from collections import OrderedDict
from pathlib import Path

import yaml
from fastapi import HTTPException

from mask_reviewer.dataset import STATE_FILE, STATUSES, Dataset

from .config import CFG

log = logging.getLogger("mrweb.projects")

META = "project.json"
BASE = ".base"
ORIGINS = "origins.json"      # 논의 프로젝트: 이미지마다 원래 프로젝트와 그 상태 스냅숏
DISCUSS = "discuss"
TS_KEYS = ("updated", "by")
ROW_KEYS = ["stem", "status", "src", "ex", "code", "ocode", "asrc", "score", "diff", "note", "flags", "split", "upd", "by"]

_cache: OrderedDict[str, "Project"] = OrderedDict()
_cache_lock = threading.Lock()
_source_locks: dict[str, threading.Lock] = {}
_scan_cache: dict = {"at": 0.0, "items": []}
_sum_cache: dict[str, tuple] = {}


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


# ================================================================ 경로 안전
def _under(p: Path, roots: list[Path]) -> bool:
    for r in roots:
        try:
            p.relative_to(r)
            return True
        except ValueError:
            continue
    return False


def inside_dataset(p: Path, roots: list[Path] | None = None) -> Path | None:
    """p 가 데이터셋(images/ 가 있는 폴더)이거나 그 안이면 그 데이터셋. 원본 목록은 데이터셋 안으로 내려가지 않으므로
    거기 만든 폴더는 목록에 안 보인다."""
    for q in (p, *p.parents):
        if not _under(q, CFG.roots if roots is None else roots):
            break
        if (q / "images").is_dir():
            return q
    return None


def safe_source(path: str) -> Path:
    """원본 데이터셋 경로 확인: data_roots 또는 프로젝트 폴더 안이고 images/ 가 있어야 한다."""
    p = Path(os.path.expanduser(path or "")).resolve()
    if not _under(p, CFG.roots + [CFG.projects_dir]):
        raise HTTPException(400, f"원본은 데이터 폴더({', '.join(map(str, CFG.roots))}) 안에 있어야 합니다: {p}")
    if not (p / "images").is_dir():
        raise HTTPException(400, f"images/ 폴더가 없습니다: {p}")
    return p


def safe_out(path: str) -> Path:
    """내보내기 폴더: data_roots 안, 프로젝트 폴더 밖."""
    p = Path(os.path.expanduser(path or "")).resolve()
    if not _under(p, CFG.roots):
        raise HTTPException(400, f"내보내기 폴더는 데이터 폴더({', '.join(map(str, CFG.roots))}) 안이어야 합니다")
    if _under(p, [CFG.projects_dir]):
        raise HTTPException(400, "프로젝트 폴더 안으로는 내보낼 수 없습니다")
    return p


# ================================================================ 원본 찾기
def _count_images(d: Path) -> int:
    n = 0
    exts = (".png", ".jpg", ".jpeg", ".bmp")
    try:
        with os.scandir(d) as it:
            sub = []
            for e in it:
                if e.is_file() and e.name.lower().endswith(exts):
                    n += 1
                elif e.is_dir():
                    sub.append(e.path)
        if n == 0:
            for s in sub:
                with os.scandir(s) as it:
                    n += sum(1 for e in it if e.is_file() and e.name.lower().endswith(exts))
    except OSError:
        pass
    return n


def scan_sources(force: bool = False) -> list[dict]:
    """data_roots 아래 images/ 가 있는 폴더 목록 (1분 캐시)."""
    if not force and time.time() - _scan_cache["at"] < 60:
        return _scan_cache["items"]
    items = []
    for root in CFG.roots:
        if not root.is_dir():
            continue
        stack = [(root, 0)]
        while stack:
            d, depth = stack.pop()
            try:
                subs = sorted((e for e in os.scandir(d) if e.is_dir(follow_symlinks=False) and not e.name.startswith(".")),
                              key=lambda e: e.name)
            except OSError:
                continue
            names = {e.name for e in subs}
            if "images" in names:
                st = d / STATE_FILE
                items.append({"path": str(d), "root": str(root), "rel": str(d.relative_to(root)) or ".",
                              "n_images": _count_images(d / "images"), "has_state": st.exists(),
                              "has_labels": "labels" in names, "mtime": int((st if st.exists() else d).stat().st_mtime)})
                continue          # 데이터셋 안은 더 내려가지 않음
            if depth < CFG.scan_depth:
                stack.extend((Path(e.path), depth + 1) for e in reversed(subs))
    items.sort(key=lambda x: (x["root"], x["rel"]))
    _scan_cache.update(at=time.time(), items=items)
    return items


def source_info(path: str) -> dict:
    p = safe_source(path)
    ds = Dataset(str(p))
    codes: dict[str, dict] = {}
    st_count = {s: 0 for s in STATUSES}
    for s in ds.stems:
        c = ds.code(s)
        e = codes.setdefault(c, {"code": c, "n": 0, "ok": 0, "pending": 0, "reject": 0, "discuss": 0, "ex": 0})
        k = ds.state.status(s)
        e["n"] += 1
        e[k] += 1
        st_count[k] += 1
        e["ex"] += ds.state.exemplar(s)
    used = [m for m in list_projects(include_archived=True) if m.get("source") == str(p)]
    in_proj = {}
    for m in used:
        if m.get("archived"):
            continue
        try:
            for s in project_stems(m["id"]):
                in_proj[s] = in_proj.get(s, 0) + 1
        except OSError:
            pass
    return {"path": str(p), "n": len(ds.stems), "names": ds.names, "keep_holes": ds.keep_holes, "statuses": st_count,
            "codes": sorted(codes.values(), key=lambda e: (e["code"] == "", e["code"])),
            "n_edited": ds.count_edited(), "n_auto": ds.count_auto(), "n_in_projects": len(in_proj),
            "missing_images": missing_images(ds),
            "projects": [{"id": m["id"], "name": m["name"], "owner": m.get("owner"), "n_images": m.get("n_images"),
                          "archived": m.get("archived", False)} for m in used]}


def project_stems(pid: str) -> list[str]:
    d = CFG.projects_dir / pid / "images"
    out = []
    for root, _dirs, files in os.walk(d):
        for f in files:
            out.append(os.path.splitext(f)[0])
    return out


# ================================================================ 스냅숏 (원본 반영용)
def _sha(path: str) -> str | None:
    try:
        with open(path, "rb") as f:
            return hashlib.sha1(f.read()).hexdigest()[:16]
    except OSError:
        return None


def _entry(e: dict | None) -> dict:
    return {k: v for k, v in (e or {}).items() if k not in TS_KEYS}


def snap(ds: Dataset, stems) -> dict:
    return {s: {"s": _entry(ds.state.data.get(s)), "r": _sha(ds.reviewed_label_path(s)), "a": _sha(ds.auto_label_path(s))}
            for s in stems}


# ================================================================ 프로젝트
class Project:
    def __init__(self, pid: str):
        self.id = pid
        self.dir = CFG.projects_dir / pid
        if not (self.dir / META).exists():
            raise HTTPException(404, f"프로젝트가 없습니다: {pid}")
        self.lock = threading.RLock()
        self.meta = json.loads((self.dir / META).read_text(encoding="utf-8"))
        self.ds = Dataset(str(self.dir))
        self.version = 1
        self.changed: dict[str, int] = {}
        self.viewers: dict[str, tuple[str | None, float]] = {}   # 사용자 → (보는 stem, 마지막 신호 시각)
        self.loaded_at = time.time()
        self._origins: dict[str, list[str]] | None = None

    # -- 변경 기록 (화면이 몇 초마다 바뀐 행만 받아 간다)
    def touch(self, stems) -> int:
        with self.lock:
            self.version += 1
            for s in stems:
                self.changed[s] = self.version
            return self.version

    def save_meta(self) -> None:
        tmp = self.dir / (META + ".tmp")
        tmp.write_text(json.dumps(self.meta, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.dir / META)

    def set_state(self, stem: str, user: str | None, **kw) -> None:
        with self.lock:
            if user:
                kw["by"] = user
            self.ds.state.set(stem, **kw)
            self.touch([stem])

    def rows(self, stems=None) -> list[list]:
        ds = self.ds
        with self.lock:
            if stems is not None and len(stems) < 300:      # 몇 장만 바뀌었으면 폴더 전체를 읽지 않는다 (몇 초마다 부름)
                rev = {s for s in stems if os.path.exists(ds.reviewed_label_path(s))}
                aut = {s for s in stems if os.path.exists(ds.auto_label_path(s))}
            else:
                rev = _listing(ds.reviewed_dir)
                aut = _listing(ds.auto_dir)
            out = []
            for s in (ds.stems if stems is None else stems):
                if s not in ds._img_path:
                    continue
                e = ds.state.data.get(s) or {}
                st = e.get("status", "pending")
                st = st if st in STATUSES else "pending"
                a = e.get("auto") or {}
                flags = ("x" if e.get("train_exclude") else "") + ("t" if e.get("train_round") else "")
                out.append([s, st, "r" if s in rev else "a" if s in aut else "o", 1 if e.get("exemplar") else 0,
                            ds.code(s), ds.orig_code(s) if e.get("code") else "", a.get("source", "") if s in aut else "",
                            a.get("score") if s in aut else None, a.get("diff") if s in aut else None, e.get("note", ""), flags,
                            ds.split(s), e.get("updated", ""), e.get("by", "")])
            return out

    def summary(self) -> dict:
        with self.lock:
            c = self.ds.state.counts(self.ds.stems)
            return {"n": len(self.ds.stems), **c, "edited": self.ds.count_edited(), "auto": self.ds.count_auto(),
                    "exemplars": len(self.ds.exemplars())}

    def origins(self) -> dict[str, list[str]]:
        """논의 프로젝트: stem → 그 이미지를 경계로 둔 원래 프로젝트 id 들."""
        if self.meta.get("kind") != DISCUSS:
            return {}
        if self._origins is None:
            try:
                d = json.loads((self.dir / BASE / ORIGINS).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                d = {}
            self._origins = {s: list(v) for s, v in d.items()}
        return self._origins

    def viewers_now(self) -> dict:
        t = time.time()
        return {u: s for u, (s, at) in self.viewers.items() if t - at < 60}

    def reload(self) -> None:
        with self.lock:
            self.meta = json.loads((self.dir / META).read_text(encoding="utf-8"))
            self.ds = Dataset(str(self.dir))
            self._origins = None
            self.version += 1
            self.changed.clear()
            self.changed["*"] = self.version


def _listing(d: str) -> set[str]:
    try:
        return {f[:-4] for f in os.listdir(d) if f.endswith(".txt")}
    except OSError:
        return set()


def get(pid: str) -> Project:
    if not re.fullmatch(r"[A-Za-z0-9_\-]{1,80}", pid or ""):
        raise HTTPException(404, "잘못된 프로젝트 이름입니다")
    with _cache_lock:
        p = _cache.get(pid)
        if p is not None:
            _cache.move_to_end(pid)
            return p
    p = Project(pid)
    with _cache_lock:
        p = _cache.setdefault(pid, p)
        while len(_cache) > 64:
            _cache.popitem(last=False)
    return p


def peek(pid: str) -> Project | None:
    with _cache_lock:
        return _cache.get(pid)


def list_projects(include_archived: bool = True) -> list[dict]:
    root = CFG.projects_dir
    out = []
    if not root.is_dir():
        return out
    for d in root.iterdir():
        mp = d / META
        if d.name.startswith(".") or not mp.is_file():
            continue
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if m.get("archived") and not include_archived:
            continue
        sp = d / STATE_FILE
        mt = sp.stat().st_mtime_ns if sp.exists() else 0
        hit = _sum_cache.get(d.name)
        live = peek(d.name)
        if live is not None:
            m["summary"] = live.summary()
            m["viewers"] = live.viewers_now()
        elif hit and hit[0] == mt:
            m["summary"] = hit[1]
        else:
            try:
                st = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
            except (OSError, ValueError):
                st = {}
            n = int(m.get("n_images") or 0)
            c = {"ok": 0, "pending": 0, "reject": 0, "discuss": 0, "exemplars": 0}
            for e in st.values():
                s = e.get("status", "pending")
                if s in ("ok", "reject", DISCUSS):
                    c[s] += 1
                c["exemplars"] += bool(e.get("exemplar"))
            c["pending"] = max(0, n - c["ok"] - c["reject"] - c["discuss"])
            summ = {"n": n, **c}
            _sum_cache[d.name] = (mt, summ)
            m["summary"] = summ
        m["last_activity"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mt / 1e9)) if mt else m.get("created")
        out.append(m)
    out.sort(key=lambda m: m.get("last_activity") or "", reverse=True)
    return out


def _new_id() -> str:
    return time.strftime("p%Y%m%d-%H%M%S-") + secrets.token_hex(2)


def _select(sds: Dataset, req) -> list[str]:
    stems = list(sds.stems)
    if req.stems:
        want = {s.strip() for s in req.stems if s.strip()}
        stems = [s for s in stems if s in want]
    if req.codes:
        cs = set(req.codes)
        stems = [s for s in stems if sds.code(s) in cs]
    if req.statuses:
        ss = set(req.statuses)
        stems = [s for s in stems if sds.state.status(s) in ss]
    if req.exclude_in_projects:
        used = set()
        for m in list_projects(include_archived=False):
            if m.get("source") == sds.root:
                used.update(project_stems(m["id"]))
        stems = [s for s in stems if s not in used]
    if req.limit and len(stems) > req.limit:
        if req.sample == "random":
            rng = random.Random(req.seed)
            stems = sorted(rng.sample(stems, req.limit))
        elif req.sample == "spread":
            step = len(stems) / req.limit
            stems = [stems[int(i * step)] for i in range(req.limit)]
        else:
            stems = stems[: req.limit]
    return stems


def _split_parts(sds: Dataset, stems: list[str], n: int, by: str) -> list[list[str]]:
    """n 개로 나눈다. by=code 면 제품코드마다 고르게(각 부분에 같은 제품이 비슷하게), order 면 순서대로 잘라서."""
    if n <= 1:
        return [stems]
    if by == "order":
        k, r = divmod(len(stems), n)
        out, i = [], 0
        for j in range(n):
            m = k + (1 if j < r else 0)
            out.append(stems[i:i + m])
            i += m
        return out
    groups: dict[str, list[str]] = {}
    for s in stems:
        groups.setdefault(sds.code(s), []).append(s)
    parts: list[list[str]] = [[] for _ in range(n)]
    # 큰 제품부터 고르게 나눠 담고, 남는 몇 장은 지금 가장 적은 부분으로
    for code in sorted(groups, key=lambda c: -len(groups[c])):
        g = groups[code]
        k, r = divmod(len(g), n)
        i = 0
        order = sorted(range(n), key=lambda j: len(parts[j]))
        for rank, j in enumerate(order):
            m = k + (1 if rank < r else 0)
            parts[j].extend(g[i:i + m])
            i += m
    return [sorted(p) for p in parts]


def link_target(src: str) -> str:
    """링크가 가리킬 곳: 끝 파일이 있으면 그 파일 (중간 프로젝트를 지워도 안 깨지게).
    끝이 깨진 링크면 원본 경로 그대로 — 나중에 원본만 고치면 프로젝트도 같이 살아난다."""
    real = os.path.realpath(src)
    return real if os.path.exists(real) else os.path.abspath(src)


def _link(src: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(link_target(src), dst)


def relink_missing(p: "Project") -> int:
    """프로젝트에서 원본 파일이 없는 이미지 링크를, 원본 데이터셋에 지금 있는 파일로 다시 건다.
    (원본을 나중에 고친 경우 — 예: 깨진 링크였던 원본에 실제 이미지를 넣음). 링크만 바꾸고 실제 파일은 건드리지 않는다."""
    miss = [s for s in p.ds.stems if not os.path.exists(p.ds.image_path(s))]
    if not miss:
        return 0
    try:
        sds = Dataset(str(safe_source(p.meta.get("source", ""))))
    except Exception:  # noqa: BLE001 — 원본이 없어졌으면 고칠 수 없음
        return 0
    have = set(sds.stems)
    n = 0
    with p.lock:
        for s in miss:
            dst = Path(p.ds.image_path(s))
            if s not in have or not dst.is_symlink() or not os.path.exists(sds.image_path(s)):
                continue
            tmp = dst.with_name(dst.name + ".relink")
            if tmp.is_symlink() or tmp.exists():
                tmp.unlink()
            os.symlink(link_target(sds.image_path(s)), tmp)
            os.replace(tmp, dst)
            n += 1
    if n:
        log.info("깨진 이미지 링크 %d개 다시 걺 (%s)", n, p.meta.get("id"))
    return n


def missing_images(ds: Dataset, stems=None, cap: int = 20000) -> dict:
    """원본 파일이 없는(깨진 링크 등) 이미지 수. 많으면 고르게 2000장만 보고 어림한다."""
    stems = list(ds.stems if stems is None else stems)
    probe = stems if len(stems) <= cap else stems[:: -(-len(stems) // 2000)]
    miss = [s for s in probe if not os.path.exists(ds.image_path(s))]
    n = len(miss) if probe is stems else round(len(miss) * len(stems) / max(1, len(probe)))
    out = {"n": n, "of": len(stems), "sampled": probe is not stems, "example": None, "target": None}
    if miss:
        path = ds.image_path(miss[0])
        out["example"] = miss[0]
        out["target"] = os.path.realpath(path)          # 끝내 가리키는 (없는) 곳 — 원인 짐작용
    return out


def _build(pid: str, sds: Dataset, stems: list[str], meta: dict, inherit: bool, refs: list[str] = (),
           label_src: dict | None = None) -> dict:
    """refs: 같은 제품의 ★대표 — 전파 기준으로 쓰도록 라벨·상태를 늘 함께 가져온다 (inherit 와 무관).
    label_src: {stem: Dataset} — 이 이미지들은 검수 결과를 원본 대신 그 데이터셋(예: 원래 프로젝트)에서 가져온다."""
    label_src = label_src or {}
    refs = [s for s in refs if s not in set(stems)]
    stems = list(stems) + refs
    keep = set(refs) | (set(stems) if inherit else set())
    d = CFG.projects_dir / pid
    tmp = CFG.projects_dir / f".building-{pid}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        img_root = Path(sds.images_dir)
        for s in stems:
            ip = Path(sds.image_path(s))
            _link(str(ip), tmp / "images" / ip.relative_to(img_root))
            lp = sds.original_label_path(s)
            if os.path.exists(lp):
                _link(lp, tmp / "labels" / Path(lp).relative_to(sds.labels_dir))
        (tmp / "labels").mkdir(exist_ok=True)
        # manifest.csv: 원본 열 그대로, 이 프로젝트 이미지만
        src_manifest = Path(sds.root) / "manifest.csv"
        if src_manifest.exists():
            want = set(stems)
            with open(src_manifest, newline="", encoding="utf-8") as f:
                rd = csv.DictReader(f)
                fields = rd.fieldnames or ["stem"]
                rows = [r for r in rd if r.get("stem") in want]
            with open(tmp / "manifest.csv", "w", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=fields)
                wr.writeheader()
                wr.writerows(rows)
        # dataset.yaml: 클래스·keep_holes 등 그대로, path 만 이 폴더로
        y = {}
        yp = Path(sds.root) / "dataset.yaml"
        if yp.exists():
            y = yaml.safe_load(yp.read_text(encoding="utf-8")) or {}
        y["path"] = str(d)
        if "names" not in y and sds.names:
            y["names"] = {int(k): v for k, v in sds.names.items()}
        with open(tmp / "dataset.yaml", "w", encoding="utf-8") as f:
            f.write(f"# mask-reviewer-web 프로젝트 {meta['name']} ({meta['owner']}) — 원본 {sds.root}\n")
            yaml.safe_dump(y, f, allow_unicode=True, sort_keys=False)
        state = {}
        if keep:
            for s in (x for x in stems if x in keep):
                lds = label_src.get(s, sds)
                for src, sub in ((lds.reviewed_label_path(s), "labels_reviewed"), (lds.auto_label_path(s), "labels_auto")):
                    if os.path.exists(src):
                        (tmp / sub).mkdir(exist_ok=True)
                        shutil.copy2(src, tmp / sub / os.path.basename(src))
                if s in lds.state.data:
                    state[s] = dict(lds.state.data[s])
        (tmp / STATE_FILE).write_text(json.dumps(state, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
        (tmp / BASE).mkdir()
        (tmp / BASE / "source.json").write_text(json.dumps(snap(sds, stems), ensure_ascii=False), encoding="utf-8")
        meta["n_images"] = len(stems)
        meta["n_refs"] = len(refs)
        (tmp / META).write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        pds = Dataset(str(tmp))
        (tmp / BASE / "project.json").write_text(json.dumps(snap(pds, stems), ensure_ascii=False), encoding="utf-8")
        tmp.rename(d)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return meta


def create(req, user: str) -> list[dict]:
    src = safe_source(req.source)
    sds = Dataset(str(src))
    stems = _select(sds, req)
    if not stems:
        raise HTTPException(400, "조건에 맞는 이미지가 없습니다")
    mi = missing_images(sds, stems)
    if mi["n"] and mi["n"] >= mi["of"]:
        raise HTTPException(400, f"고른 이미지 {mi['of']}장 모두 원본 파일이 없습니다 (깨진 링크). "
                                 f"예: {mi['example']} → {mi['target']} — 원본 폴더에 실제 이미지를 넣은 뒤 만드세요")
    n = max(1, min(int(req.parts or 1), 50))
    if n > len(stems):
        raise HTTPException(400, f"이미지 {len(stems)}장을 {n}개로 나눌 수 없습니다")
    parts = _split_parts(sds, stems, n, req.split_by)
    group = secrets.token_hex(3) if n > 1 else None
    owners = list(req.part_owners or [])
    ex_by_code: dict[str, list[str]] = {}
    if getattr(req, "with_exemplars", True):
        for s in sds.exemplars():
            ex_by_code.setdefault(sds.code(s), []).append(s)
    out = []
    for i, part in enumerate(parts):
        owner = (owners[i] if i < len(owners) and owners[i] else None) or req.owner or user or "이름 없음"
        name = req.name.strip() or Path(src).name
        if n > 1:
            name = f"{name} ({i + 1}/{n})"
        pid = _new_id()
        while (CFG.projects_dir / pid).exists():
            pid = _new_id()
        meta = {"id": pid, "name": name, "owner": owner, "created": now(), "created_by": user, "source": str(src),
                "desc": req.desc or "", "archived": False, "inherit": bool(req.inherit),
                "part": [i + 1, n] if n > 1 else None, "group": group,
                "scope": {"codes": req.codes, "statuses": req.statuses, "n_stems_given": len(req.stems or []),
                          "limit": req.limit, "sample": req.sample, "exclude_in_projects": req.exclude_in_projects,
                          "split_by": req.split_by},
                "merges": []}
        refs: list[str] = []
        if ex_by_code:
            for code in dict.fromkeys(sds.code(s) for s in part):
                refs += ex_by_code.get(code, [])
        out.append(_build(pid, sds, part, meta, bool(req.inherit), refs))
        log.info("프로젝트 생성 %s (%s, %d장) by %s", pid, owner, len(part), user)
    _scan_cache["at"] = 0
    return out


def update_meta(pid: str, changes: dict) -> dict:
    p = get(pid)
    with p.lock:
        for k in ("name", "owner", "desc", "archived"):
            if k in changes and changes[k] is not None:
                p.meta[k] = changes[k]
        p.save_meta()
    return p.meta


def delete(pid: str) -> None:
    p = get(pid)
    trash = CFG.projects_dir / ".trash"
    trash.mkdir(parents=True, exist_ok=True)
    with _cache_lock:
        _cache.pop(pid, None)
    with p.lock:
        p.dir.rename(trash / f"{pid}-{time.strftime('%Y%m%d%H%M%S')}")
    _sum_cache.pop(pid, None)


# ================================================================ 원본에 반영
def _merge_plan(p: Project, sds: Dataset) -> dict:
    base_src = json.loads((p.dir / BASE / "source.json").read_text(encoding="utf-8"))
    base_prj = json.loads((p.dir / BASE / "project.json").read_text(encoding="utf-8"))
    stems = p.ds.stems
    cur_prj = snap(p.ds, stems)
    have = set(sds.stems)
    cur_src = snap(sds, [s for s in stems if s in have])
    apply, conflicts, missing = [], [], []
    for s in stems:
        if cur_prj[s] == base_prj.get(s):
            continue
        if s not in have:
            missing.append(s)
            continue
        if cur_src[s] != base_src.get(s) and cur_src[s] != cur_prj[s]:
            conflicts.append(s)
        elif cur_src[s] != cur_prj[s]:
            apply.append(s)
    return {"apply": apply, "conflicts": conflicts, "missing": missing, "cur_prj": cur_prj, "base_prj": base_prj,
            "base_src": base_src}


def merge(pid: str, user: str, overwrite: bool = False, dry_run: bool = True) -> dict:
    p = get(pid)
    if p.meta.get("kind") == DISCUSS:
        raise HTTPException(400, "논의 프로젝트는 원본이 아니라 원래 프로젝트들로 돌려보냅니다 (각 프로젝트에서 원본에 반영)")
    src = p.meta["source"]
    lk = _source_locks.setdefault(src, threading.Lock())
    with lk, p.lock:
        sds = Dataset(src)
        plan = _merge_plan(p, sds)
        todo = plan["apply"] + (plan["conflicts"] if overwrite else [])
        res = {"apply": len(plan["apply"]), "conflicts": len(plan["conflicts"]), "missing": len(plan["missing"]),
               "apply_stems": plan["apply"][:500], "conflict_stems": plan["conflicts"][:500], "applied": 0, "dry_run": dry_run}
        if dry_run:
            return res
        base_prj, base_src, cur_prj = plan["base_prj"], plan["base_src"], plan["cur_prj"]
        for s in todo:
            for sub, prj_path, src_path in (("r", p.ds.reviewed_label_path(s), sds.reviewed_label_path(s)),
                                            ("a", p.ds.auto_label_path(s), sds.auto_label_path(s))):
                if os.path.exists(prj_path):
                    os.makedirs(os.path.dirname(src_path), exist_ok=True)
                    shutil.copy2(prj_path, src_path)
                elif os.path.exists(src_path) and (base_prj.get(s) or {}).get(sub):
                    os.remove(src_path)          # 프로젝트에서 지운 것(원본 라벨 복원·자동 라벨 삭제)만 원본에서도 지운다
            e = dict(p.ds.state.data.get(s) or {})
            if e:
                e["merged_from"] = p.meta.get("name") or pid
                sds.state.data[s] = e
        if todo:
            sds.state.save()
        new_src = snap(sds, todo)
        for s in todo:
            base_src[s] = new_src[s]
            base_prj[s] = cur_prj[s]
        (p.dir / BASE / "source.json").write_text(json.dumps(base_src, ensure_ascii=False), encoding="utf-8")
        (p.dir / BASE / "project.json").write_text(json.dumps(base_prj, ensure_ascii=False), encoding="utf-8")
        res["applied"] = len(todo)
        p.meta.setdefault("merges", []).append({"at": now(), "by": user, "applied": len(todo), "conflicts": len(plan["conflicts"]),
                                                "overwrite": overwrite})
        p.save_meta()
        log.info("원본 반영 %s → %s: %d장 (충돌 %d, 덮어씀 %s) by %s", pid, src, len(todo), len(plan["conflicts"]), overwrite, user)
        return res


# ================================================================ 경계(클래스 논의) 모으기 · 돌려보내기
def _discuss_stems(p: Project) -> list[str]:
    with p.lock:
        return [s for s in p.ds.stems if p.ds.state.status(s) == DISCUSS]


def _open_discussions(source: str) -> list[dict]:
    return [m for m in list_projects(include_archived=False) if m.get("kind") == DISCUSS and m.get("source") == source]


def discussion_candidates() -> list[dict]:
    """원본마다: 경계 이미지가 있는 작업자 프로젝트·장수와, 이미 열린 논의 프로젝트(에 들어간 장수)."""
    metas = list_projects(include_archived=False)
    out: dict[str, dict] = {}
    for m in metas:
        if m.get("kind") == DISCUSS or not (m.get("summary") or {}).get(DISCUSS):
            continue
        src = m.get("source")
        if src not in out:
            taken: set[str] = set()
            for d in _open_discussions(src):
                taken.update(project_stems(d["id"]))
            out[src] = {"source": src, "projects": [], "_all": set(), "_new": set(), "_taken": taken,
                        "discussions": [{"id": d["id"], "name": d["name"], "owner": d.get("owner"), "summary": d.get("summary"),
                                         "created": d.get("created")} for d in _open_discussions(src)]}
        e = out[src]
        stems = _discuss_stems(get(m["id"]))
        new = [x for x in stems if x not in e["_taken"]]
        e["_all"].update(stems)
        e["_new"].update(new)
        e["projects"].append({"id": m["id"], "name": m["name"], "owner": m.get("owner"), "n": len(stems), "n_new": len(new)})
    res = []
    for e in out.values():
        e["n"], e["n_new"] = len(e.pop("_all")), len(e.pop("_new"))
        e.pop("_taken")
        res.append(e)
    return sorted(res, key=lambda e: -e["n_new"])


def create_discussion(req, user: str) -> dict:
    """작업자 프로젝트들의 경계 이미지를 논의 프로젝트 하나로 모은다. 라벨·메모는 원래 프로젝트의 것(여럿이면 가장 최근에 바꾼 쪽)."""
    src = safe_source(req.source)
    sds = Dataset(str(src))
    mine = [m for m in list_projects(include_archived=False) if m.get("source") == str(src) and m.get("kind") != DISCUSS]
    allowed = {m["id"] for m in mine}
    pids = [x for x in dict.fromkeys(req.pids or []) if x] or sorted(allowed)
    bad = [x for x in pids if x not in allowed]
    if bad:
        raise HTTPException(400, f"이 원본의 작업 프로젝트가 아닙니다: {', '.join(bad)}")
    taken: set[str] = set()
    if req.skip_open:
        for d in _open_discussions(str(src)):
            taken.update(project_stems(d["id"]))
    # stem → {원래 pid: {"o": 그 프로젝트 상태, "d": 논의 프로젝트 상태}} — 마지막으로 맞춘(만든·돌려보낸) 때의 양쪽 스냅숏
    origins: dict[str, dict[str, dict]] = {}
    best: dict[str, tuple[str, Dataset]] = {}       # stem → (가장 최근 updated, 그 프로젝트 데이터셋)
    names: dict[str, dict] = {}
    for opid in pids:
        op = get(opid)
        with op.lock:                                # 스냅숏을 먼저 — 그 뒤 작업자가 고치면 돌려보낼 때 충돌로 잡힌다
            stems = [x for x in op.ds.stems if op.ds.state.status(x) == DISCUSS and x not in taken and x in sds._img_path]
            if not stems:
                continue
            sn = snap(op.ds, stems)
            for x in stems:
                origins.setdefault(x, {})[opid] = {"o": sn[x], "d": None}
                upd = (op.ds.state.data.get(x) or {}).get("updated", "")
                if x not in best or upd > best[x][0]:
                    best[x] = (upd, op.ds)
        names[opid] = {"name": op.meta.get("name"), "owner": op.meta.get("owner"), "n": len(stems)}
    if not origins:
        raise HTTPException(400, "모을 경계 이미지가 없습니다" + (" (이미 열린 논의 프로젝트에 다 들어가 있음)" if taken else ""))
    order = {x: i for i, x in enumerate(sds.stems)}
    stems = sorted(origins, key=lambda x: (sds.code(x), order.get(x, 0)))
    pid = _new_id()
    while (CFG.projects_dir / pid).exists():
        pid = _new_id()
    meta = {"id": pid, "kind": DISCUSS, "name": (req.name or "").strip() or f"경계 논의 {time.strftime('%m-%d')}",
            "owner": user or "이름 없음", "created": now(), "created_by": user, "source": str(src), "desc": req.desc or "",
            "archived": False, "inherit": True, "part": None, "group": None, "origins": names,
            "scope": {"from_projects": list(names), "skip_open": bool(req.skip_open)}, "merges": [], "writebacks": []}
    # _build 가 .building 폴더를 통째로 옮기므로 origins.json 은 다 만든 뒤에 넣는다 (그 전에는 프로젝트로 보이지 않음)
    _build(pid, sds, stems, meta, True, (), {x: best[x][1] for x in stems})
    d = CFG.projects_dir / pid
    base_prj = json.loads((d / BASE / "project.json").read_text(encoding="utf-8"))
    for x, v in origins.items():
        for e in v.values():
            e["d"] = base_prj.get(x)
    (d / BASE / ORIGINS).write_text(json.dumps(origins, ensure_ascii=False), encoding="utf-8")
    log.info("논의 프로젝트 %s: 경계 %d장 (프로젝트 %d개) by %s", pid, len(stems), len(names), user)
    return meta


def writeback(pid: str, user: str, overwrite: bool = False, dry_run: bool = True) -> dict:
    """논의 프로젝트에서 바뀐 이미지를 원래 프로젝트들로 돌려보낸다 (라벨·판정·메모를 논의 결과로 바꿈).
    원래 프로젝트에서도 그 사이 바뀌었으면 충돌 — 기본은 건너뛴다."""
    p = get(pid)
    if p.meta.get("kind") != DISCUSS:
        raise HTTPException(400, "논의 프로젝트가 아닙니다")
    op_path = p.dir / BASE / ORIGINS
    with p.lock:
        origins = json.loads(op_path.read_text(encoding="utf-8"))
        stems = [x for x in p.ds.stems if x in origins]
        cur = snap(p.ds, stems)
        undecided = sum(1 for x in stems if p.ds.state.status(x) == DISCUSS)
        by_proj: dict[str, dict] = {}
        apply: dict[str, list[str]] = {}
        conflict: dict[str, list[str]] = {}
        missing: list[str] = []
        for x in stems:
            for opid, sync in origins[x].items():
                if cur[x] == sync.get("d"):
                    continue                          # 논의 쪽은 지난번(만들 때·돌려보낼 때) 그대로 — 보낼 것 없음
                e = by_proj.setdefault(opid, {"id": opid, **(p.meta.get("origins") or {}).get(opid, {}), "apply": 0, "conflicts": 0})
                try:
                    op = get(opid)
                except HTTPException:
                    e["missing"] = True
                    missing.append(x)
                    continue
                with op.lock:
                    o = snap(op.ds, [x])[x] if x in op.ds._img_path else None
                if o is None:
                    missing.append(x)
                elif o == cur[x]:
                    continue                          # 이미 같음
                elif o == sync.get("o") or overwrite:
                    apply.setdefault(opid, []).append(x)
                    e["apply"] += 1
                else:
                    conflict.setdefault(opid, []).append(x)
                    e["conflicts"] += 1
        a_st = sorted({x for v in apply.values() for x in v})
        c_st = sorted({x for v in conflict.values() for x in v})
        res = {"apply": len(a_st), "conflicts": len(c_st), "missing": len(set(missing)), "undecided": undecided,
               "apply_stems": a_st[:500], "conflict_stems": c_st[:500], "projects": list(by_proj.values()),
               "applied": 0, "dry_run": dry_run}
        if dry_run:
            return res
        name = p.meta.get("name") or pid
        n_pairs = 0
        for opid, xs in apply.items():
            op = get(opid)
            with op.lock:
                for x in xs:
                    for prj_path, dst in ((p.ds.reviewed_label_path(x), op.ds.reviewed_label_path(x)),
                                          (p.ds.auto_label_path(x), op.ds.auto_label_path(x))):
                        if os.path.exists(prj_path):
                            os.makedirs(os.path.dirname(dst), exist_ok=True)
                            shutil.copy2(prj_path, dst)
                        elif os.path.exists(dst):
                            os.remove(dst)            # 논의 결과에 없는 편집본·자동 라벨은 원래 프로젝트에서도 없앤다
                    e = dict(p.ds.state.data.get(x) or {})
                    e["discussed_in"] = name
                    op.ds.state.data[x] = e
                op.ds.state.save()
                op.touch(xs)                          # 그 프로젝트를 열어 둔 화면이 몇 초 안에 새 결과를 받는다
                new = snap(op.ds, xs)
            for x in xs:
                origins[x][opid] = {"o": new[x], "d": cur[x]}
            n_pairs += len(xs)
        op_path.write_text(json.dumps(origins, ensure_ascii=False), encoding="utf-8")
        res["applied"] = len(a_st)
        p.meta.setdefault("writebacks", []).append({"at": now(), "by": user, "applied": len(a_st), "pairs": n_pairs,
                                                    "conflicts": len(c_st), "overwrite": overwrite})
        p.save_meta()
        log.info("논의 결과 돌려보내기 %s: %d장 (%d건, 충돌 %d, 덮어씀 %s) by %s", pid, len(a_st), n_pairs, len(c_st), overwrite, user)
        return res
