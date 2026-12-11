"""이미지가 든 아무 폴더 → 검수 데이터셋(images/ labels/ manifest.csv dataset.yaml) 변환. Qt 없음 (웹·CLI 공용).

  python -m mask_reviewer import SRC OUT [--names-from DS] [--code folder] [--copy|--hardlink] [--no-recursive]

찾는 것 (이미지마다):
  - YOLO 라벨: 같은 폴더의 <stem>.txt, 또는 경로의 images/ 를 labels/ 로 바꾼 곳, 또는 ../labels/<stem>.txt
      폴리곤(seg) 줄은 그대로, 상자(det, 5칸) 줄은 네 꼭짓점 폴리곤으로 바꾼다.
  - 클래스 마스크 PNG: masks/<stem>.png (같은 폴더 아래 masks/, 또는 images/ 를 masks/ 로 바꾼 곳).
      픽셀값 v = 클래스 v-1 (0 = 배경, labeling_tool 규약). 떨어진 조각은 따로 인스턴스.
  - 클래스 이름: SRC(또는 그 위 폴더)의 dataset.yaml·data.yaml(names) / defect.yaml(classes) / classes.txt
라벨 폴더를 따로 고르면(labels_dir) 그 안에서만 찾는다: 같은 상대 경로(images/train/x.png ↔ labels/train/x.txt,
  images/·labels/·masks/ 성분은 무시) → 같은 파일 이름 순. .txt 는 YOLO, .png 는 클래스 마스크로 읽는다.
train/val/valid/test 폴더에 있던 이미지는 manifest 의 split 열에 남긴다.
이미지 파일 이름(stem)이 하위 폴더끼리 겹치면 모든 stem 앞에 하위 폴더 경로를 붙인다(a/b/x.png → a__b__x).
원본 폴더는 바꾸지 않는다. 이미지는 기본 심볼릭 링크(디스크를 쓰지 않음), 하드링크(다른 디스크면 복사)·복사도 된다.
"""
from __future__ import annotations

import csv
import os
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import yaml

from .dataset import IMG_EXTS, code_from_stem

SKIP_DIRS = {"labels", "masks", "labels_reviewed", "labels_auto", "aux", "__pycache__"}
NAME_FILES = ("dataset.yaml", "data.yaml", "defect.yaml", "classes.txt", "classes.yaml")
LINK_MODES = ("symlink", "hardlink", "copy")
CODE_FROM = ("stem", "folder", "none")


# ---------------------------------------------------------------- 찾기
def walk_images(src, recursive=True, limit=None, exclude=()):
    """(상대 경로, 절대 경로) 목록. 숨김·라벨·마스크 폴더와 exclude(출력 폴더 등)는 건너뛴다."""
    src = os.path.abspath(src)
    ex = {os.path.abspath(e) for e in exclude}
    out = []
    for d, dirs, files in os.walk(src, followlinks=True):
        dirs[:] = sorted(x for x in dirs if not x.startswith(".") and x not in SKIP_DIRS
                         and os.path.abspath(os.path.join(d, x)) not in ex)
        if not recursive:
            dirs[:] = []
        for f in sorted(files):
            if os.path.splitext(f)[1].lower() in IMG_EXTS and not f.startswith("."):
                p = os.path.join(d, f)
                out.append((os.path.relpath(p, src), p))
                if limit and len(out) >= limit:
                    return out
    return out


def broken_images(imgs, cap=20000):
    """원본 파일이 없는(깨진 링크) 이미지. (수, 어림 여부, 예시 (상대 경로, 가리키는 곳) 또는 None).
    많으면 고르게 2000장만 보고 어림한다."""
    probe = imgs if len(imgs) <= cap else imgs[:: -(-len(imgs) // 2000)]
    bad = [(r, p) for r, p in probe if not os.path.exists(p)]
    n = len(bad) if probe is imgs else round(len(bad) * len(imgs) / max(1, len(probe)))
    ex = (bad[0][0], os.path.realpath(bad[0][1])) if bad else None
    return n, probe is not imgs, ex


def _swap_dir(path_dir, a, b):
    """경로 성분 중 마지막 a 를 b 로 (images → labels)."""
    parts = path_dir.split(os.sep)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == a:
            parts[i] = b
            return os.sep.join(parts)
    return None


def find_label(img_path):
    d, f = os.path.split(img_path)
    stem = os.path.splitext(f)[0]
    cands = [os.path.join(d, stem + ".txt")]
    sw = _swap_dir(d, "images", "labels")
    if sw:
        cands.append(os.path.join(sw, stem + ".txt"))
    cands.append(os.path.join(os.path.dirname(d), "labels", stem + ".txt"))
    for c in cands:
        if os.path.isfile(c):
            return c
    return None


def find_mask(img_path):
    d, f = os.path.split(img_path)
    stem = os.path.splitext(f)[0]
    cands = [os.path.join(d, "masks", stem + ".png")]
    sw = _swap_dir(d, "images", "masks")
    if sw:
        cands.append(os.path.join(sw, stem + ".png"))
    cands.append(os.path.join(os.path.dirname(d), "masks", stem + ".png"))
    for c in cands:
        if os.path.isfile(c) and os.path.abspath(c) != os.path.abspath(img_path):
            return c
    return None


SPLITS = ("train", "val", "valid", "test")
_LBL_EXTS = (".txt", ".png")


def _rel_keys(rel_noext):
    """짝짓기 열쇠: 상대 경로 그대로, 그리고 images/labels/masks 성분을 뺀 것."""
    parts = rel_noext.split(os.sep)
    keys = [os.sep.join(parts)]
    k2 = os.sep.join(x for x in parts if x not in ("images", "labels", "masks"))
    if k2 and k2 != keys[0]:
        keys.append(k2)
    return keys


class LabelIndex:
    """따로 고른 라벨 폴더. 이미지의 상대 경로 → 같은 이름의 파일 이름 순으로 라벨(.txt 우선, 없으면 마스크 .png)을 찾는다."""

    def __init__(self, root):
        self.root = os.path.abspath(root)
        self.by_rel, self.by_stem = {}, {}
        dup = set()
        self.files = 0
        for d, dirs, files in os.walk(self.root, followlinks=True):
            dirs[:] = sorted(x for x in dirs if not x.startswith("."))
            for f in sorted(files):
                stem, ext = os.path.splitext(f)
                if ext.lower() not in _LBL_EXTS or f.startswith(".") or f in NAME_FILES:
                    continue
                p = os.path.join(d, f)
                self.files += 1
                for k in _rel_keys(os.path.splitext(os.path.relpath(p, self.root))[0]):
                    old = self.by_rel.get(k)
                    if old is None or (old.endswith(".png") and p.endswith(".txt")):
                        self.by_rel[k] = p
                old = self.by_stem.get(stem)
                if old is None or (old.endswith(".png") and p.endswith(".txt")):
                    if old is not None and os.path.splitext(old)[1] == ext.lower():
                        dup.add(stem)                 # 같은 이름이 여러 폴더에 → 파일 이름만으로는 짝짓지 않음
                    self.by_stem[stem] = p
                elif os.path.splitext(old)[1] == ext.lower():
                    dup.add(stem)
        for st in dup:
            self.by_stem.pop(st, None)
        self.n_ambiguous = len(dup)

    def find(self, rel_img):
        for k in _rel_keys(os.path.splitext(rel_img)[0]):
            if k in self.by_rel:
                return self.by_rel[k]
        return self.by_stem.get(os.path.splitext(os.path.basename(rel_img))[0])


def split_of(rel):
    for x in os.path.dirname(rel).split(os.sep):
        if x.lower() in SPLITS:
            return x.lower()
    return ""


def read_label(path, keep_holes=True):
    """라벨 파일 하나 → (줄들, 종류 yolo/mask/mask_unreadable, 상자 수, 버린 줄 수)."""
    if path.lower().endswith(".png"):
        got = mask_lines(path, keep_holes=keep_holes)
        return (got or []), ("mask" if got is not None else "mask_unreadable"), 0, 0
    with open(path, encoding="utf-8", errors="replace") as f:
        lines, n_box, n_bad = yolo_lines(f.read())
    return lines, "yolo", n_box, n_bad


def read_names_file(path):
    """dataset.yaml(names) / defect.yaml(classes) / classes.txt → {id: name}."""
    try:
        if path.endswith(".txt"):
            with open(path, encoding="utf-8") as f:
                return {i: ln.strip() for i, ln in enumerate(x for x in f.read().splitlines() if x.strip())}
        with open(path, encoding="utf-8") as f:
            y = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError, UnicodeDecodeError):
        return {}
    names = (y.get("names") or y.get("classes") or {}) if isinstance(y, dict) else {}
    if isinstance(names, list):
        names = dict(enumerate(names))
    try:
        return {int(k): str(v) for k, v in names.items()}
    except (AttributeError, ValueError, TypeError):
        return {}


def find_names(src):
    """SRC 와 그 바로 위 폴더에서 클래스 이름 파일을 찾는다 → (경로, names) 또는 (None, {})."""
    for d in (src, os.path.dirname(os.path.abspath(src))):
        for n in NAME_FILES:
            p = os.path.join(d, n)
            if os.path.isfile(p):
                names = read_names_file(p)
                if names:
                    return p, names
    return None, {}


def make_stems(rels):
    """상대 경로 목록 → stem 목록. 파일 이름이 겹치면 모두 하위 폴더 경로를 붙인다."""
    plain = [os.path.splitext(os.path.basename(r))[0] for r in rels]
    if len(set(plain)) == len(plain):
        return plain, False
    out = []
    for r in rels:
        parts = [x for x in os.path.splitext(r)[0].split(os.sep)[:-1] if x != "images"] + [os.path.splitext(os.path.basename(r))[0]]
        out.append("__".join(parts).replace(" ", "_"))
    if len(set(out)) != len(out):                 # images/ 를 빼서 다시 겹치면 전체 경로로
        out = [os.path.splitext(r)[0].replace(os.sep, "__").replace(" ", "_") for r in rels]
    return out, True


def folder_of(rel):
    """이미지가 든 폴더 이름. images/ 와 train/ val/ 같은 나눔 폴더는 건너뜀 (b/images/train/x.png → b).
    나눔은 manifest 의 split 열에 따로 남으므로 제품코드로 쓰지 않는다."""
    parts = [x for x in os.path.dirname(rel).split(os.sep) if x and x != "images" and x.lower() not in SPLITS]
    return parts[-1] if parts else ""


def inspect(src, recursive=True, limit=300_000, labels_dir=None):
    """변환 전에 보여 줄 요약. labels_dir 를 주면 그 폴더와 짝지은 결과(정확한 수)."""
    src = os.path.abspath(src)
    ex = (os.path.abspath(labels_dir),) if labels_dir else ()
    imgs = walk_images(src, recursive, limit=limit, exclude=ex)
    rels = [r for r, _ in imgs]
    stems, prefixed = make_stems(rels)
    n_lbl = n_mask = n_code = 0
    folders = Counter(os.path.dirname(r) or "." for r in rels)
    # 라벨 찾기는 많으면 앞쪽 2,000장만 보고 비율로 어림한다 (NAS 에서도 빠르게)
    probe = imgs[:2000]
    for _, p in probe:
        if find_label(p):
            n_lbl += 1
        elif find_mask(p):
            n_mask += 1
    k = len(imgs) / max(1, len(probe))
    lab = None
    if labels_dir:
        idx = LabelIndex(labels_dir)
        hit = [idx.find(r) for r in rels]
        used = {h for h in hit if h}
        lab = {"dir": idx.root, "n_files": idx.files, "n_matched": sum(1 for h in hit if h),
               "n_txt": sum(1 for h in hit if h and h.endswith(".txt")), "n_png": sum(1 for h in hit if h and h.endswith(".png")),
               "n_images_without": sum(1 for h in hit if not h), "n_labels_without": idx.files - len(used),
               "n_ambiguous": idx.n_ambiguous,
               "examples": [{"image": r, "label": os.path.relpath(h, idx.root) if h else None} for r, h in list(zip(rels, hit))[:4]]}
    splits = Counter(split_of(r) for r in rels)
    for s in stems:
        n_code += bool(code_from_stem(s))
    npath, names = find_names(src)
    if not names and labels_dir:
        npath, names = find_names(labels_dir)
    n_broken, broken_sampled, broken_ex = broken_images(imgs)
    return {"labels_dir": lab, "splits": {k: v for k, v in splits.items() if k},
        "n_broken": n_broken, "broken_sampled": broken_sampled,
        "broken_example": {"image": broken_ex[0], "target": broken_ex[1]} if broken_ex else None,
        "path": src, "n_images": len(imgs), "truncated": bool(limit and len(imgs) >= limit),
        "is_dataset": os.path.isdir(os.path.join(src, "images")),
        "folders": [{"dir": d, "n": n} for d, n in sorted(folders.items())][:200], "n_folders": len(folders),
        "n_labels_est": round(n_lbl * k), "n_masks_est": round(n_mask * k), "sampled": len(probe) < len(imgs),
        "n_code_from_stem": n_code, "prefixed": prefixed,
        "names_file": npath, "names": names,
        "examples": [{"rel": r, "stem": s} for r, s in list(zip(rels, stems))[:5]],
        "folder_codes": sorted({folder_of(r) for r in rels} - {""})[:50],
    }


# ---------------------------------------------------------------- 변환
def _place(src, dst, mode):
    if os.path.lexists(dst):
        os.remove(dst)
    if mode == "symlink":
        # 끝 파일이 있으면 그 파일로. 깨진 링크면 원본 경로 그대로 — 원본만 고치면 같이 살아난다
        real = os.path.realpath(src)
        os.symlink(real if os.path.exists(real) else os.path.abspath(src), dst)
    elif mode == "hardlink":
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    else:
        shutil.copy2(src, dst)


def yolo_lines(text):
    """YOLO 라벨 글 → 폴리곤 줄 목록. 상자(5칸·6칸=신뢰도 포함)는 사각형으로. (줄들, 상자 수, 버린 줄 수)"""
    out, n_box, n_bad = [], 0, 0
    for ln in text.splitlines():
        v = ln.split()
        if not v:
            continue
        try:
            cls = int(float(v[0]))
            nums = [float(x) for x in v[1:]]
        except ValueError:
            n_bad += 1
            continue
        if len(nums) in (4, 5):
            cx, cy, w, h = nums[:4]
            x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            pts = [x0, y0, x1, y0, x1, y1, x0, y1]
            n_box += 1
        elif len(nums) >= 6:
            pts = nums[: len(nums) // 2 * 2]
        else:
            n_bad += 1
            continue
        pts = [min(1.0, max(0.0, p)) for p in pts]
        out.append(f"{cls} " + " ".join(f"{p:.6f}" for p in pts))
    return out, n_box, n_bad


def mask_lines(mask_path, min_area=16.0, eps=0.7, keep_holes=True):
    """클래스 마스크 PNG(픽셀값 v = 클래스 v-1) → 폴리곤 줄 목록. 떨어진 조각은 따로."""
    import cv2
    import numpy as np

    from . import maskops
    m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    h, w = m.shape[:2]
    lines = []
    for v in np.unique(m):
        if v == 0:
            continue
        binary = (m == v).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                continue
            line = maskops.mask_to_yolo_line(int(v) - 1, lab == i, w, h, eps=eps, min_area=min_area, keep_holes=keep_holes)
            if line:
                lines.append(line)
    return lines


def convert(src, out, *, recursive=True, link_mode="symlink", labels="auto", names=None, code_from="stem",
            keep_holes=True, progress=None, workers=8, labels_dir=None):
    """SRC 의 이미지를 OUT 데이터셋으로. OUT 은 없거나 비어 있어야 한다. 결과 요약 dict."""
    src, out = os.path.abspath(src), os.path.abspath(out)
    if link_mode not in LINK_MODES:
        raise ValueError(f"link_mode: {LINK_MODES}")
    if code_from not in CODE_FROM:
        raise ValueError(f"code_from: {CODE_FROM}")
    if os.path.exists(out) and os.listdir(out):
        raise FileExistsError(f"출력 폴더가 비어 있지 않습니다: {out}")
    idx = LabelIndex(labels_dir) if labels_dir else None
    imgs = walk_images(src, recursive, exclude=(out, out + ".importing") + ((idx.root,) if idx else ()))
    if not imgs:
        raise FileNotFoundError(f"이미지가 없습니다: {src}")
    n_broken, _, bex = broken_images(imgs, cap=len(imgs))
    if n_broken and (n_broken == len(imgs) or link_mode != "symlink"):
        what = "모든 이미지가" if n_broken == len(imgs) else f"이미지 {n_broken}장이"
        raise FileNotFoundError(f"{what} 원본 파일이 없는 깨진 링크입니다 (예: {bex[0]} → {bex[1]}). "
                                "원본 폴더에 실제 이미지를 넣은 뒤 다시 하세요"
                                + ("" if n_broken == len(imgs) else " — 링크 방식이면 깨진 것도 넣고 나중에 원본을 고치면 살아납니다"))
    stems, prefixed = make_stems([r for r, _ in imgs])
    if names is None:
        _, names = find_names(src)
        if not names and labels_dir:
            _, names = find_names(labels_dir)
    names = {int(k): str(v) for k, v in (names or {}).items()}
    tmp = out + ".importing"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(os.path.join(tmp, "images"))
    os.makedirs(os.path.join(tmp, "labels"))
    stat = Counter()
    rows = [None] * len(imgs)
    max_cls = -1

    def one(k):
        rel, p = imgs[k]
        stem = stems[k]
        ext = os.path.splitext(p)[1].lower()
        _place(p, os.path.join(tmp, "images", stem + ext), link_mode)
        lines, kind, n_box, n_bad = [], "none", 0, 0
        lp = None
        if idx is not None:
            lp = idx.find(rel)                       # 고른 라벨 폴더에서만
        elif labels == "auto":
            lp = find_label(p) or find_mask(p)
        if lp:
            lines, kind, n_box, n_bad = read_label(lp, keep_holes)
        if lines:
            with open(os.path.join(tmp, "labels", stem + ".txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        code = code_from_stem(stem) if code_from == "stem" else folder_of(rel) if code_from == "folder" else ""
        cls = sorted({int(ln.split()[0]) for ln in lines})
        return {"stem": stem, "code": code, "source": rel, "folder": os.path.dirname(rel), "split": split_of(rel), "label_src": kind,
                "label_file": os.path.relpath(lp, idx.root if idx else src) if lp else "",
                "n_inst": len(lines), "classes": " ".join(map(str, cls))}, n_box, n_bad

    try:
        with ThreadPoolExecutor(max(1, workers)) as ex:
            for k, (row, n_box, n_bad) in enumerate(ex.map(one, range(len(imgs)))):
                rows[k] = row
                stat[row["label_src"]] += 1
                stat["boxes"] += n_box
                stat["bad_lines"] += n_bad
                stat["instances"] += row["n_inst"]
                if row["classes"]:
                    max_cls = max(max_cls, max(int(c) for c in row["classes"].split()))
                if progress and (k % 50 == 0 or k == len(imgs) - 1):
                    progress(k, len(imgs))
        with open(os.path.join(tmp, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        if not names:
            names = {i: str(i) for i in range(max(max_cls + 1, 1))}
        missing = [c for c in range(max_cls + 1) if c not in names]
        for c in missing:                       # 라벨에 있는데 이름이 없는 클래스는 번호로
            names[c] = str(c)
        y = {"path": out, "train": "images", "val": "images", "names": dict(sorted(names.items())), "keep_holes": bool(keep_holes)}
        with open(os.path.join(tmp, "dataset.yaml"), "w", encoding="utf-8") as f:
            f.write(f"# 이미지 폴더에서 변환: {src}\n")
            yaml.safe_dump(y, f, allow_unicode=True, sort_keys=False)
        if os.path.exists(out):
            os.rmdir(out)                       # 비어 있는 것은 위에서 확인
        os.rename(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    used = {r["label_file"] for r in rows if r["label_file"]}
    return {"out": out, "n_broken": n_broken, "labels_dir": idx.root if idx else None, "n_labels_unused": (idx.files - len(used)) if idx else 0,
            "splits": dict(Counter(r["split"] for r in rows if r["split"])), "n_images": len(imgs), "prefixed": prefixed, "n_yolo": stat["yolo"], "n_mask": stat["mask"],
            "n_none": stat["none"], "n_mask_unreadable": stat["mask_unreadable"], "n_boxes": stat["boxes"],
            "n_bad_lines": stat["bad_lines"], "n_instances": stat["instances"], "names": names,
            "missing_names": missing, "n_code": sum(1 for r in rows if r["code"])}
