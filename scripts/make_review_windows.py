#!/usr/bin/env python3
"""패치 라벨 데이터셋을 프레임 단위 "패턴 창 한 번에 추론" 입력 그대로의 검수 데이터셋으로 만든다 (2026-10-28).

운영 후보(yolo26s 640 Dice + 창 0.714 배 한 번에 추론)가 보는 입력과 같다:
  프레임 → 마스킹 모델(rov 재현, make_defect_patches.Masker) → 패턴 인스턴스 bbox±margin 을 align 배수 창으로 (fullpass_defects.full_windows, 분할·타일 폴백 없음)
  → 창을 scale 배로 축소(INTER_AREA) → v5 전처리 흑백(preprocess_dataset.preprocess_v5) → PNG.
라벨은 패치 라벨(YOLO 폴리곤)을 패치 위치로 프레임 좌표에 합쳐(클래스별 래스터 합집합 → 연결성분) 창으로 잘라 정규화 폴리곤으로 쓴다.
겹치는 패치의 같은 인스턴스는 하나로 합쳐진다. 창 밖에 남는 라벨 픽셀은 frames.csv 의 lost 에 센다.

소스는 여러 개를 줄 수 있고, 같은 프레임이 여러 소스에 있으면 앞 소스가 이긴다:
  --src NAME:PATCH_DS:FRAMES_DIR[:POS_CSV]
    PATCH_DS  images/·labels/·manifest.csv (manifest 에 frame,x,y 가 있으면 그것을 패치 위치로)
    POS_CSV   manifest 에 위치가 없을 때 (locate_old_patches.py 출력: stem,frame,x,y)
출력 OUT/: images/<frame>_x<x>_y<y>.png (같은 꼭짓점의 창이 둘이면 _2, _3 …), labels/, manifest.csv(stem,source,code,n_inst,classes,width,height,frame,x,y,w,h,scale,n_mask), frames.csv, dataset.yaml.
이미 manifest 에 있는 프레임은 건너뛰므로 소스를 더해 다시 돌릴 수 있다.

python scripts/make_review_windows.py --out OUT --src cat4:MASTER:FRAMES --src old260601:OLD_DS:OLD_FRAMES:POS.csv [--scale 0.714] [--workers 8]
"""
import argparse
import csv
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
import make_defect_patches as mp  # noqa: E402
from preprocess_dataset import PREPROCESS_PARAMS, preprocess_v5, to_gray  # noqa: E402
from split_by_category import NEW_NAMES  # noqa: E402

FIELDS = ['stem', 'source', 'code', 'n_inst', 'classes', 'width', 'height', 'frame', 'x', 'y', 'w', 'h', 'scale', 'n_mask']
_W = {}


def full_window(bbox, w, h, margin, align):
    """fullpass_defects.full_windows 와 같은 규칙, 상한 없음."""
    bx, by, bw, bh = bbox
    x1, y1 = max(0, bx - margin), max(0, by - margin)
    x2, y2 = min(w, bx + bw + margin), min(h, by + bh + margin)
    ww = min(((max(1, x2 - x1) + align - 1) // align) * align, w)
    hh = min(((max(1, y2 - y1) + align - 1) // align) * align, h)
    if x1 + ww > w:
        x1 = w - ww
    if y1 + hh > h:
        y1 = h - hh
    return int(x1), int(y1), int(ww), int(hh)


def _init(masking_onnx, cfg):
    _W['masker'] = mp.Masker(masking_onnx)
    _W['cfg'] = cfg


def _read_patch_labels(path, pw, ph):
    out = []
    if not os.path.exists(path):
        return out
    for ln in open(path):
        p = ln.split()
        if len(p) < 7:
            continue
        c = int(p[0])
        pts = np.array(p[1:], np.float32).reshape(-1, 2) * [pw, ph]
        out.append((c, pts))
    return out


def _job(args):
    frame, src, fpath, patches, out = args
    cfg, masker = _W['cfg'], _W['masker']
    img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return frame, src, None, 'no_frame'
    h, w = img.shape
    cls_masks = [np.zeros((h, w), np.uint8) for _ in NEW_NAMES]
    n_patch_inst = 0
    for pstem, px, py, lp, pw, ph in patches:
        for c, pts in _read_patch_labels(lp, pw, ph):
            if not 0 <= c < len(NEW_NAMES):
                continue
            poly = np.round(pts + [px, py]).astype(np.int32)
            cv2.fillPoly(cls_masks[c], [poly], 255)
            n_patch_inst += 1
    masks = masker(img)
    rows = []
    covered = np.zeros((h, w), np.uint8)
    used = set()
    for bbox, _m, _s in masks:
        x, y, ww, hh = full_window(bbox, w, h, cfg['margin'], cfg['align'])
        covered[y:y + hh, x:x + ww] = 1
        sh = max(cfg['align'], int(round(hh * cfg['scale'] / cfg['align'])) * cfg['align'])
        sw = max(cfg['align'], int(round(ww * cfg['scale'] / cfg['align'])) * cfg['align'])
        crop = img[y:y + hh, x:x + ww]
        if (sh, sw) != (hh, ww):
            crop = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA)
        z, wh, bh, _ = preprocess_v5(crop)
        gray = to_gray(z, wh, bh)
        stem = f'{frame}_x{x:04d}_y{y:04d}'
        k = 2
        while stem in used:  # 같은 꼭짓점에서 시작하는 창이 둘(크기만 다름)이면 _2, _3 … 을 붙인다 — 덮어쓰기 사고 방지 (2026-10-28)
            stem = f'{frame}_x{x:04d}_y{y:04d}_{k}'
            k += 1
        used.add(stem)
        ipath = os.path.join(out, 'images', stem + '.png')
        tmp = ipath + '.tmp.png'
        cv2.imwrite(tmp, gray)
        os.replace(tmp, ipath)
        lines, classes = [], set()
        for c, cm in enumerate(cls_masks):
            sub = cm[y:y + hh, x:x + ww]
            if not sub.any():
                continue
            cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in cnts:
                if len(cnt) < 3 or cv2.contourArea(cnt) < cfg['min_area']:
                    continue
                pts = cnt.reshape(-1, 2).astype(np.float64) / [ww, hh]
                pts = np.clip(pts, 0, 1)
                lines.append(f'{c} ' + ' '.join(f'{v:.6f}' for v in pts.reshape(-1)))
                classes.add(c)
        with open(os.path.join(out, 'labels', stem + '.txt'), 'w') as f:
            f.write('\n'.join(lines) + ('\n' if lines else ''))
        code = '+'.join(NEW_NAMES[c] for c in sorted(classes)) if classes else 'no_defect'
        rows.append({'stem': stem, 'source': src, 'code': code, 'n_inst': len(lines), 'classes': '+'.join(NEW_NAMES[c] for c in sorted(classes)),
                     'width': sw, 'height': sh, 'frame': frame, 'x': x, 'y': y, 'w': ww, 'h': hh, 'scale': cfg['scale'], 'n_mask': len(masks)})
    lost = int(sum(int(((cm > 0) & (covered == 0)).sum()) for cm in cls_masks))
    label_px = int(sum(int((cm > 0).sum()) for cm in cls_masks))
    return frame, src, rows, {'n_mask': len(masks), 'n_windows': len(rows), 'n_patches': len(patches), 'patch_inst': n_patch_inst,
                              'label_px': label_px, 'lost_px': lost}


def load_source(spec):
    parts = spec.split(':')
    name, ds, frames_dir = parts[0], parts[1], parts[2]
    pos_csv = parts[3] if len(parts) > 3 else None
    pos = {}
    if pos_csv:
        for r in csv.DictReader(open(pos_csv, newline='')):
            if r['x'] != '':
                pos[r['stem']] = (r['frame'], int(r['x']), int(r['y']))
    by_frame = {}
    mpath = os.path.join(ds, 'manifest.csv')
    rows = list(csv.DictReader(open(mpath, newline=''))) if os.path.exists(mpath) else [{'stem': os.path.splitext(f)[0]} for f in os.listdir(os.path.join(ds, 'images'))]
    n_nopos = 0
    for r in rows:
        s = r['stem']
        if r.get('x') not in (None, '') and r.get('frame'):
            fr, x, y = r['frame'], int(r['x']), int(r['y'])
        elif s in pos:
            fr, x, y = pos[s]
        else:
            n_nopos += 1
            continue
        pw, ph = int(r.get('width') or 896), int(r.get('height') or 896)
        by_frame.setdefault(fr, []).append((s, x, y, os.path.join(ds, 'labels', s + '.txt'), pw, ph))
    fpaths = {os.path.splitext(f)[0]: os.path.join(frames_dir, f) for f in os.listdir(frames_dir) if f.endswith('.png')}
    n_nof = sum(1 for fr in by_frame if fr not in fpaths)
    print(f'{name}: 패치 {len(rows)} → 프레임 {len(by_frame)} (위치 없음 {n_nopos} 패치, 프레임 이미지 없음 {n_nof} 프레임)', flush=True)
    return name, {fr: (fpaths[fr], items) for fr, items in by_frame.items() if fr in fpaths}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--src', action='append', required=True, help='NAME:PATCH_DS:FRAMES_DIR[:POS_CSV]')
    ap.add_argument('--scale', type=float, default=0.714)
    ap.add_argument('--margin', type=int, default=30)
    ap.add_argument('--align', type=int, default=32)
    ap.add_argument('--min-area', type=float, default=2.0, help='창 좌표(원 해상도)에서 버릴 연결성분 면적 px²')
    ap.add_argument('--masking-onnx', default=mp.MASKING_ONNX)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    for sub in ('images', 'labels'):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    mpath, fcsv = os.path.join(out, 'manifest.csv'), os.path.join(out, 'frames.csv')
    rows = list(csv.DictReader(open(mpath, newline=''))) if os.path.exists(mpath) else []
    frows = list(csv.DictReader(open(fcsv, newline=''))) if os.path.exists(fcsv) else []
    done = {r['frame'] for r in frows}
    jobs, seen = [], set(done)
    for spec in a.src:
        name, frames = load_source(spec)
        for fr in sorted(frames):
            if fr in seen:
                continue
            seen.add(fr)
            fpath, items = frames[fr]
            jobs.append((fr, name, fpath, items, out))
    if a.limit:
        jobs = jobs[:a.limit]
    cfg = {'scale': a.scale, 'margin': a.margin, 'align': a.align, 'min_area': a.min_area}
    print(f'처리할 프레임 {len(jobs)} (이미 있음 {len(done)})', flush=True)
    t0 = time.time()
    n = 0
    ffields = ['frame', 'source', 'n_mask', 'n_windows', 'n_patches', 'patch_inst', 'label_px', 'lost_px']
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.masking_onnx, cfg)) as ex:
        for frame, src, r, st in ex.map(_job, jobs, chunksize=2):
            n += 1
            if r is None:
                frows.append({'frame': frame, 'source': src, 'n_mask': '', 'n_windows': 0, 'n_patches': '', 'patch_inst': '', 'label_px': '', 'lost_px': ''})
                continue
            rows += r
            frows.append(dict(frame=frame, source=src, **st))
            if n % 200 == 0:
                print(f'  {n}/{len(jobs)} {time.time() - t0:.0f}s', flush=True)
                _write(mpath, FIELDS, rows); _write(fcsv, ffields, frows)
    _write(mpath, FIELDS, rows); _write(fcsv, ffields, frows)
    y = {'path': out, 'train': 'images', 'val': 'images', 'names': {i: n_ for i, n_ in enumerate(NEW_NAMES)},
         'images': f'프레임의 패턴 창(bbox±{a.margin}, align {a.align})을 {a.scale} 배로 줄여 v5 전처리한 흑백 — yolo26s 640 Dice 창 한 번에 추론 입력과 동일',
         'window': {'margin': a.margin, 'align': a.align, 'scale': a.scale, 'masking_onnx': a.masking_onnx, 'masking_onnx_md5': mp.md5(a.masking_onnx)},
         'preprocess': PREPROCESS_PARAMS, 'labels': '패치 라벨을 프레임 좌표로 합친(클래스별 합집합·연결성분) 뒤 창으로 잘라 정규화', 'sources': a.src}
    with open(os.path.join(out, 'dataset.yaml'), 'w', encoding='utf-8') as f:
        yaml.safe_dump(y, f, allow_unicode=True, sort_keys=False)
    sp = os.path.join(out, 'review_state.json')
    if not os.path.exists(sp):
        open(sp, 'w').write('{}')
    nf = [r for r in frows if r['n_windows'] in (0, '0')]
    print(f'{out}: 창 {len(rows)} / 프레임 {len(frows)} (창 0개 프레임 {len(nf)}), {time.time() - t0:.0f}s')


def _write(path, fields, rows):
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)
    os.replace(tmp, path)


if __name__ == '__main__':
    main()
