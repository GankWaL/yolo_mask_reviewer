#!/usr/bin/env python3
"""옛 학습셋(896 패치, 이름 `<프레임>_<NNNN>`)의 패치가 원본 프레임 어디서 잘렸는지 픽셀 매칭으로 찾아 CSV 에 쓴다.

패치는 프레임의 무손실 크롭이라 1/4 축소 NCC 상위 봉우리들 → 원 해상도 ±6px 정밀 탐색으로 위치를 정확히(평균 절대차 0) 찾는다.
이미 CSV 에 있는 패치는 건너뛰므로 프레임이 추가되면 다시 돌려 이어 쓸 수 있다.

python scripts/locate_old_patches.py PATCH_DS --frames FRAMES_DIR --out POS_CSV [--workers 8] [--max-diff 1.0]
  PATCH_DS: images/<프레임>_<NNNN>.png   FRAMES_DIR: <프레임>.png (여러 개면 콤마로)
  POS_CSV: stem,frame,x,y,diff  (diff 는 평균 절대차; --max-diff 넘으면 x,y 비움)
"""
import argparse
import csv
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

_FRAME_CACHE = {}


def locate(frame, patch, s=4, search=6, topk=8):
    """1/s 축소 NCC 의 상위 topk 봉우리마다 원 해상도 ±search 정밀 탐색(4px 격자 표본) → 평균 절대차 최소. 줄무늬 패턴은 주기 간격 오정합이
    흔해서 봉우리 하나만 보면 틀린다 (2026-10-28). 반환 (평균 절대차, x, y)."""
    ph, pw = patch.shape[:2]
    t = cv2.resize(patch, (pw // s, ph // s), interpolation=cv2.INTER_AREA)
    f = cv2.resize(frame, (frame.shape[1] // s, frame.shape[0] // s), interpolation=cv2.INTER_AREA)
    r = cv2.matchTemplate(f, t, cv2.TM_CCOEFF_NORMED)
    pi = patch.astype(np.int16)
    ps = pi[::4, ::4]
    best = None
    for _ in range(topk):
        _, mx, _, loc = cv2.minMaxLoc(r)
        if mx < 0.5:
            break
        cx, cy = loc
        r[max(0, cy - 4):cy + 5, max(0, cx - 4):cx + 5] = -1
        x0, y0 = cx * s, cy * s
        cand = None
        for dy in range(-search, search + 1):
            for dx in range(-search, search + 1):
                x, y = x0 + dx, y0 + dy
                if x < 0 or y < 0 or x + pw > frame.shape[1] or y + ph > frame.shape[0]:
                    continue
                d = float(np.abs(frame[y:y + ph:4, x:x + pw:4].astype(np.int16) - ps).mean())
                if cand is None or d < cand[0]:
                    cand = (d, x, y)
        if cand is None:
            continue
        d, x, y = cand
        d = float(np.abs(frame[y:y + ph, x:x + pw].astype(np.int16) - pi).mean())
        if best is None or d < best[0]:
            best = (d, x, y)
            if d == 0:
                return best
    return best


def _job(args):
    frame, fpath, items, patch_dir = args
    fr = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
    out = []
    for stem in items:
        p = cv2.imread(os.path.join(patch_dir, stem + '.png'), cv2.IMREAD_GRAYSCALE)
        if fr is None or p is None:
            out.append((stem, frame, '', '', ''))
            continue
        b = locate(fr, p)
        out.append((stem, frame, b[1], b[2], f'{b[0]:.3f}') if b else (stem, frame, '', '', ''))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('patch_ds')
    ap.add_argument('--frames', required=True, help='프레임 폴더(들), 콤마 구분')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--max-diff', type=float, default=1.0)
    a = ap.parse_args()
    patch_dir = os.path.join(a.patch_ds, 'images')
    frames = {}
    for d in a.frames.split(','):
        for f in os.listdir(d):
            if f.endswith('.png'):
                frames.setdefault(os.path.splitext(f)[0], os.path.join(d, f))
    done = set()
    rows = []
    if os.path.exists(a.out):
        with open(a.out, newline='') as f:
            rows = list(csv.reader(f))[1:]
        done = {r[0] for r in rows}
    by_frame = {}
    n_nof = 0
    for f in sorted(os.listdir(patch_dir)):
        stem = os.path.splitext(f)[0]
        if stem in done:
            continue
        fr = re.sub(r'_\d{4}$', '', stem)
        if fr not in frames:
            n_nof += 1
            continue
        by_frame.setdefault(fr, []).append(stem)
    jobs = [(fr, frames[fr], items, patch_dir) for fr, items in sorted(by_frame.items())]
    print(f'프레임 {len(jobs)} / 패치 {sum(len(j[2]) for j in jobs)} (이미 있음 {len(done)}, 프레임 없음 {n_nof})', flush=True)
    n = 0
    with ProcessPoolExecutor(a.workers) as ex, open(a.out, 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['stem', 'frame', 'x', 'y', 'diff'])
        wr.writerows(rows)
        for out in ex.map(_job, jobs, chunksize=4):
            for stem, fr, x, y, d in out:
                if d != '' and float(d) > a.max_diff:
                    x = y = ''
                wr.writerow([stem, fr, x, y, d])
            n += len(out)
            if n % 2000 < len(out):
                print(f'  {n}', flush=True)
            f.flush()
    bad = sum(1 for r in csv.DictReader(open(a.out)) if r['x'] == '')
    print(f'{a.out}: {sum(1 for _ in open(a.out)) - 1} 행, 못 찾음 {bad}')


if __name__ == '__main__':
    sys.exit(main())
