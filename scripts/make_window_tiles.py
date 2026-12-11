#!/usr/bin/env python3
"""전수 검수 창 데이터셋(merge_review_parts.py 출력)을 원본 프레임에서 다시 잘라 학습·평가용 타일 데이터셋으로 만든다 (2026-11-08).

창 라벨은 0.714 배 창 좌표로 정규화돼 있고 창 이미지는 v5 전처리본이다. 모델은 전처리 층(--pre)을 앞에 달고 원본을 받으므로
원본 프레임의 창(manifest frame,x,y,w,h)을 창 크기(width,height)로 줄여(INTER_AREA, make_review_windows.py 와 같음) 쓰고,
그것을 TILE×TILE(기본 640, stride 320) 타일로 나눈다. 창이 타일보다 작으면 0 으로 채운다. 640 타일 = 원본 896 패치를 640 으로 줄인 것과 같은 배율.

- 판정 ok(train_exclude=0) 창만 쓴다.
- 분할은 프레임 단위: --test-frames 목록 → test, --val-manifest 의 frame → val, 나머지 → train.
- 타일 안 패턴(v5 패턴 가중 w ≥ 0.5) 비율이 --min-pattern 미만이고 라벨이 없는 타일은 버린다 (rov 패치의 패턴 마스크 10% 조건 대신).
- --drop-spot PART:AREA  그 part 의 spot 중 면적(원본 px²) < AREA 인 인스턴스를 train·val 에서 뺀다 (예: 3:60). test 는 그대로.
- 인스턴스는 창 해상도 마스크로 잘라 다시 폴리곤으로 만든다 (잘린 조각 면적 < --min-frag 창 px² 은 버림).
- --scale S  창 크기를 manifest 의 width,height 대신 원본 w,h 에 S 를 곱해 정한다. 창을 만들 때와 같은 규칙
  (make_field_review_windows.py: 각 변 max(32, round(변·S/32)·32), 32 배수)이라 S=0.714 면 manifest 값과 같고, w,h 가 32 배수면
  S=1.0 은 원본 크기 그대로다. 라벨은 창 정규화 좌표라 배율과 무관하다. 안 주면 manifest 의 width,height.

python scripts/make_window_tiles.py MERGED --raw RAW_FRAMES --out OUT --test-frames test_frames.txt --val-manifest VALID/manifest.csv [--drop-spot 3:60] [--scale 1.0]
출력: OUT/{train,val,test}/{images,labels,manifest.csv} + OUT/data.yaml
"""
import argparse
import collections
import csv
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from apply_label_criteria import metrics  # noqa: E402
from mask_reviewer import maskops  # noqa: E402
from preprocess_dataset import pattern_weight  # noqa: E402
from split_by_category import ds_names, read_csv, write_csv  # noqa: E402


ALIGN = 32  # --scale 창 크기 배수 (make_field_review_windows.py --align 기본값)


def read_labels(path):
    out = []
    if os.path.exists(path):
        for ln in open(path):
            p = ln.split()
            if len(p) >= 7:
                out.append((int(p[0]), np.array(p[1:], np.float32).reshape(-1, 2)))
    return out


def starts(n, tile, stride):
    if n <= tile:
        return [0]
    s = list(range(0, n - tile + 1, stride))
    if s[-1] != n - tile:
        s.append(n - tile)
    return s


def job(arg):
    r, split, a = arg
    W, H, w, h, x, y = (int(r[k]) for k in ('width', 'height', 'w', 'h', 'x', 'y'))
    if a.scale is not None:
        W, H = (max(ALIGN, int(round(n * a.scale / ALIGN)) * ALIGN) for n in (w, h))
    frame = cv2.imread(os.path.join(a.raw, r['frame'] + '.png'), cv2.IMREAD_GRAYSCALE)
    crop = frame[y:y + h, x:x + w]
    win = cv2.resize(crop, (W, H), interpolation=cv2.INTER_AREA)
    pw = cv2.resize(pattern_weight(crop)[3], (W, H), interpolation=cv2.INTER_AREA) >= 0.5
    insts = read_labels(os.path.join(a.merged, 'labels', r['stem'] + '.txt'))
    dropped = 0
    if a.drop_part and r['part'] == a.drop_part and split != 'test':  # test 라벨은 두 변형이 같게
        keep = []
        for c, q in insts:
            if c == 0 and metrics(q * [w, h])['area'] < a.drop_area:
                dropped += 1
                continue
            keep.append((c, q))
        insts = keep
    masks = [(c, maskops.polygon_to_mask(q * [W, H], H, W)) for c, q in insts]
    T = a.tile
    Wp, Hp = max(W, T), max(H, T)
    if (Wp, Hp) != (W, H):
        win = cv2.copyMakeBorder(win, 0, Hp - H, 0, Wp - W, cv2.BORDER_CONSTANT, value=0)
        pw = np.pad(pw, ((0, Hp - H), (0, Wp - W)))
        masks = [(c, np.pad(m, ((0, Hp - H), (0, Wp - W)))) for c, m in masks]
    rows = []
    for ty in starts(Hp, T, a.stride):
        for tx in starts(Wp, T, a.stride):
            lines = []
            for c, m in masks:
                sub = m[ty:ty + T, tx:tx + T]
                if np.count_nonzero(sub) < a.min_frag:
                    continue
                ln = maskops.mask_to_yolo_line(c, sub, T, T, 0.7, a.min_frag)
                if ln:
                    lines.append(ln)
            pf = float(pw[ty:ty + T, tx:tx + T].mean())
            if not lines and pf < a.min_pattern:
                continue
            stem = f"{r['stem']}_t{tx:04d}_{ty:04d}"
            dst = os.path.join(a.out, split, 'images', stem + '.png')
            tmp = dst + '.tmp.png'
            cv2.imwrite(tmp, win[ty:ty + T, tx:tx + T])
            os.replace(tmp, dst)
            with open(os.path.join(a.out, split, 'labels', stem + '.txt'), 'w') as f:
                f.write(''.join(ln + '\n' for ln in lines))
            cls = sorted({int(ln.split()[0]) for ln in lines})
            rows.append(dict(stem=stem, window=r['stem'], frame=r['frame'], source=r['source'], part=r['part'], tx=tx, ty=ty,
                             n_inst=len(lines), classes='+'.join(a.names[c] for c in cls),
                             code='+'.join(a.names[c] for c in cls) or 'no_defect', pattern=round(pf, 3)))
    return split, rows, dropped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('merged')
    ap.add_argument('--raw', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--test-frames', required=True)
    ap.add_argument('--val-manifest', required=True)
    ap.add_argument('--tile', type=int, default=640)
    ap.add_argument('--stride', type=int, default=320)
    ap.add_argument('--min-pattern', type=float, default=0.1)
    ap.add_argument('--min-frag', type=float, default=4.0, help='타일에 잘린 조각 최소 면적 (창 px²)')
    ap.add_argument('--drop-spot', default='', help='PART:AREA — 그 part 의 spot 중 원본 면적 < AREA px² 를 뺀다')
    ap.add_argument('--scale', type=float, default=None,
                    help='창 배율 S: 창 크기 = max(32, round(w·S/32)·32) × (h 도 같게). 안 주면 manifest width,height')
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    a.merged, a.raw, a.out = (os.path.abspath(os.path.expanduser(p)) for p in (a.merged, a.raw, a.out))
    a.drop_part, a.drop_area = (a.drop_spot.split(':')[0], float(a.drop_spot.split(':')[1])) if a.drop_spot else ('', 0.0)
    if os.path.exists(a.out):
        sys.exit(f'이미 있음: {a.out}')
    a.names = ds_names(a.merged)  # 4범주 또는 5클래스(not_defect)
    test = set(open(os.path.expanduser(a.test_frames)).read().split())
    val = {r['frame'] for r in csv.DictReader(open(os.path.expanduser(a.val_manifest), newline=''))}
    _, rows = read_csv(os.path.join(a.merged, 'manifest.csv'))
    jobs = []
    for r in rows:
        if r.get('train_exclude', '0') not in ('0', '') or r.get('status', 'ok') != 'ok':
            continue
        split = 'test' if r['frame'] in test else 'val' if r['frame'] in val else 'train'
        jobs.append((r, split, a))
    for s in ('train', 'val', 'test'):
        for sub in ('images', 'labels'):
            os.makedirs(os.path.join(a.out, s, sub))
    out = collections.defaultdict(list)
    n_drop = 0
    with Pool(a.workers) as pool:
        for split, rs, d in pool.imap_unordered(job, jobs, chunksize=2):
            out[split] += rs
            n_drop += d
    fields = ['stem', 'window', 'frame', 'source', 'part', 'tx', 'ty', 'n_inst', 'classes', 'code', 'pattern']
    for s in ('train', 'val', 'test'):
        write_csv(os.path.join(a.out, s, 'manifest.csv'), fields, sorted(out[s], key=lambda d: d['stem']))
        y = dict(path=os.path.join(a.out, s), train='images', val='images', names={i: n for i, n in enumerate(a.names)})
        yaml.safe_dump(y, open(os.path.join(a.out, s, 'dataset.yaml'), 'w', encoding='utf-8'), allow_unicode=True, sort_keys=False)
    y = dict(path=a.out, train='train/images', val='val/images', test='test/images', names={i: n for i, n in enumerate(a.names)},
             source=a.merged, raw=a.raw, tile=a.tile, stride=a.stride, min_pattern=a.min_pattern, drop_spot=a.drop_spot or None,
             **({'scale': a.scale} if a.scale is not None else {}), split=dict(test_frames=a.test_frames, val_manifest=a.val_manifest))
    yaml.safe_dump(y, open(os.path.join(a.out, 'data.yaml'), 'w', encoding='utf-8'), allow_unicode=True, sort_keys=False)
    win_n = collections.Counter(s for _, s, _ in jobs)
    print(f'{a.out}: 창 ' + ', '.join(f'{s} {win_n[s]}' for s in ('train', 'val', 'test')) + f', 뺀 spot {n_drop}')
    for s in ('train', 'val', 'test'):
        inst = collections.Counter()
        for d in out[s]:
            for c in d['classes'].split('+') if d['classes'] else []:
                inst[c] += 1
        print(f'  {s}: 타일 {len(out[s])} (라벨 있음 {sum(1 for d in out[s] if d["n_inst"])}), 클래스별 타일 {dict(inst)}')


if __name__ == '__main__':
    main()
