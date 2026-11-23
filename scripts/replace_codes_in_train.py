#!/usr/bin/env python3
"""학습 목록에서 지정 제품코드 프레임을 빼고, 다른 검수 데이터셋의 같은 코드 프레임을 코드당 상한까지 골라 넣는다 (2026-11-12).

  python scripts/replace_codes_in_train.py --codes 10H231000NT9 10H232000NT9 ... --add-ds REVIEW_DS --out OUT \
      --base DIR1/sort5 DIR2/sort5 --val VAL_DIR1 VAL_DIR2 [--cap 60] [--allow-pending] [--device 0]

  --base   5클래스 학습 폴더들 (images/train, labels/train, manifest.csv 의 stem·code[·split]). 프레임 코드가 --codes 인 프레임을 뺀다.
  --add-ds 넣을 프레임의 mask_reviewer 데이터셋 (325 클래스). 프레임 코드가 --codes 이고 라벨이 있는 프레임 중 확정(ok) 프레임,
           --allow-pending 이면 보류 프레임도 (제외(reject)·train_exclude 는 항상 뺀다). 코드당 --cap 장을 외형 다양성(DINO 크롭 임베딩
           k-means, cap_per_code.py 와 같은 방식)으로 고른다.
  --val    검증 이미지 폴더들 (그대로 val 로 쓴다).

결과 OUT/{images,labels}/{train,heldout} (325 클래스), OUT/sort5/ (같은 프레임 5클래스), manifest.csv (split = train·heldout),
OUT/train_list.txt (기존 학습 − 뺀 코드 + 고른 프레임의 이미지 경로), OUT/sort5_combined.yaml (train = train_list.txt, val = --val).
heldout = 상한에서 빠진 프레임 — 학습에 없으므로 그 코드의 추가 평가에 쓴다. 이미지는 하드링크. 라벨 규칙은 cap_per_code.py 와 같다.
"""
import argparse
import collections
import csv
import os
import sys

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from cap_per_code import label_bbox, pick_diverse  # noqa: E402
from codes_to_sort5 import NAMES as SORT5, edge_none_rule, major_map, major_of  # noqa: E402
from mask_reviewer.dataset import Dataset  # noqa: E402
from reassign_codes import dino_crop_embed  # noqa: E402

IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp')


def base_images(d, drop):
    """5클래스 학습 폴더 d 의 train 이미지 경로 중 프레임 코드가 drop 에 없는 것, 뺀 개수."""
    with open(os.path.join(d, 'manifest.csv'), newline='', encoding='utf-8') as f:
        code = {r['stem']: r['code'] for r in csv.DictReader(f) if r.get('split', 'train') == 'train'}
    keep, dropped = [], collections.Counter()
    idir = os.path.join(d, 'images', 'train')
    for fn in sorted(os.listdir(idir)):
        stem, ext = os.path.splitext(fn)
        if ext.lower() not in IMG_EXT:
            continue
        if stem not in code:
            sys.exit(f'manifest 에 없는 이미지: {os.path.join(idir, fn)}')
        if code[stem] in drop:
            dropped[code[stem]] += 1
        else:
            keep.append(os.path.join(idir, fn))
    return keep, dropped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--codes', nargs='+', required=True)
    ap.add_argument('--add-ds', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--base', nargs='+', required=True)
    ap.add_argument('--val', nargs='+', required=True)
    ap.add_argument('--cap', type=int, default=60)
    ap.add_argument('--allow-pending', action='store_true')
    ap.add_argument('--device', default='0')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f'이미 있습니다: {a.out}')
    codes = set(a.codes)
    base, dropped = [], collections.Counter()
    for d in a.base:
        k, dr = base_images(d, codes)
        base += k
        dropped.update(dr)
        print(f'{d}: 유지 {len(k)}, 뺌 {dict(dr)}')

    ds = Dataset(a.add_ds)
    major = major_map()
    cid = {n: i for i, n in ds.names.items()}
    ok_status = ('ok', 'pending') if a.allow_pending else ('ok',)
    by_code, skipped = collections.defaultdict(list), collections.Counter()
    for s in ds.stems:
        code = ds.code(s)
        if code not in codes:
            skipped['다른 코드'] += 1
            continue
        st = ds.state.status(s)
        man = ds.manifest.get(s, {})
        if st not in ok_status or ds.state.get(s).get('train_exclude') or str(man.get('train_exclude', '0')) in ('1', 'True'):
            skipped[f'상태 {st}'] += 1
            continue
        if major_of(code, major) not in SORT5:
            skipped[f'대분류 없음 {code}'] += 1
            continue
        polys = []
        for l in ds.label_text(s).splitlines():
            w_ = l.split()
            if len(w_) < 7:
                continue
            nm = ds.names.get(int(w_[0]), '')
            if nm == ds.orig_code(s) or nm not in cid or major_of(nm, major) not in SORT5:
                nm = code
            polys.append((nm, ' '.join(w_[1:])))
        if not polys:
            skipped['라벨 없음'] += 1
            continue
        by_code[code].append({'stem': s, 'polys': edge_none_rule(polys), 'status': st,
                              'source': man.get('source', ''), 'label_src': ds.label_source(s)})

    items = []
    for c, rows in by_code.items():
        if len(rows) > a.cap:
            for r in rows:
                img = cv2.imread(ds.image_path(r['stem']))
                h, w = img.shape[:2]
                items.append((r['stem'], ds.image_path(r['stem']), label_bbox(ds.label_text(r['stem']), w, h)))
    os.makedirs(a.out)
    cache = os.path.join(a.out, '.dino.npz')
    emb = dino_crop_embed(items, f'cuda:{a.device}' if a.device.isdigit() else a.device, cache) if items else {}
    if os.path.exists(cache):
        os.remove(cache)

    out_rows, added = [], []
    for c in sorted(by_code):
        rows = by_code[c]
        pick = set(range(len(rows))) if len(rows) <= a.cap else \
            set(pick_diverse(np.stack([emb[r['stem']] for r in rows]), a.cap, a.seed))
        for i, r in enumerate(rows):
            sp = 'train' if i in pick else 'heldout'
            img = ds.image_path(r['stem'])
            for sub in ('', 'sort5'):
                for d in ('images', 'labels'):
                    os.makedirs(os.path.join(a.out, sub, d, sp), exist_ok=True)
                os.link(img, os.path.join(a.out, sub, 'images', sp, os.path.basename(img)))
                with open(os.path.join(a.out, sub, 'labels', sp, r['stem'] + '.txt'), 'w', encoding='utf-8') as f:
                    f.write(''.join(f'{cid[nm] if sub == "" else SORT5.index(major_of(nm, major))} {p}\n' for nm, p in r['polys']))
            if sp == 'train':
                added.append(os.path.abspath(os.path.join(a.out, 'sort5', 'images', sp, os.path.basename(img))))
            out_rows.append({'stem': r['stem'], 'split': sp, 'code': c, 'sort5': major_of(c, major), 'status': r['status'],
                             'source': r['source'], 'label_src': r['label_src'], 'n_inst': len(r['polys']),
                             'n_none': sum(major_of(nm, major) == 'none' for nm, _ in r['polys'])})

    for sub in ('', 'sort5'):
        with open(os.path.join(a.out, sub, 'manifest.csv'), 'w', newline='', encoding='utf-8') as f:
            wr = csv.DictWriter(f, fieldnames=list(out_rows[0]))
            wr.writeheader()
            wr.writerows(out_rows)
        y = {'path': os.path.abspath(os.path.join(a.out, sub)), 'train': 'images/train', 'val': 'images/heldout',
             'names': ds.names if sub == '' else dict(enumerate(SORT5)), 'keep_holes': True}
        with open(os.path.join(a.out, sub, 'dataset.yaml'), 'w', encoding='utf-8') as f:
            f.write(f'# {os.path.abspath(a.add_ds)} 에서 고른 {" ".join(sorted(codes))} (replace_codes_in_train.py), val = 상한에서 빠진 프레임\n')
            yaml.safe_dump(y, f, allow_unicode=True, sort_keys=False)
    lst = os.path.join(a.out, 'train_list.txt')
    with open(lst, 'w', encoding='utf-8') as f:
        f.write('\n'.join(base + added) + '\n')
    comb = {'path': os.path.abspath(os.path.join(a.out, 'sort5')), 'train': os.path.abspath(lst),
            'val': [os.path.abspath(v) for v in a.val], 'names': dict(enumerate(SORT5)), 'keep_holes': True}
    with open(os.path.join(a.out, 'sort5_combined.yaml'), 'w', encoding='utf-8') as f:
        f.write(f'# 학습 = {" + ".join(a.base)} − {" ".join(sorted(codes))} + 고른 프레임 (train_list.txt), 검증 = --val\n')
        yaml.safe_dump(comb, f, allow_unicode=True, sort_keys=False)
    c = collections.Counter((r['split'], r['code']) for r in out_rows)
    print(f'뺀 프레임 {dict(dropped)}, 추가 대상 건너뜀 {dict(skipped)}')
    print(f'고른 프레임 {dict(sorted(c.items()))}')
    print(f'학습 {len(base)} + {len(added)} = {len(base) + len(added)} → {a.out} (sort5_combined.yaml)')


if __name__ == '__main__':
    main()
