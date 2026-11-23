#!/usr/bin/env python3
"""rov 인식기 기록 검수셋(import_rov_record.py 산출, 검수 완료)을 학습·검증 폴더로 나눈다 (2026-11-12).

  python scripts/make_office_trainval.py REVIEW_DS --out OUT --val-blocks 195:20261111_18 195:20261111_19 ... [--base-train T.yaml --base-val V.yaml]

  REVIEW_DS    검수 데이터셋 (images/ labels*/ review_state.json manifest.csv). 확정(ok) 프레임만 쓴다. 보류·제외는 버린다.
  --val-blocks 검증으로 뗄 촬영 묶음 `<PC>:<YYYYMMDD_HH>` (PC = manifest source 의 office_<PC>_… , 시각 = stem 앞 11자).
               같은 물체가 연이어 찍히므로 프레임 단위가 아니라 PC·시간대 묶음 단위로 뗀다.
  --base-train/--base-val  함께 학습·검증할 5클래스 dataset.yaml (기본 train_class159/sort5, valid_class163/sort5).

결과 OUT/{images,labels}/{train,val} (제품코드 325 클래스), OUT/sort5/ (같은 프레임 5클래스), manifest.csv,
OUT/sort5_combined.yaml (train = 기본 학습 + 사무실 train, val = 고정 검증 + 사무실 val). 이미지는 하드링크.
라벨 규칙은 cap_per_code.py 와 같다: 인스턴스 클래스는 라벨대로, 원래 코드와 같던 인스턴스는 재지정 코드로, 가장자리 작은 제품은 none
(edge_none_rule). 검증 프레임은 같은 코드 중복을 가장 넓은 것만 남긴다 (drop_same_code_dups).
"""
import argparse
import collections
import csv
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from codes_to_sort5 import NAMES as SORT5, drop_same_code_dups, edge_none_rule, major_map, major_of  # noqa: E402
from mask_reviewer.dataset import Dataset  # noqa: E402

YD = os.path.expanduser('~/jhw/data/SL/yolo26_dataset')


def split_list(yaml_path, key):
    with open(yaml_path, encoding='utf-8') as f:
        y = yaml.safe_load(f) or {}
    root = y.get('path') or os.path.dirname(os.path.abspath(yaml_path))
    v = y[key] if isinstance(y[key], list) else [y[key]]
    return [it if os.path.isabs(it) else os.path.normpath(os.path.join(root, it)) for it in v]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('review_ds')
    ap.add_argument('--out', required=True)
    ap.add_argument('--val-blocks', nargs='+', required=True, metavar='PC:YYYYMMDD_HH')
    ap.add_argument('--base-train', default=f'{YD}/train_class159/sort5/dataset.yaml')
    ap.add_argument('--base-val', default=f'{YD}/valid_class163/sort5/dataset.yaml')
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f'이미 있습니다: {a.out}')
    ds = Dataset(a.review_ds)
    major = major_map()
    cid = {n: i for i, n in ds.names.items()}
    val_blocks = set(a.val_blocks)
    rows, skipped = [], collections.Counter()
    for s in ds.stems:
        st = ds.state.status(s)
        if st != 'ok':
            skipped[st] += 1
            continue
        src = ds.manifest.get(s, {}).get('source', '')
        pc = src.split('_')[1] if src.startswith('office_') else src
        code = ds.code(s)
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
        sp = 'val' if f'{pc}:{s[:11]}' in val_blocks else 'train'
        polys = edge_none_rule(polys)
        if sp == 'val':
            polys = drop_same_code_dups(polys, code)
        img = ds.image_path(s)
        for sub in ('', 'sort5'):
            for d in ('images', 'labels'):
                os.makedirs(os.path.join(a.out, sub, d, sp), exist_ok=True)
            os.link(img, os.path.join(a.out, sub, 'images', sp, os.path.basename(img)))
            with open(os.path.join(a.out, sub, 'labels', sp, s + '.txt'), 'w', encoding='utf-8') as f:
                f.write(''.join(f'{cid[nm] if sub == "" else SORT5.index(major_of(nm, major))} {p}\n' for nm, p in polys))
        rows.append({'stem': s, 'split': sp, 'source': src, 'block': f'{pc}:{s[:11]}', 'code': code,
                     'sort5': major_of(code, major), 'n_inst': len(polys),
                     'n_none': sum(major_of(nm, major) == 'none' for nm, _ in polys),
                     'rov_category': ds.manifest.get(s, {}).get('rov_category', ''), 'label_src': ds.label_source(s)})
    if not rows:
        sys.exit('확정 프레임이 없습니다')
    for sub in ('', 'sort5'):
        with open(os.path.join(a.out, sub, 'manifest.csv'), 'w', newline='', encoding='utf-8') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        names = ds.names if sub == '' else dict(enumerate(SORT5))
        y = {'path': os.path.abspath(os.path.join(a.out, sub)), 'train': 'images/train', 'val': 'images/val',
             'names': names, 'keep_holes': True}
        with open(os.path.join(a.out, sub, 'dataset.yaml'), 'w', encoding='utf-8') as f:
            f.write(f'# {os.path.abspath(a.review_ds)} 확정 프레임 (make_office_trainval.py), val = 촬영 묶음 {" ".join(sorted(val_blocks))}\n')
            yaml.safe_dump(y, f, allow_unicode=True, sort_keys=False)
    sp_dirs = {sp: os.path.abspath(os.path.join(a.out, 'sort5', 'images', sp)) for sp in ('train', 'val')}
    comb = {'path': os.path.abspath(os.path.join(a.out, 'sort5')),
            'train': split_list(a.base_train, 'train') + [sp_dirs['train']],
            'val': split_list(a.base_val, 'val') + [sp_dirs['val']],
            'names': dict(enumerate(SORT5)), 'keep_holes': True}
    with open(os.path.join(a.out, 'sort5_combined.yaml'), 'w', encoding='utf-8') as f:
        f.write(f'# 학습 = {a.base_train} + 사무실 train, 검증 = {a.base_val} + 사무실 val (make_office_trainval.py)\n')
        yaml.safe_dump(comb, f, allow_unicode=True, sort_keys=False)
    c = collections.Counter((r['split'], r['source']) for r in rows)
    print(f'프레임 {dict(sorted(c.items()))}, 건너뜀 {dict(skipped)}')
    print('코드', dict(collections.Counter((r['split'], r['code']) for r in rows).most_common()))
    print(f'→ {a.out} (sort5_combined.yaml)')


if __name__ == '__main__':
    main()
