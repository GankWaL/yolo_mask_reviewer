#!/usr/bin/env python3
"""조건에 맞는 인스턴스가 든 패치만 모아 검수 툴용 폴더를 만든다 (라벨은 그 패치의 전체 라벨, 이미지는 --images-from 의 하드링크).

조건: --cat 범주 이고 긴변·두께·길쭉함·면적 범위 (apply_label_criteria.metrics 로 계산). manifest 의 code 는 `<태그>` 로, n_match 열에 조건에 맞는 인스턴스 수.

python scripts/collect_review_subset.py DS --out OUT --cat spot --min-maxside 40 [--images-from PP_DS] [--tag spot_big]
검수 뒤 labels_reviewed/ 를 DS 에 반영하려면 split_by_category.py --merge-back 과 같은 식으로 labels_reviewed/ 를 DS 의 labels/ 위에 복사한다 (--apply 로 가능).
python scripts/collect_review_subset.py DS --apply OUT     # OUT/labels_reviewed/*.txt 를 DS/labels/ 로 복사 (바뀐 것만), review_state 는 DS 에 합침
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from apply_label_criteria import metrics  # noqa: E402
from split_by_category import NEW_NAMES, link_or_copy, read_csv, write_csv  # noqa: E402


def apply(ds, out):
    n = 0
    rd = os.path.join(out, 'labels_reviewed')
    for f in sorted(os.listdir(rd)) if os.path.isdir(rd) else []:
        src, dst = os.path.join(rd, f), os.path.join(ds, 'labels', f)
        if not os.path.exists(dst) or open(src).read() != open(dst).read():
            shutil.copy2(src, dst)
            n += 1
    sp, dp = os.path.join(out, 'review_state.json'), os.path.join(ds, 'review_state.json')
    if os.path.exists(sp):
        st = json.load(open(dp, encoding='utf-8')) if os.path.exists(dp) else {}
        st.update(json.load(open(sp, encoding='utf-8')))
        json.dump(st, open(dp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, sort_keys=True)
    print(f'{ds}: 라벨 {n} 파일 갱신')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset')
    ap.add_argument('--out')
    ap.add_argument('--apply', help='검수 폴더의 labels_reviewed 를 DS 에 반영')
    ap.add_argument('--cat', default='spot')
    ap.add_argument('--min-maxside', type=float, default=0)
    ap.add_argument('--max-maxside', type=float, default=1e9)
    ap.add_argument('--min-area', type=float, default=0)
    ap.add_argument('--min-elong', type=float, default=0)
    ap.add_argument('--max-elong', type=float, default=1e9)
    ap.add_argument('--images-from', help='이미지를 가져올 데이터셋 (기본 DS; 전처리본을 주면 그 이미지로 검수)')
    ap.add_argument('--tag', default='subset')
    a = ap.parse_args()
    ds = os.path.abspath(os.path.expanduser(a.dataset))
    if a.apply:
        return apply(ds, os.path.abspath(os.path.expanduser(a.apply)))
    out = os.path.abspath(os.path.expanduser(a.out))
    img_src = os.path.abspath(os.path.expanduser(a.images_from)) if a.images_from else ds
    fields, rows = read_csv(os.path.join(ds, 'manifest.csv'))
    exts = {os.path.splitext(f)[0]: f for f in os.listdir(os.path.join(img_src, 'images'))}
    cid = NEW_NAMES.index(a.cat)
    for sub in ('images', 'labels'):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    kept, n_inst = [], 0
    for r in rows:
        s = r['stem']
        W, H = int(r.get('width') or 896), int(r.get('height') or 896)
        lp = os.path.join(ds, 'labels', s + '.txt')
        if not os.path.exists(lp):
            continue
        lines = [ln.rstrip('\n') for ln in open(lp) if len(ln.split()) >= 7]
        m = 0
        for ln in lines:
            p = ln.split()
            if int(p[0]) != cid:
                continue
            k = metrics(np.array(p[1:], np.float32).reshape(-1, 2) * [W, H])
            if a.min_maxside <= k['maxside'] <= a.max_maxside and k['area'] >= a.min_area and a.min_elong <= k['elong'] <= a.max_elong:
                m += 1
        if not m:
            continue
        link_or_copy(os.path.join(img_src, 'images', exts[s]), os.path.join(out, 'images', exts[s]))
        shutil.copy2(lp, os.path.join(out, 'labels', s + '.txt'))
        r = dict(r)
        r['code'] = a.tag
        r['n_match'] = m
        kept.append(r)
        n_inst += m
    if 'n_match' not in fields:
        fields.append('n_match')
    write_csv(os.path.join(out, 'manifest.csv'), fields, kept)
    y = yaml.safe_load(open(os.path.join(ds, 'dataset.yaml'), encoding='utf-8'))
    y.update(path=out, train='images', val='images', names={i: n for i, n in enumerate(NEW_NAMES)}, subset_of=ds, images_from=img_src,
             subset_rule=dict(cat=a.cat, min_maxside=a.min_maxside, max_maxside=a.max_maxside, min_area=a.min_area, min_elong=a.min_elong, max_elong=a.max_elong, tag=a.tag))
    with open(os.path.join(out, 'dataset.yaml'), 'w', encoding='utf-8') as f:
        yaml.safe_dump(y, f, allow_unicode=True, sort_keys=False)
    print(f'{out}: 패치 {len(kept)}, 조건에 맞는 인스턴스 {n_inst}')


if __name__ == '__main__':
    main()
