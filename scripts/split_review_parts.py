#!/usr/bin/env python3
"""검수 데이터셋 전체를 N 등분한 검수 폴더를 만든다 — 여러 사람이 나눠서 전수 검수할 때.

- 프레임 단위로 나눈다: 같은 프레임(`manifest.frame`)에서 나온 패치는 한 사람에게 간다.
- 프레임의 클래스 묶음(그 프레임 패치들의 code 집합)별로 섞어 돌아가며 배정하므로 각 부분의 클래스 구성과 패치 수가 비슷하다.
- 각 부분 폴더는 검수 툴이 그대로 여는 데이터셋이다: images/(--images-from 의 하드링크, 전처리본을 주면 그 이미지로 검수), labels/(DS 라벨 복사),
  manifest.csv(DS 행 + `part` 열), dataset.yaml, 빈 review_state.json (새 전수 검수이므로 옛 판정은 가져오지 않는다).
- OUT/parts.csv 에 stem → part 가 남는다.

python scripts/split_review_parts.py DS --out OUT --parts 3 [--images-from PP_DS] [--seed 0]
검수 뒤 각 부분의 labels_reviewed/·review_state.json 을 DS 에 반영:
python scripts/split_review_parts.py DS --apply OUT     # OUT/part*/ 를 차례로 collect_review_subset.apply 로 반영
"""
import argparse
import collections
import json
import os
import random
import shutil
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collect_review_subset import apply  # noqa: E402
from split_by_category import NEW_NAMES, link_or_copy, read_csv, write_csv  # noqa: E402


def assign_parts(rows, n_parts, seed):
    """프레임을 클래스 묶음별로 섞어 돌아가며 배정. 반환: {frame: part(1..N)}"""
    by_frame = collections.defaultdict(list)
    for r in rows:
        by_frame[r.get('frame') or r['stem']].append(r)
    groups = collections.defaultdict(list)
    for fr, rs in by_frame.items():
        key = '+'.join(sorted({r['code'] for r in rs}))
        groups[key].append(fr)
    rng = random.Random(seed)
    part_of, load = {}, [0] * n_parts
    for key in sorted(groups, key=lambda k: (-len(groups[k]), k)):
        frs = sorted(groups[key])
        rng.shuffle(frs)
        for fr in frs:
            p = min(range(n_parts), key=lambda i: (load[i], i))  # 패치 수가 가장 적은 부분에
            part_of[fr] = p + 1
            load[p] += len(by_frame[fr])
    return part_of


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset')
    ap.add_argument('--out')
    ap.add_argument('--apply', help='OUT/part*/ 의 labels_reviewed·review_state 를 DS 에 반영')
    ap.add_argument('--parts', type=int, default=3)
    ap.add_argument('--images-from', help='이미지를 가져올 데이터셋 (기본 DS; 전처리본을 주면 그 이미지로 검수)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    ds = os.path.abspath(os.path.expanduser(a.dataset))
    if a.apply:
        root = os.path.abspath(os.path.expanduser(a.apply))
        for d in sorted(os.listdir(root)):
            if d.startswith('part') and os.path.isdir(os.path.join(root, d)):
                apply(ds, os.path.join(root, d))
        return
    out = os.path.abspath(os.path.expanduser(a.out))
    img_src = os.path.abspath(os.path.expanduser(a.images_from)) if a.images_from else ds
    fields, rows = read_csv(os.path.join(ds, 'manifest.csv'))
    exts = {os.path.splitext(f)[0]: f for f in os.listdir(os.path.join(img_src, 'images'))}
    missing = [r['stem'] for r in rows if r['stem'] not in exts]
    if missing:
        sys.exit(f'--images-from 에 없는 이미지 {len(missing)}장: {missing[:3]} …')
    part_of = assign_parts(rows, a.parts, a.seed)
    if 'part' not in fields:
        fields = fields + ['part']
    base = yaml.safe_load(open(os.path.join(ds, 'dataset.yaml'), encoding='utf-8'))
    parts_rows, summary = [], []
    for p in range(1, a.parts + 1):
        pdir = os.path.join(out, f'part{p}')
        for sub in ('images', 'labels'):
            os.makedirs(os.path.join(pdir, sub), exist_ok=True)
        prow = []
        for r in rows:
            if part_of[r.get('frame') or r['stem']] != p:
                continue
            s = r['stem']
            link_or_copy(os.path.join(img_src, 'images', exts[s]), os.path.join(pdir, 'images', exts[s]))
            lp = os.path.join(ds, 'labels', s + '.txt')
            if os.path.exists(lp):
                shutil.copy2(lp, os.path.join(pdir, 'labels', s + '.txt'))
            r = dict(r)
            r['part'] = p
            prow.append(r)
            parts_rows.append({'stem': s, 'frame': r.get('frame', ''), 'code': r['code'], 'part': p})
        write_csv(os.path.join(pdir, 'manifest.csv'), fields, prow)
        y = dict(base)
        y.update(path=pdir, train='images', val='images', names={i: n for i, n in enumerate(NEW_NAMES)},
                 review_part_of=ds, images_from=img_src, part=p, parts=a.parts, seed=a.seed)
        with open(os.path.join(pdir, 'dataset.yaml'), 'w', encoding='utf-8') as f:
            yaml.safe_dump(y, f, allow_unicode=True, sort_keys=False)
        sp = os.path.join(pdir, 'review_state.json')
        if not os.path.exists(sp):
            json.dump({}, open(sp, 'w', encoding='utf-8'))
        cnt = collections.Counter(r['code'] for r in prow)
        n_fr = len({r.get('frame') or r['stem'] for r in prow})
        summary.append((p, len(prow), n_fr, cnt))
    write_csv(os.path.join(out, 'parts.csv'), ['stem', 'frame', 'code', 'part'], parts_rows)
    codes = [c for c, _ in collections.Counter(r['code'] for r in rows).most_common()]
    print(f'{out}: {len(rows)} 패치 / {len(part_of)} 프레임 → {a.parts} 부분 (seed {a.seed}, 이미지 {img_src})')
    print('part | 패치 | 프레임 | ' + ' | '.join(codes))
    for p, n, n_fr, cnt in summary:
        print(f'part{p} | {n} | {n_fr} | ' + ' | '.join(str(cnt.get(c, 0)) for c in codes))


if __name__ == '__main__':
    main()
