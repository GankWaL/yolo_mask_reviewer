#!/usr/bin/env python3
"""검수 데이터셋의 manifest.csv `code` 열을 프레임의 결함 클래스로 채운다 — 제품 필터로 클래스별로 모아 보기 위해.

결함 데이터셋(SL_defects)은 제품코드가 없어 제품 필터에 `(코드 없음)` 하나만 보인다. 라벨에 있는 클래스 이름(dataset.yaml names)을
`code` 로 넣으면 제품 필터·정렬·내보내기 그룹이 그대로 클래스별 묶음이 된다.
  - 클래스가 하나면 그 이름 (dirt), 둘 이상이면 id 순으로 `+` 로 이은 이름 (dirt+waterstain), 라벨이 없으면 `no_defect`.
  - review_state.json 의 code 덮어쓰기는 건드리지 않는다 (검수자가 고친 값이 우선).

python scripts/code_by_class.py ~/jhw/data/SL_defects/relabeling_20251219_20260106 [--dry-run]
"""
import argparse
import collections
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from mask_reviewer import dataset as dsmod  # noqa: E402

EMPTY_NAME = 'no_defect'
SEP = '+'


def classes_in_label(path):
    """라벨 파일의 클래스 id 집합 (파일이 없거나 비면 빈 집합)."""
    ids = set()
    if not os.path.exists(path):
        return ids
    with open(path, encoding='utf-8') as f:
        for line in f:
            v = line.split()
            if len(v) >= 7:
                try:
                    ids.add(int(float(v[0])))
                except ValueError:
                    pass
    return ids


def code_of_classes(ids, names, empty=EMPTY_NAME, sep=SEP):
    """클래스 id 집합 → 그룹 이름. 비면 empty, 여럿이면 id 순으로 sep 로 잇는다."""
    if not ids:
        return empty
    return sep.join(names.get(i, str(i)) for i in sorted(ids))


def write_manifest(path, rows, fields):
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset')
    ap.add_argument('--empty-name', default=EMPTY_NAME, help='라벨 없는 프레임의 code')
    ap.add_argument('--sep', default=SEP, help='클래스가 여럿일 때 이름 사이 구분자')
    ap.add_argument('--dry-run', action='store_true', help='집계만 보여주고 manifest 는 쓰지 않음')
    a = ap.parse_args()

    root = os.path.abspath(os.path.expanduser(a.dataset))
    names = dsmod.load_names(root)
    mpath = os.path.join(root, 'manifest.csv')
    with open(mpath, newline='', encoding='utf-8') as f:
        rd = csv.DictReader(f)
        fields = list(rd.fieldnames or [])
        rows = list(rd)
    if 'code' not in fields:
        fields.insert(2, 'code')

    counts, changed = collections.Counter(), 0
    for r in rows:
        ids = classes_in_label(os.path.join(root, 'labels', r['stem'] + '.txt'))
        code = code_of_classes(ids, names, a.empty_name, a.sep)
        if r.get('code', '') != code:
            changed += 1
        r['code'] = code
        counts[code] += 1

    for code, n in sorted(counts.items(), key=lambda t: (-t[1], t[0])):
        print(f'{n:6d}  {code}')
    print(f'{len(rows)} 장, code 바뀐 프레임 {changed}, 그룹 {len(counts)}')
    if a.dry_run:
        return
    write_manifest(mpath, rows, fields)
    print(f'manifest.csv 갱신: {mpath}')


if __name__ == '__main__':
    main()
