#!/usr/bin/env python3
"""검수 데이터셋에서 프레임 stem 목록으로 부분집합(또는 그 나머지)을 새 폴더로 만든다 — 고정 검수(테스트)셋 분리용.

이미지는 하드링크(같은 파일시스템이 아니면 복사), 라벨·manifest·dataset.yaml 은 복사, review_state.json 은 해당 stem 만 남긴다.
make_defect_patches.py 가 만든 패치 데이터셋(manifest 에 `frame` 열, frames.csv)도 받는다 — 이때 stem 목록은 패치가 아니라 **원본 프레임**
stem 이고, 그 프레임에서 나온 패치가 모두 따라간다.

python scripts/subset_dataset.py DS --stems STEMS.txt --out OUT            # 목록에 있는 프레임만
python scripts/subset_dataset.py DS --stems STEMS.txt --out OUT --exclude  # 목록에 없는 프레임만 (학습셋에서 테스트셋 빼기)
python scripts/subset_dataset.py DS --stems PATCHES.txt --out OUT --exclude --by-patch  # 패치 데이터셋에서 패치 stem 단위로 (특정 클래스 패치 빼기 등)
"""
import argparse
import csv
import json
import os
import shutil

import yaml


def link_or_copy(src, dst):
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        rd = csv.DictReader(f)
        return list(rd.fieldnames or []), list(rd)


def write_csv(path, fields, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset')
    ap.add_argument('--stems', required=True, help='프레임 stem 목록 파일 (한 줄에 하나, # 주석)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--exclude', action='store_true', help='목록에 없는 프레임을 남긴다')
    ap.add_argument('--by-patch', action='store_true', help='패치 데이터셋에서 목록을 프레임이 아니라 패치 stem 으로 본다')
    a = ap.parse_args()

    root = os.path.abspath(os.path.expanduser(a.dataset))
    out = os.path.abspath(os.path.expanduser(a.out))
    with open(a.stems, encoding='utf-8') as f:
        wanted = {ln.strip() for ln in f if ln.strip() and not ln.startswith('#')}

    fields, rows = read_csv(os.path.join(root, 'manifest.csv'))
    frame_col = 'frame' if ('frame' in fields and not a.by_patch) else 'stem'

    def keep(r):
        return (r[frame_col] in wanted) != a.exclude

    sel = [r for r in rows if keep(r)]
    if not sel:
        raise SystemExit('선택된 프레임이 없다')
    img_dir, lbl_dir = os.path.join(root, 'images'), os.path.join(root, 'labels')
    exts = {os.path.splitext(f)[0]: f for f in os.listdir(img_dir)}
    os.makedirs(os.path.join(out, 'images'), exist_ok=True)
    os.makedirs(os.path.join(out, 'labels'), exist_ok=True)
    for r in sel:
        s = r['stem']
        link_or_copy(os.path.join(img_dir, exts[s]), os.path.join(out, 'images', exts[s]))
        lp = os.path.join(lbl_dir, s + '.txt')
        if os.path.exists(lp):
            shutil.copy2(lp, os.path.join(out, 'labels', s + '.txt'))
        else:
            open(os.path.join(out, 'labels', s + '.txt'), 'w').close()
    write_csv(os.path.join(out, 'manifest.csv'), fields, sel)

    fp = os.path.join(root, 'frames.csv')
    if os.path.exists(fp):
        ff, fr = read_csv(fp)
        if a.by_patch:
            keep_frames = {r['frame'] for r in sel}
            write_csv(os.path.join(out, 'frames.csv'), ff, [r for r in fr if r['stem'] in keep_frames])
        else:
            write_csv(os.path.join(out, 'frames.csv'), ff, [r for r in fr if (r['stem'] in wanted) != a.exclude])

    sp = os.path.join(root, 'review_state.json')
    if os.path.exists(sp):
        with open(sp, encoding='utf-8') as f:
            st = json.load(f)
        keep_stems = {r['stem'] for r in sel}
        with open(os.path.join(out, 'review_state.json'), 'w', encoding='utf-8') as f:
            json.dump({k: v for k, v in st.items() if k in keep_stems}, f, ensure_ascii=False, indent=1, sort_keys=True)

    with open(os.path.join(root, 'dataset.yaml'), encoding='utf-8') as f:
        y = yaml.safe_load(f) or {}
    y['path'] = out
    y['subset_of'] = root
    y['subset_stems'] = os.path.abspath(a.stems)
    y['subset_exclude'] = bool(a.exclude)
    y['subset_by_patch'] = bool(a.by_patch)
    with open(os.path.join(out, 'dataset.yaml'), 'w', encoding='utf-8') as f:
        yaml.safe_dump(y, f, allow_unicode=True, sort_keys=False)

    n_frames = len({r['frame'] if 'frame' in fields else r['stem'] for r in sel})
    print(f'{out}: {len(sel)} 장 (프레임 {n_frames}) / 원본 {len(rows)} 장')


if __name__ == '__main__':
    main()
