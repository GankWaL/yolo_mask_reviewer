#!/usr/bin/env python3
"""결함 데이터셋의 클래스를 모양 기준 4범주로 다시 매기고(마스터), 범주별 검수 폴더로 나눈다 (2026-10-20, 라벨 기준 A안).

4범주 (새 클래스 id 순):  0 spot = dirt + 작은 blackdot(긴변 ≤ --blackdot-split px)
                          1 waterstain
                          2 scratch
                          3 streak = waterflow + 큰 blackdot(긴변 > --blackdot-split px)
stain·edgecrack 라벨은 버린다 (edgecrack 은 이미 제외본).

출력
  MASTER (--out)      : 전 패치, 라벨을 새 id 로 다시 쓴 데이터셋 (이미지 하드링크, manifest `code` = 범주 묶음, dataset.yaml 에 매핑 기록)
  GROUPS (--groups)   : MASTER 를 서로 겹치지 않게 나눈 폴더 — 0_no_defect / 1_spot / 2_waterstain / 3_scratch / 4_streak / 5_mixed(범주 둘 이상)
                        각각 검수 툴에서 열리는 데이터셋. 고친 라벨은 `--merge-back` 으로 MASTER 에 모은다.

python scripts/split_by_category.py DS --out MASTER --groups GROUPS [--blackdot-split 60]
python scripts/split_by_category.py --merge-back GROUPS --out MASTER        # 그룹 폴더의 labels_reviewed/·labels_auto/·review_state.json 을 MASTER 로 모음
                                                                             # (검수 툴은 편집본을 labels/ 가 아니라 labels_reviewed/ 에 쓴다)
"""
import argparse
import csv
import json
import os
import shutil

import cv2
import numpy as np
import yaml

NEW_NAMES = ['spot', 'waterstain', 'scratch', 'streak']
NAMES5 = NEW_NAMES + ['not_defect']  # 현장 과검을 배우는 5번째 클래스 (검수 데이터 field_nd_review_20261207 부터)
MAP = {'dirt': 'spot', 'waterstain': 'waterstain', 'scratch': 'scratch', 'waterflow': 'streak'}  # blackdot 은 크기 규칙
GROUP_DIRS = {None: '0_no_defect', 'spot': '1_spot', 'waterstain': '2_waterstain', 'scratch': '3_scratch', 'streak': '4_streak', 'mixed': '5_mixed'}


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


def ds_names(root):
    """폴더의 dataset.yaml names 를 id 순 리스트로. 4범주(NEW_NAMES)·5클래스(NAMES5) 가 아니면 멈춘다."""
    with open(os.path.join(root, 'dataset.yaml'), encoding='utf-8') as f:
        names = yaml.safe_load(f).get('names')
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    if names not in (NEW_NAMES, NAMES5):
        raise SystemExit(f'{root}/dataset.yaml names {names} — 4범주 {NEW_NAMES} 나 5클래스 {NAMES5} 여야 한다')
    return list(names)


def remap_label(lines, old_names, W, H, bd_split):
    """옛 라벨 줄 → 새 id 라벨 줄. 반환 (새 줄 목록, 새 클래스 집합, 버린 수)."""
    out, cls, dropped = [], set(), 0
    for ln in lines:
        p = ln.split()
        if len(p) < 7:
            continue
        name = old_names.get(int(p[0]))
        if name == 'blackdot':
            pts = np.array(p[1:], float).reshape(-1, 2) * [W, H]
            (_, _), (rw, rh), _ = cv2.minAreaRect(pts.astype(np.float32))
            new = 'spot' if max(rw, rh) <= bd_split else 'streak'
        else:
            new = MAP.get(name)
        if new is None:
            dropped += 1
            continue
        nid = NEW_NAMES.index(new)
        out.append(' '.join([str(nid)] + p[1:]))
        cls.add(new)
    return out, cls, dropped


def make_dataset(out, src_img_dir, items, fields, base_yaml, extra_yaml, src_review_state=None):
    """items: [(stem, img_filename, label_lines, manifest_row)]"""
    os.makedirs(os.path.join(out, 'images'), exist_ok=True)
    os.makedirs(os.path.join(out, 'labels'), exist_ok=True)
    rows = []
    for stem, fn, lines, row in items:
        link_or_copy(os.path.join(src_img_dir, fn), os.path.join(out, 'images', fn))
        with open(os.path.join(out, 'labels', stem + '.txt'), 'w') as f:
            f.write('\n'.join(lines) + ('\n' if lines else ''))
        rows.append(row)
    write_csv(os.path.join(out, 'manifest.csv'), fields, rows)
    y = dict(base_yaml)
    y['path'] = out
    y['train'] = 'images'
    y['val'] = 'images'
    y['names'] = {i: n for i, n in enumerate(NEW_NAMES)}
    y.update(extra_yaml)
    with open(os.path.join(out, 'dataset.yaml'), 'w', encoding='utf-8') as f:
        yaml.safe_dump(y, f, allow_unicode=True, sort_keys=False)
    if src_review_state:
        keep = {r['stem'] for r in rows}
        with open(os.path.join(out, 'review_state.json'), 'w', encoding='utf-8') as f:
            json.dump({k: v for k, v in src_review_state.items() if k in keep}, f, ensure_ascii=False, indent=1, sort_keys=True)


def split(a):
    root = os.path.abspath(os.path.expanduser(a.dataset))
    master = os.path.abspath(os.path.expanduser(a.out))
    groups = os.path.abspath(os.path.expanduser(a.groups))
    with open(os.path.join(root, 'dataset.yaml'), encoding='utf-8') as f:
        y = yaml.safe_load(f)
    old_names = {int(k): v for k, v in y['names'].items()}
    fields, rows = read_csv(os.path.join(root, 'manifest.csv'))
    img_dir = os.path.join(root, 'images')
    exts = {os.path.splitext(f)[0]: f for f in os.listdir(img_dir)}
    items, per_group, dropped_total, changed = [], {g: [] for g in GROUP_DIRS.values()}, 0, {'blackdot->spot': 0, 'blackdot->streak': 0}
    for r in rows:
        s = r['stem']
        W, H = int(r.get('width') or 896), int(r.get('height') or 896)
        lp = os.path.join(root, 'labels', s + '.txt')
        lines = [ln.rstrip('\n') for ln in open(lp)] if os.path.exists(lp) else []
        # blackdot 통계
        for ln in lines:
            p = ln.split()
            if len(p) >= 7 and old_names.get(int(p[0])) == 'blackdot':
                pts = np.array(p[1:], float).reshape(-1, 2) * [W, H]
                (_, _), (rw, rh), _ = cv2.minAreaRect(pts.astype(np.float32))
                changed['blackdot->spot' if max(rw, rh) <= a.blackdot_split else 'blackdot->streak'] += 1
        new_lines, cls, dropped = remap_label(lines, old_names, W, H, a.blackdot_split)
        dropped_total += dropped
        r = dict(r)
        ordered = sorted(cls, key=NEW_NAMES.index)
        r['classes'] = '+'.join(ordered)
        r['code'] = '+'.join(ordered) if ordered else 'no_defect'
        r['n_inst'] = str(len(new_lines))
        item = (s, exts[s], new_lines, r)
        items.append(item)
        g = GROUP_DIRS[None] if not cls else (GROUP_DIRS[ordered[0]] if len(cls) == 1 else GROUP_DIRS['mixed'])
        per_group[g].append(item)
    base = {k: v for k, v in y.items() if k not in ('path', 'train', 'val', 'names')}
    mapping = {'dirt': 'spot', f'blackdot(긴변<={a.blackdot_split}px)': 'spot', 'waterstain': 'waterstain', 'scratch': 'scratch', 'waterflow': 'streak',
               f'blackdot(긴변>{a.blackdot_split}px)': 'streak', 'stain': '(버림)', 'edgecrack': '(버림)'}
    make_dataset(master, img_dir, items, fields, base, {'category_master_of': root, 'category_map': mapping, 'blackdot_split_px': a.blackdot_split})
    for g, its in per_group.items():
        if its:
            make_dataset(os.path.join(groups, g), img_dir, its, fields, base, {'category_group': g, 'category_master': master, 'category_map': mapping})
    with open(os.path.join(groups, 'README.md'), 'w', encoding='utf-8') as f:
        f.write('# 범주별 검수 폴더\n\n마스터 `%s` 를 서로 겹치지 않게 나눈 것. 각 폴더를 검수 툴로 열어 라벨을 고친 뒤\n\n'
                '    python scripts/split_by_category.py --merge-back %s --out %s\n\n로 편집본(labels_reviewed/·labels_auto/)과 review_state.json 을 마스터에 모은다. 검수 PC 에서 했다면 먼저 같은 폴더로 가져온다 (SL_defects/README.md).\n\n'
                '| 폴더 | 패치 |\n|---|---|\n' % (master, groups, master) + ''.join(f'| {g} | {len(its):,} |\n' for g, its in per_group.items()))
    print(f'MASTER {master}: {len(items)} 장, 버린 라벨 {dropped_total}, blackdot 분류 {changed}')
    for g, its in per_group.items():
        print(f'  {g:14s} {len(its):6d}')


def merge_back(a):
    """그룹 폴더들의 labels_reviewed/·labels_auto/(검수 툴 편집본)와 review_state.json 을 MASTER 에 모은다. 원본 labels/ 는 건드리지 않는다."""
    groups = os.path.abspath(os.path.expanduser(a.merge_back))
    master = os.path.abspath(os.path.expanduser(a.out))
    sp = os.path.join(master, 'review_state.json')
    state = json.load(open(sp, encoding='utf-8')) if os.path.exists(sp) else {}
    n = {'labels_reviewed': 0, 'labels_auto': 0, 'state': 0}
    for g in sorted(os.listdir(groups)):
        gd = os.path.join(groups, g)
        if not os.path.isdir(os.path.join(gd, 'labels')):
            continue
        for sub in ('labels_reviewed', 'labels_auto'):
            sd = os.path.join(gd, sub)
            if not os.path.isdir(sd):
                continue
            os.makedirs(os.path.join(master, sub), exist_ok=True)
            for fn in os.listdir(sd):
                src, dst = os.path.join(sd, fn), os.path.join(master, sub, fn)
                if not os.path.exists(dst) or open(src).read() != open(dst).read():
                    shutil.copy2(src, dst)
                    n[sub] += 1
        gsp = os.path.join(gd, 'review_state.json')
        if os.path.exists(gsp):
            gs = json.load(open(gsp, encoding='utf-8'))
            state.update(gs)
            n['state'] += len(gs)
    if state:
        with open(sp, 'w', encoding='utf-8') as f:
            json.dump(state, f, ensure_ascii=False, indent=1, sort_keys=True)
    print(f"merge-back → {master}: labels_reviewed {n['labels_reviewed']} 갱신, labels_auto {n['labels_auto']} 갱신, review_state 항목 {n['state']} 병합")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset', nargs='?')
    ap.add_argument('--out', required=True, help='MASTER 폴더')
    ap.add_argument('--groups', help='범주별 폴더를 만들 상위 폴더')
    ap.add_argument('--blackdot-split', type=float, default=60, help='blackdot 을 spot/streak 로 가르는 긴변(px, 기본 60)')
    ap.add_argument('--merge-back', metavar='GROUPS', help='그룹 폴더의 라벨·검수 상태를 MASTER 로 복사')
    a = ap.parse_args()
    if a.merge_back:
        merge_back(a)
    else:
        if not (a.dataset and a.groups):
            ap.error('dataset 과 --groups 가 필요하다')
        split(a)


if __name__ == '__main__':
    main()
