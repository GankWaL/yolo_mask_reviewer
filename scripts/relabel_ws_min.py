#!/usr/bin/env python3
"""병합이 끝난 통합본(merge_review_parts.py 의 OUT)에 waterstain 하한(--ws-min)만 새로 적용해 새 날짜 폴더를 만든다.

통합본을 처음부터 다시 병합하지 않는다 — 병합한 뒤 스크립트 판이 바뀌었거나(면적 하한 등) 재확인을 반영한 통합본도
그 밖의 라벨은 그대로 두고 waterstain 만 다시 판정하기 위해서다. 판정은 merge_review_parts.py 와 같다:
  ok 창의 waterstain 중 긴변(원본 px, 여유를 더하기 전 폴리곤) < --ws-min 이면 spot 으로 보고 수치 규칙(fix_class) 적용
  → spot / scratch(길쭉함 ≥ 3, 두께 ≤ 18) / streak(길쭉하고 두꺼움, 또는 긴변 > --big).
여유(margin) 처리: 병합 때 다시 그리지 않은 waterstain 에는 여유가 더해져 있다. 부분 폴더(--parts-dir)의 병합 입력 라벨
(labels_reviewed 있으면 그것, 없으면 labels)에서 같은 자리 폴리곤(마스크 IoU ≥ --match-iou, 같은 클래스)을 찾아
  - 찾았고 통합본 폴리곤보다 작으면(여유가 더해진 것) 그 입력 폴리곤으로 재고, spot·scratch 가 되면 입력 폴리곤(여유 없음)을 쓴다.
  - 못 찾으면(재확인 반영 등) 통합본 폴리곤으로 잰다.
  streak 이 되면 통합본 폴리곤(여유 포함)을 그대로 쓴다 (병합 규칙: streak 에는 여유).
not_defect·다른 클래스·ok 가 아닌 창은 건드리지 않는다.

출력 OUT: images 는 하드링크, labels/ 새로 씀, 나머지 파일(manifest.csv·review_state.json·changes.csv·dataset.yaml 등)은 복사.
  manifest.csv 의 n_inst·classes 를 고치고, dataset.yaml 에 ws_min_px·ws_relabel 기록, ws_relabel_changes.csv 에 바꾼 인스턴스.

python scripts/relabel_ws_min.py IN --parts-dir PARTS --out OUT [--ws-min 50] [--big 60] [--workers 8]
  PARTS 아래 부분 폴더 이름 = manifest 의 part 값 (없으면 'part<값>')
"""
import argparse
import csv
import os
import shutil
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from apply_label_criteria import metrics  # noqa: E402
from merge_review_parts import classes_of, fix_class, read_labels, write_labels, masks, WS, ST  # noqa: E402
from split_by_category import NAMES5, read_csv, write_csv  # noqa: E402


def part_dir(root, p):
    for d in (os.path.join(root, p), os.path.join(root, 'part' + p)):
        if os.path.isdir(d):
            return d
    sys.exit(f'부분 폴더를 못 찾음: {root}/{p} (또는 part{p})')


def work(job):
    stem, r, lbl_in, src_lbl, a = job
    cv2.setNumThreads(1)
    W, H = int(r['width']), int(r['height'])
    w, h = int(r['w']), int(r['h'])
    fin = read_labels(lbl_in)
    if not any(c == WS for c, _ in fin):
        return stem, None, []
    src = read_labels(src_lbl) if src_lbl else []
    src_ws = [(q, m) for (c, q), m in zip(src, masks(src, W, H)) if c == WS]
    out, ch = [], []
    for i, (c, q) in enumerate(fin):
        if c != WS:
            out.append((c, q))
            continue
        pre, how = q, 'final'
        if src_ws:
            m = masks([(c, q)], W, H)[0]
            best, bq = 0.0, None
            for sq, sm in src_ws:
                inter = np.count_nonzero(m & sm)
                if inter:
                    iou = inter / np.count_nonzero(m | sm)
                    if iou > best:
                        best, bq = iou, (sq, sm)
            if best >= a.match_iou and np.count_nonzero(bq[1]) < np.count_nonzero(m):
                pre, how = bq[0], 'source'
        k = metrics(pre * [w, h])
        if k['maxside'] >= a.ws_min:
            out.append((c, q))
            continue
        c2 = fix_class(c, k, a)
        q2 = q if c2 in (WS, ST) else pre
        out.append((c2, q2))
        cx, cy = (pre.mean(0) * [W, H]).round().astype(int)
        ch.append(dict(stem=stem, part=r.get('part', ''), inst=i, cls_from=NAMES5[c], cls_to=NAMES5[c2], measured_on=how,
                       x=cx, y=cy, area=round(k['area'], 1), maxside=round(k['maxside'], 1), thick=round(k['thick'], 1),
                       elong=round(k['elong'], 2)))
    return stem, out, ch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('inp')
    ap.add_argument('--parts-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ws-min', type=float, default=50.0)
    ap.add_argument('--elong', type=float, default=3.0)
    ap.add_argument('--thick', type=float, default=18.0)
    ap.add_argument('--big', type=float, default=60.0)
    ap.add_argument('--match-iou', type=float, default=0.5)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    inp, out = (os.path.abspath(os.path.expanduser(p)) for p in (a.inp, a.out))
    if os.path.exists(out):
        sys.exit(f'이미 있음: {out} (새 날짜 폴더로 만든다)')
    fields, rows = read_csv(os.path.join(inp, 'manifest.csv'))
    jobs = []
    for r in rows:
        if r.get('status', 'ok') != 'ok':
            continue
        s = r['stem']
        src_lbl = None
        if r.get('part'):
            pd = part_dir(os.path.expanduser(a.parts_dir), r['part'])
            rp = os.path.join(pd, 'labels_reviewed', s + '.txt')
            src_lbl = rp if os.path.exists(rp) else os.path.join(pd, 'labels', s + '.txt')
        jobs.append((s, r, os.path.join(inp, 'labels', s + '.txt'), src_lbl, a))
    new, changes = {}, []
    with Pool(a.workers) as pool:
        for s, insts, ch in pool.imap_unordered(work, jobs, chunksize=8):
            if ch:
                new[s] = insts
                changes += ch
    # 출력
    os.makedirs(out)
    for name in sorted(os.listdir(inp)):
        src = os.path.join(inp, name)
        if name == 'images':
            shutil.copytree(src, os.path.join(out, name), copy_function=os.link)
        elif name == 'labels':
            shutil.copytree(src, os.path.join(out, name))
        elif name in ('labels.cache',):
            continue
        elif os.path.isdir(src):
            shutil.copytree(src, os.path.join(out, name))
        else:
            shutil.copy2(src, os.path.join(out, name))
    for s, insts in new.items():
        write_labels(os.path.join(out, 'labels', s + '.txt'), insts)
    for r in rows:
        if r['stem'] in new:
            ins = new[r['stem']]
            r['n_inst'] = len(ins)
            if 'classes' in r:
                r['classes'] = classes_of(ins)
    write_csv(os.path.join(out, 'manifest.csv'), fields, rows)
    write_csv(os.path.join(out, 'ws_relabel_changes.csv'),
              ['stem', 'part', 'inst', 'cls_from', 'cls_to', 'measured_on', 'x', 'y', 'area', 'maxside', 'thick', 'elong'],
              sorted(changes, key=lambda d: (d['stem'], d['inst'])))
    yp = os.path.join(out, 'dataset.yaml')
    if os.path.exists(yp):
        y = yaml.safe_load(open(yp, encoding='utf-8'))
        y['path'] = out
        y['ws_min_px'] = a.ws_min
        y['ws_relabel'] = dict(source=inp, parts_dir=os.path.abspath(os.path.expanduser(a.parts_dir)), ws_min_px=a.ws_min,
                               big=a.big, elong=a.elong, thick=a.thick, match_iou=a.match_iou, n_changed=len(changes),
                               tool='yolo_mask_reviewer/scripts/relabel_ws_min.py')
        yaml.safe_dump(y, open(yp, 'w', encoding='utf-8'), allow_unicode=True, sort_keys=False)
    cnt = {}
    for d in changes:
        cnt[(d['cls_to'], d['measured_on'])] = cnt.get((d['cls_to'], d['measured_on']), 0) + 1
    n_ws = sum(1 for s, r, li, _, _ in jobs for c, _ in read_labels(li) if c == WS)
    print(f'ok 창 {len(jobs)} · waterstain {n_ws} → 바뀜 {len(changes)} {dict(sorted(cnt.items()))} · 창 {len(new)}')
    print(f'저장: {out}')


if __name__ == '__main__':
    main()
