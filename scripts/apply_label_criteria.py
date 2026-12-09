#!/usr/bin/env python3
"""4범주 결함 라벨 기준표(SL_defects/docs/label_criteria_20261021.md)를 마스터에 적용해 새 마스터와 확인용 검수 폴더를 만든다.

규칙 (한 인스턴스에 위에서부터 처음 맞는 것; 긴변은 최소 외접 회전 사각형, 두께는 사각형 짧은변과 거리변환 최대 반경×2 중 작은 값,
      길쭉함은 사각형 비율과 면적/두께² 중 큰 값 — 꺾인 가는 선이 두껍게 재이지 않게):
  삭제   면적 < --min-area(기본 0 = 하한 없음), 패턴 밖(폴리곤 안에 v5 패턴 가중 w ≥ --w-thresh(0.1) 픽셀이 없음; 0.5 는 변조 약한 제품면까지 지워 0.1 로 낮춤)
  유지   waterstain (무늬 유무는 수치가 없어 육안 라벨을 믿는다)
  ②     길쭉함 ≥ --elong(3) 이고 두께 ≤ --thick(18px) → scratch
  ③     길쭉함 ≥ 3 이고 두꺼움 → streak
  ④     긴변 > --big(60px) → streak
  ⑤     나머지 → spot
  병합   같은 패치의 scratch 조각이 --gap(10px) 이내면 한 인스턴스 (합친 마스크를 gap 으로 닫고 바깥 윤곽)
  override CSV(patch,from,to,note): 그 패치에서 범주 from 인 인스턴스를 to 로 (to=recheck 면 라벨은 두고 4_recheck 폴더로)

출력:
  OUT/                 새 마스터 (images 하드링크, labels/, manifest.csv + `changed` 열, dataset.yaml `criteria:`, changes.csv)
  OUT_review/          1_reassigned(범주 바뀐 패치, 새 라벨) · 2_merged(병합된 패치) · 3_deleted(삭제 대상 인스턴스만, 옛 범주) · 4_recheck
                       3_deleted 만 다른 폴더와 겹칠 수 있다. 검수 툴에서 3_deleted 는 확정(ok)=삭제 동의, 보류=유지.

python scripts/apply_label_criteria.py MASTER --orig ORIG_DS --out OUT [--review OUT_review] [--override overrides.csv] [--workers 12]
  MASTER = …_pp_4cat (labels_reviewed 가 있으면 labels 보다 우선), ORIG_DS = 원본 패치(…_patch896_noec, w 계산용)
"""
import argparse
import csv
import json
import os
import shutil
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess_dataset import pattern_weight  # noqa: E402
from split_by_category import NEW_NAMES, link_or_copy, read_csv, write_csv  # noqa: E402

REVIEW_DIRS = {'reassigned': '1_reassigned', 'merged': '2_merged', 'deleted': '3_deleted', 'recheck': '4_recheck'}


def metrics(pts):
    """폴리곤 → 면적·긴변·두께·길쭉함. 두께는 최소 외접 회전 사각형의 짧은변과 거리변환(안쪽 최대 반경×2) 중 작은 값,
    길쭉함은 사각형 비율과 면적/두께² 중 큰 값 — 꺾이거나 굽은 가는 선도 가늘고 길쭉한 것으로 잰다."""
    (_, _), (rw, rh), _ = cv2.minAreaRect(pts.astype(np.float32))
    maxs, mins = max(rw, rh), max(min(rw, rh), 1e-3)
    area = float(cv2.contourArea(pts.astype(np.float32)))
    x0, y0 = np.floor(pts.min(0)).astype(int)
    x1, y1 = np.ceil(pts.max(0)).astype(int) + 1
    m = np.zeros((max(y1 - y0, 1) + 2, max(x1 - x0, 1) + 2), np.uint8)
    cv2.fillPoly(m, [(pts - [x0 - 1, y0 - 1]).astype(np.int32)], 1)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    thick_dt = float(2 * dt.max())
    thick = max(min(float(mins), thick_dt), 1e-3)
    elong = max(float(maxs / mins), area / thick ** 2 if thick > 0 else 0.0)
    return dict(area=area, maxside=float(maxs), thick=thick, elong=float(elong))


def rule(cat, m, a):
    if cat == 'waterstain':
        return 'waterstain', 'keep'
    if m['elong'] >= a.elong:
        return ('scratch', 'rule2') if m['thick'] <= a.thick else ('streak', 'rule3')
    if m['maxside'] > a.big:
        return 'streak', 'rule4'
    return 'spot', 'rule5'


def poly_to_line(cid, pts, W, H):
    return ' '.join([str(cid)] + [f'{v:.6f}' for xy in pts for v in (xy[0] / W, xy[1] / H)])


def merge_scratch(insts, W, H, gap):
    """insts: [(pts, meta)] scratch 만. 거리 gap 이내 조각을 묶어 (새 인스턴스 목록, 병합 그룹 목록) 반환."""
    if len(insts) < 2:
        return insts, []
    r = max(gap // 2, 1)
    masks = []
    for pts, _ in insts:
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [pts.astype(np.int32)], 1)
        masks.append(m)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    union = np.zeros((H, W), np.uint8)
    for m in masks:
        union |= cv2.dilate(m, k)
    n, lab = cv2.connectedComponents(union, connectivity=8)
    groups = {}
    for i, m in enumerate(masks):
        ids = np.unique(lab[m > 0])
        ids = ids[ids > 0]
        groups.setdefault(int(ids[0]) if len(ids) else -i - 1, []).append(i)
    out, merged = [], []
    kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap + 1, gap + 1))
    for g, idx in groups.items():
        if len(idx) == 1:
            out.append(insts[idx[0]])
            continue
        um = np.zeros((H, W), np.uint8)
        for i in idx:
            um |= masks[i]
        um = cv2.morphologyEx(um, cv2.MORPH_CLOSE, kc)
        cs, _ = cv2.findContours(um, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
        meta = dict(insts[idx[0]][1])
        meta['merged_from'] = [insts[i][1]['inst'] for i in idx]
        out.append((c, meta))
        merged.append(idx)
    return out, merged


def process(job):
    stem, fn, lines, W, H, orig_path, a, overrides = job
    im = cv2.imread(orig_path, cv2.IMREAD_GRAYSCALE)
    w = pattern_weight(im)[3] if im is not None else None
    keep, changes, deleted = [], [], []
    for li, ln in enumerate(lines):
        p = ln.split()
        if len(p) < 7:
            continue
        cat = NEW_NAMES[int(p[0])]
        pts = np.array(p[1:], np.float32).reshape(-1, 2) * [W, H]
        m = metrics(pts)
        mask = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mask, [pts.astype(np.int32)], 1)
        m['w_max'] = float(w[mask > 0].max()) if w is not None and mask.any() else 1.0
        rec = dict(patch=stem, inst=li, old=cat, **{k: round(v, 2) for k, v in m.items()})
        if m['area'] < a.min_area:
            rec.update(new='', reason='delete:small')
            changes.append(rec)
            deleted.append((cat, ln))
            continue
        if m['w_max'] < a.w_thresh:
            rec.update(new='', reason='delete:outside')
            changes.append(rec)
            deleted.append((cat, ln))
            continue
        new, why = rule(cat, m, a)
        ov = overrides.get((stem, cat))
        if ov:
            if ov['to'] == 'recheck':
                new, why = cat, 'recheck'
            else:
                new, why = ov['to'], 'override'
        if new != cat or why == 'recheck':
            rec.update(new=new, reason=why)
            changes.append(rec)
        keep.append((pts, dict(inst=li, cat=new)))
    scratch = [(pts, meta) for pts, meta in keep if meta['cat'] == 'scratch']
    others = [(pts, meta) for pts, meta in keep if meta['cat'] != 'scratch']
    scratch, merged = merge_scratch(scratch, W, H, a.gap)
    for idx in merged:
        changes.append(dict(patch=stem, inst=';'.join(str(scratch_i) for scratch_i in idx), old='scratch', new='scratch', reason='merge'))
    final = others + scratch
    new_lines = [poly_to_line(NEW_NAMES.index(meta['cat']), pts, W, H) for pts, meta in final]
    cats = sorted({meta['cat'] for _, meta in final}, key=NEW_NAMES.index)
    reasons = sorted({c['reason'] for c in changes})
    del_lines = [poly_to_line(NEW_NAMES.index(cat), np.array(ln.split()[1:], np.float32).reshape(-1, 2) * [W, H], W, H) for cat, ln in deleted]
    return stem, fn, new_lines, cats, reasons, changes, del_lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('master')
    ap.add_argument('--orig', required=True, help='원본 패치 데이터셋 (images/ 의 896 그레이, 패턴 가중 w 계산용)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--review', help='확인용 검수 폴더 (기본 OUT_review)')
    ap.add_argument('--override', help='CSV patch,from,to,note')
    ap.add_argument('--elong', type=float, default=3.0)
    ap.add_argument('--thick', type=float, default=18.0)
    ap.add_argument('--big', type=float, default=60.0)
    ap.add_argument('--min-area', type=float, default=0.0)
    ap.add_argument('--gap', type=int, default=10)
    ap.add_argument("--w-thresh", type=float, default=0.1)
    ap.add_argument('--workers', type=int, default=12)
    a = ap.parse_args()
    master = os.path.abspath(os.path.expanduser(a.master))
    orig = os.path.abspath(os.path.expanduser(a.orig))
    out = os.path.abspath(os.path.expanduser(a.out))
    review = os.path.abspath(os.path.expanduser(a.review)) if a.review else out + '_review'
    overrides = {}
    if a.override:
        for r in csv.DictReader(open(a.override, encoding='utf-8')):
            overrides[(r['patch'], r['from'])] = r
    y = yaml.safe_load(open(os.path.join(master, 'dataset.yaml'), encoding='utf-8'))
    fields, rows = read_csv(os.path.join(master, 'manifest.csv'))
    img_dir = os.path.join(master, 'images')
    exts = {os.path.splitext(f)[0]: f for f in os.listdir(img_dir)}
    jobs = []
    for r in rows:
        s = r['stem']
        W, H = int(r.get('width') or 896), int(r.get('height') or 896)
        lp = os.path.join(master, 'labels_reviewed', s + '.txt')
        if not os.path.exists(lp):
            lp = os.path.join(master, 'labels', s + '.txt')
        lines = [ln.rstrip('\n') for ln in open(lp)] if os.path.exists(lp) else []
        jobs.append((s, exts[s], lines, W, H, os.path.join(orig, 'images', exts[s]), a, overrides))
    with Pool(a.workers) as p:
        results = list(p.imap(process, jobs, chunksize=8))
    # 새 마스터
    for d in ('images', 'labels'):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    all_changes, new_rows, review_items = [], [], {k: [] for k in REVIEW_DIRS}
    rec_by_stem = {}
    for (stem, fn, new_lines, cats, reasons, changes, del_lines), r in zip(results, rows):
        link_or_copy(os.path.join(img_dir, fn), os.path.join(out, 'images', fn))
        with open(os.path.join(out, 'labels', stem + '.txt'), 'w') as f:
            f.write('\n'.join(new_lines) + ('\n' if new_lines else ''))
        r = dict(r)
        r['n_inst'] = len(new_lines)
        r['classes'] = ','.join(cats)
        r['code'] = '+'.join(cats) if cats else 'no_defect'
        r['changed'] = ';'.join(reasons)
        new_rows.append(r)
        all_changes += changes
        rec_by_stem[stem] = (fn, new_lines, r, del_lines)
        if any(c['reason'] == 'recheck' for c in changes):
            review_items['recheck'].append(stem)
        if any(c['reason'] in ('rule2', 'rule3', 'rule4', 'rule5', 'override') for c in changes):
            review_items['reassigned'].append(stem)
        if any(c['reason'] == 'merge' for c in changes):
            review_items['merged'].append(stem)
        if del_lines:
            review_items['deleted'].append(stem)
    if 'changed' not in fields:
        fields = fields + ['changed']
    write_csv(os.path.join(out, 'manifest.csv'), fields, new_rows)
    cfields = ['patch', 'inst', 'old', 'new', 'reason', 'area', 'maxside', 'thick', 'elong', 'w_max']
    write_csv(os.path.join(out, 'changes.csv'), cfields, [{k: c.get(k, '') for k in cfields} for c in all_changes])
    crit = dict(doc='SL_defects/docs/label_criteria_20261021.md', elong=a.elong, thick=a.thick, big=a.big, min_area=a.min_area, gap=a.gap, w_thresh=a.w_thresh,
                override=os.path.abspath(a.override) if a.override else None)
    y2 = dict(y)
    y2.update(path=out, train='images', val='images', names={i: n for i, n in enumerate(NEW_NAMES)}, criteria=crit, criteria_applied_from=master)
    with open(os.path.join(out, 'dataset.yaml'), 'w', encoding='utf-8') as f:
        yaml.safe_dump(y2, f, allow_unicode=True, sort_keys=False)
    for fn_ in ('frames.csv',):
        if os.path.exists(os.path.join(master, fn_)):
            shutil.copy2(os.path.join(master, fn_), os.path.join(out, fn_))
    # 검수 폴더
    for key, stems in review_items.items():
        d = os.path.join(review, REVIEW_DIRS[key])
        for sub in ('images', 'labels'):
            os.makedirs(os.path.join(d, sub), exist_ok=True)
        rrows = []
        for stem in stems:
            fn, new_lines, r, del_lines = rec_by_stem[stem]
            link_or_copy(os.path.join(out, 'images', fn), os.path.join(d, 'images', fn))
            lines = del_lines if key == 'deleted' else new_lines
            with open(os.path.join(d, 'labels', stem + '.txt'), 'w') as f:
                f.write('\n'.join(lines) + ('\n' if lines else ''))
            rr = dict(r)
            if key == 'deleted':
                reasons = sorted({c['reason'].split(':')[1] for c in all_changes if c['patch'] == stem and c['reason'].startswith('delete')})
                rr['code'] = 'delete:' + '+'.join(reasons)
                rr['n_inst'] = len(lines)
            rrows.append(rr)
        write_csv(os.path.join(d, 'manifest.csv'), fields, rrows)
        yr = dict(y2)
        yr.update(path=d, review_of=out, review_kind=key,
                  note='3_deleted: 라벨은 삭제 대상 인스턴스만(옛 범주). 확정(ok)=삭제 동의, 보류=유지' if key == 'deleted' else '새 라벨. 틀린 것만 고친다')
        with open(os.path.join(d, 'dataset.yaml'), 'w', encoding='utf-8') as f:
            yaml.safe_dump(yr, f, allow_unicode=True, sort_keys=False)
    # 요약
    from collections import Counter
    cnt = Counter((c['old'], c['new'] or '(삭제)', c['reason']) for c in all_changes)
    print(f'{out}: 패치 {len(new_rows)}, 바뀐 인스턴스 {len(all_changes)}')
    for (o, n, why), k in sorted(cnt.items(), key=lambda t: -t[1]):
        print(f'  {o:10s} → {n:10s} {why:16s} {k:5d}')
    for key, stems in review_items.items():
        print(f'  검수 {REVIEW_DIRS[key]}: {len(stems)} 패치')
    json.dump({'review_dirs': {REVIEW_DIRS[k]: len(v) for k, v in review_items.items()}, 'changes': len(all_changes)},
              open(os.path.join(review, 'summary.json'), 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
