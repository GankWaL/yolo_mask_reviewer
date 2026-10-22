#!/usr/bin/env python3
"""기준 적용 마스터(v2) + 확인 검수 결과(…_v2_review)를 합쳐 최종 4범주 마스터를 만들고, 촬영 묶음 단위로 학습/검증(/고정 검수)셋을 나눈다.
이미지는 **전처리 전 원본 패치**(--orig) 를 하드링크한다.

검수 결과 해석 (review_state.json 의 status):
  1_reassigned · 2_merged · 4_recheck :  ok → labels_reviewed 가 있으면 그것, 없으면 v2 라벨
                                        reject(제외) → --reject exclude : 그 패치를 학습·검증에서 뺀다 (manifest train_exclude=1)
                                                       --reject revert  : 규칙 적용 전(--old 마스터) 라벨로 되돌린다
  3_deleted                            :  reject(제외) → --deleted-reject agree : 삭제 그대로 (v2 라벨)
                                                        --deleted-reject exclude : 그 패치를 학습·검증에서 뺀다
                                        pending(보류) → 삭제 대상 인스턴스를 되살린다 (3_deleted/labels 의 인스턴스를 v2 라벨에 더함)
                                        ok(확정)      → 삭제 그대로
고정 검수셋(--test-frames) 프레임: --test exclude 면 학습·검증 어디에도 넣지 않고 test 폴더로만, --test include 면 묶음 분할에 그냥 포함.
분할: 묶음 = 프레임 stem 에서 끝 두 토큰(촬영 순번·시각)을 뺀 것(날짜_라벨러_seq). 묶음을 섞어 범주별 패치 수가 --val-frac 에 가깝게 검증에 배정 (seed 고정).

python scripts/make_defect_trainval.py V2_MASTER --review REVIEW_DIR --old OLD_MASTER --orig ORIG_DS --out-master FINAL --out-root ROOT --name NAME
  → FINAL/ (원본 이미지 + 최종 라벨 + manifest), ROOT/train_NAME, ROOT/valid_NAME[, ROOT/test_NAME], ROOT/NAME.yaml
"""
import argparse
import csv
import json
import os
import random
import shutil
from collections import Counter, defaultdict

import yaml

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from split_by_category import NEW_NAMES, link_or_copy, read_csv, write_csv  # noqa: E402


def read_lines(p):
    return [ln.rstrip('\n') for ln in open(p) if len(ln.split()) >= 7] if os.path.exists(p) else []


def group_key(stem):
    return '_'.join(stem.split('_')[:-2])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('master', help='기준 적용 마스터 (v2)')
    ap.add_argument('--review', help='확인 검수 폴더. 없으면 MASTER 를 이미 합쳐진 최종본으로 보고 분할만 한다 (manifest train_exclude 존중)')
    ap.add_argument('--old', help='규칙 적용 전 마스터 (reject revert 용)')
    ap.add_argument('--orig', help='원본 패치 데이터셋 (images/). --review 없이 분할만 할 때는 MASTER 의 이미지를 쓴다')
    ap.add_argument('--out-master', help='최종 마스터 출력. --review 없으면 MASTER 자체')
    ap.add_argument('--out-root', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--reject', choices=['exclude', 'revert'], default='exclude')
    ap.add_argument('--deleted-reject', choices=['agree', 'exclude'], default='agree')
    ap.add_argument('--test-frames', help='고정 검수셋 프레임 stem 목록')
    ap.add_argument('--test', choices=['exclude', 'include'], default='exclude')
    ap.add_argument('--val-frac', type=float, default=0.15)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    master = os.path.abspath(os.path.expanduser(a.master))
    root = os.path.abspath(os.path.expanduser(a.out_root))
    fields, rows = read_csv(os.path.join(master, 'manifest.csv'))
    if not a.review:
        final = master
        exts = {os.path.splitext(f)[0]: f for f in os.listdir(os.path.join(final, 'images'))}
        out_rows = [dict(r, train_exclude=int(r.get('train_exclude') or 0)) for r in rows]
        stats, exclude = {'split_only': True}, {r['stem'] for r in out_rows if r['train_exclude']}
        _split(a, final, root, fields, out_rows, exts, exclude, stats)
        return
    review, old, orig = (os.path.abspath(os.path.expanduser(p)) for p in (a.review, a.old, a.orig))
    final = os.path.abspath(os.path.expanduser(a.out_master))
    labels = {r['stem']: read_lines(os.path.join(master, 'labels', r['stem'] + '.txt')) for r in rows}
    exclude, note = set(), {}
    stats = Counter()
    for d in sorted(os.listdir(review)):
        sp = os.path.join(review, d, 'review_state.json')
        if not os.path.exists(sp):
            continue
        st = json.load(open(sp, encoding='utf-8'))
        for stem, v in st.items():
            s = v.get('status', 'pending')
            rv = os.path.join(review, d, 'labels_reviewed', stem + '.txt')
            if d.startswith('3_deleted'):
                if s == 'pending':
                    labels[stem] = labels[stem] + read_lines(os.path.join(review, d, 'labels', stem + '.txt'))
                    stats['deleted:restored'] += 1
                elif s == 'reject' and a.deleted_reject == 'exclude':
                    exclude.add(stem)
                    stats['deleted:excluded'] += 1
                else:
                    stats['deleted:agreed'] += 1
                continue
            if s == 'reject':
                if a.reject == 'exclude':
                    exclude.add(stem)
                    stats[f'{d}:excluded'] += 1
                else:
                    labels[stem] = read_lines(os.path.join(old, 'labels', stem + '.txt'))
                    stats[f'{d}:reverted'] += 1
                continue
            if os.path.exists(rv):
                labels[stem] = read_lines(rv)
                stats[f'{d}:edited'] += 1
            else:
                stats[f'{d}:kept'] += 1
            note[stem] = v.get('note') or note.get(stem)
    # 최종 마스터 (원본 이미지)
    exts = {os.path.splitext(f)[0]: f for f in os.listdir(os.path.join(orig, 'images'))}
    for sub in ('images', 'labels'):
        os.makedirs(os.path.join(final, sub), exist_ok=True)
    out_rows = []
    for r in rows:
        s = r['stem']
        link_or_copy(os.path.join(orig, 'images', exts[s]), os.path.join(final, 'images', exts[s]))
        lines = labels[s]
        with open(os.path.join(final, 'labels', s + '.txt'), 'w') as f:
            f.write('\n'.join(lines) + ('\n' if lines else ''))
        cats = sorted({NEW_NAMES[int(ln.split()[0])] for ln in lines}, key=NEW_NAMES.index)
        r = dict(r)
        r.update(n_inst=len(lines), classes=','.join(cats), code='+'.join(cats) if cats else 'no_defect', train_exclude=int(s in exclude), changed=r.get('changed', ''))
        out_rows.append(r)
    for c in ('train_exclude',):
        if c not in fields:
            fields.append(c)
    write_csv(os.path.join(final, 'manifest.csv'), fields, out_rows)
    y = yaml.safe_load(open(os.path.join(master, 'dataset.yaml'), encoding='utf-8'))
    y.update(path=final, train='images', val='images', names={i: n for i, n in enumerate(NEW_NAMES)}, images='원본 패치(전처리 전)',
             merged_review=dict(review=review, reject=a.reject, deleted_reject=a.deleted_reject, stats=dict(stats)))
    y.pop('preprocess', None)
    with open(os.path.join(final, 'dataset.yaml'), 'w', encoding='utf-8') as f:
        yaml.safe_dump(y, f, allow_unicode=True, sort_keys=False)
    _split(a, final, root, fields, out_rows, exts, exclude, stats)


def _split(a, final, root, fields, out_rows, exts, exclude, stats):
    test = set(l.strip() for l in open(a.test_frames)) if a.test_frames else set()
    by_group = defaultdict(list)
    test_rows = []
    for r in out_rows:
        if r['train_exclude']:
            continue
        frame = r['stem'].rsplit('_x', 1)[0]
        if frame in test and a.test == 'exclude':
            test_rows.append(r)
            continue
        by_group[group_key(frame)].append(r)
    cat_of = lambda r: [c for c in r['classes'].split(',') if c]
    total = Counter(c for rs in by_group.values() for r in rs for c in cat_of(r))
    total['patches'] = sum(len(rs) for rs in by_group.values())
    target = {k: v * a.val_frac for k, v in total.items()}
    keys = sorted(by_group)
    random.Random(a.seed).shuffle(keys)
    val_keys, have = set(), Counter()
    # 희귀 범주(streak·scratch)부터 목표에 맞추고, 나머지는 패치 수로
    for key in keys:
        rs = by_group[key]
        c = Counter(x for r in rs for x in cat_of(r))
        c['patches'] = len(rs)
        need = [k for k in ('streak', 'scratch', 'waterstain', 'spot', 'patches') if have[k] < target[k]]
        if not need:
            break
        # 이 묶음이 아직 모자란 범주를 채우고, 넘치는 범주를 크게 늘리지 않으면 검증으로
        gain = sum(c[k] for k in need)
        over = sum(max(0, have[k] + c[k] - target[k] * 1.2) for k in c if k not in need)
        if gain > 0 and over == 0:
            val_keys.add(key)
            have.update(c)
    splits = {'train': [r for k in keys if k not in val_keys for r in by_group[k]], 'valid': [r for k in val_keys for r in by_group[k]]}
    if test_rows:
        splits['test'] = test_rows
    for name, rs in splits.items():
        d = os.path.join(root, f'{name}_{a.name}')
        for sub in ('images', 'labels'):
            os.makedirs(os.path.join(d, sub), exist_ok=True)
        for r in rs:
            link_or_copy(os.path.join(final, 'images', exts[r['stem']]), os.path.join(d, 'images', exts[r['stem']]))
            shutil.copy2(os.path.join(final, 'labels', r['stem'] + '.txt'), os.path.join(d, 'labels', r['stem'] + '.txt'))
        write_csv(os.path.join(d, 'manifest.csv'), fields, rs)
        c = Counter(x for r in rs for x in cat_of(r))
        groups = len({group_key(r['stem'].rsplit('_x', 1)[0]) for r in rs})
        print(f'{name:5s} {d}: 패치 {len(rs):6d} (묶음 {groups:3d}, 라벨 없음 {sum(1 for r in rs if not r["classes"]):5d}) ' + ' '.join(f'{k} {c[k]}' for k in NEW_NAMES))
    yp = os.path.join(root, f'{a.name}.yaml')
    yy = {'path': root, 'train': f'train_{a.name}/images', 'val': f'valid_{a.name}/images', 'names': {i: n for i, n in enumerate(NEW_NAMES)},
          'source_master': final, 'split': dict(unit='촬영 묶음(날짜_라벨러_seq)', val_frac=a.val_frac, seed=a.seed, test=a.test, test_frames=a.test_frames)}
    if 'test' in splits:
        yy['test'] = f'test_{a.name}/images'
    with open(yp, 'w', encoding='utf-8') as f:
        yaml.safe_dump(yy, f, allow_unicode=True, sort_keys=False)
    print('검수 반영:', dict(stats), '| 제외 패치', len(exclude), '|', yp)


if __name__ == '__main__':
    main()
