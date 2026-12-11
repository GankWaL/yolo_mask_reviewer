#!/usr/bin/env python3
"""현장 검수 통합본(merge_review_parts.py 출력)을 제품(object_id) 단위로 train/val/test 로 나누고, make_window_tiles.py 에 줄 프레임 목록을 만든다.

규칙 (결정적 — 같은 입력·같은 --salt 면 같은 결과)
  1) 단위 = 같은 자리 묶음: object_id 를 --spots(labels.csv) 의 spot_id 공유로 이은 묶음(union-find). 묶음 키 = 묶음 안 가장 작은 object_id.
     한 묶음은 통째로 한 분할로 간다. 창(프레임)은 제품을 따라간다.
  2) 잠금 (우선순위 순)
     a. test: captured_at_local 이 --lock-test-time START END 안인 창이 있는 제품이 묶음에 있으면 묶음 전체 test
     b. train: --lock-train-set 세트(manifest set 열, 없으면 stem 접두) 창이 있는 제품이 묶음에 있으면 묶음 전체 train
     c. train: --lock-train-objects 목록의 제품이 묶음에 있으면 묶음 전체 train
     a 와 b/c 가 한 묶음에서 부딪치면 a(test)가 이기고, split_objects.csv 의 lock_conflict 와 요약에 남긴다.
  3) 남은 묶음: 묶음이 가진 클래스 중 전체(입력 전체 ok 창) 인스턴스 수가 가장 적은 클래스로 층을 나눈다 (라벨 없는 묶음은 none,
     ok 창이 하나도 없는 묶음은 no_ok). 층 안에서 md5("<salt>:" + 묶음 키) 오름차순으로 세워
     10개 주기 [val, test, train, train, train, val, train, train, train, train] 로 배정한다.
  4) 클래스 수는 입력 폴더의 ok 창(status ok, train_exclude 0) 최종 라벨로 센다. 보류 폴더(HOLD)처럼 status 열이 없는 창은
     ok 가 아닌 창으로 보고 잠금·제품 목록에만 쓴다.

입력: --merged 통합본 폴더들(manifest.csv, labels/; HOLD 폴더도 줄 수 있다), --spots labels.csv(object_id, spot_id 열)
출력 (--out 폴더, split_objects.csv 가 이미 있으면 멈춤)
  split_objects.csv  제품 1줄: object_id, object_name, group, group_size, sets, n_win(ok 창), 클래스별 인스턴스, lock, lock_conflict, stratum, split
  test_frames.txt    test 제품의 프레임 (make_window_tiles.py --test-frames)
  val_frames.csv     frame 열, val 제품의 프레임 (make_window_tiles.py --val-manifest)
  objects_<SET>.csv  --lock-train-set 세트 창이 있는 제품 (object_id, object_name, n_win = 그 세트 창 수, split)
  objects_<NAME>.csv --lock-test-time 구간 창이 있는 제품 (object_id, object_name, n_win = 구간 안 창 수, split), NAME = --lock-test-name
표준 출력: 분할별 제품·창(세트별)·클래스별 인스턴스(not_defect 는 세트별) 표, 잠금 충돌, 같은 spot_id·object_id·프레임이 두 분할에 걸친 수.

python scripts/split_field_objects.py --merged MERGED/op MERGED/op_hold MERGED/f MERGED/f_hold \\
    --spots field_nd_review_20261207/labels.csv --lock-test-time '2026-12-02 19:00:00' '2026-12-03 10:47:00' --lock-test-name b1202 \\
    --lock-train-set F --lock-train-objects lock_train_field_collect_objects.txt --out OUT/splits
"""
import argparse
import collections
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from split_by_category import NAMES5, read_csv, write_csv  # noqa: E402

CYCLE = ['val', 'test', 'train', 'train', 'train', 'val', 'train', 'train', 'train', 'train']
SPLITS = ('train', 'val', 'test')


def label_classes(path):
    if not os.path.exists(path):
        return []
    return [int(ln.split()[0]) for ln in open(path) if len(ln.split()) >= 7]


def win_set(r):
    return r.get('set') or r['stem'].split('_')[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--merged', nargs='+', required=True)
    ap.add_argument('--spots', required=True, help='labels.csv (object_id, spot_id)')
    ap.add_argument('--lock-test-time', nargs=2, metavar=('START', 'END'), required=True)
    ap.add_argument('--lock-test-name', default='lock_test', help='test 잠금 구간 이름 (objects_<NAME>.csv)')
    ap.add_argument('--lock-train-set', required=True)
    ap.add_argument('--lock-train-objects', required=True, help='train 으로 잠글 object_id 목록 (한 줄에 하나)')
    ap.add_argument('--salt', default='s0')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = os.path.abspath(os.path.expanduser(a.out))
    if os.path.exists(os.path.join(out, 'split_objects.csv')):
        sys.exit(f'이미 있음: {out}/split_objects.csv')
    t0, t1 = a.lock_test_time

    # 창: (폴더, manifest 행, ok 여부, 클래스 목록)
    wins, names = [], NAMES5
    for d in a.merged:
        d = os.path.abspath(os.path.expanduser(d))
        _, rows = read_csv(os.path.join(d, 'manifest.csv'))
        for r in rows:
            ok = r.get('status') == 'ok' and r.get('train_exclude', '0') in ('0', '')
            cls = label_classes(os.path.join(d, 'labels', r['stem'] + '.txt')) if ok else []
            wins.append((d, r, ok, cls))
    obj_name, obj_sets, n_ok = {}, collections.defaultdict(set), collections.Counter()
    obj_cls = collections.defaultdict(collections.Counter)
    in_time, in_set = collections.Counter(), collections.Counter()
    for d, r, ok, cls in wins:
        o = r['object_id']
        obj_name[o] = r['object_name']
        obj_sets[o].add(win_set(r))
        if ok:
            n_ok[o] += 1
            for c in cls:
                obj_cls[o][c] += 1
        if t0 <= r['captured_at_local'] <= t1:
            in_time[o] += 1
        if win_set(r) == a.lock_train_set:
            in_set[o] += 1
    objs = sorted(obj_name)
    lock_objs = set(open(os.path.expanduser(a.lock_train_objects)).read().split())

    # 1) 같은 자리 묶음
    par = {o: o for o in objs}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    _, spot_rows = read_csv(a.spots)
    spot_objs = collections.defaultdict(set)
    for r in spot_rows:
        if r['object_id'] in par and r['spot_id']:
            spot_objs[r['spot_id']].add(r['object_id'])
    for v in spot_objs.values():
        v = sorted(v)
        for x in v[1:]:
            par[find(x)] = find(v[0])
    members = collections.defaultdict(list)
    for o in objs:
        members[find(o)].append(o)
    gkey = {o: min(ms) for ms in members.values() for o in ms}
    groups = {min(ms): ms for ms in members.values()}

    # 2) 잠금
    total = collections.Counter()
    for o in objs:
        total.update(obj_cls[o])
    order = sorted(range(len(names)), key=lambda c: (total[c], c))  # 전체 인스턴스가 적은 클래스부터
    split, lock, conflict, stratum = {}, {}, {}, {}
    free = collections.defaultdict(list)
    for g, ms in groups.items():
        reasons_train = []
        if any(in_set[o] for o in ms):
            reasons_train.append(f'train:set={a.lock_train_set}')
        if any(o in lock_objs for o in ms):
            reasons_train.append('train:objects')
        if any(in_time[o] for o in ms):
            split[g], lock[g] = 'test', f'test:{a.lock_test_name}'
            conflict[g] = '+'.join(reasons_train)
        elif reasons_train:
            split[g], lock[g], conflict[g] = 'train', '+'.join(reasons_train), ''
        else:
            lock[g] = conflict[g] = ''
            cnt = collections.Counter()
            for o in ms:
                cnt.update(obj_cls[o])
            if not any(n_ok[o] for o in ms):
                stratum[g] = 'no_ok'
            else:
                stratum[g] = next((names[c] for c in order if cnt[c]), 'none')
            free[stratum[g]].append(g)
    # 3) 층 안 md5 순서로 주기 배정
    for s, gs in free.items():
        gs.sort(key=lambda g: hashlib.md5(f'{a.salt}:{g}'.encode()).hexdigest())
        for i, g in enumerate(gs):
            split[g] = CYCLE[i % len(CYCLE)]
    osplit = {o: split[gkey[o]] for o in objs}

    # 출력
    os.makedirs(out, exist_ok=True)
    fields = ['object_id', 'object_name', 'group', 'group_size', 'sets', 'n_win'] + list(names) + ['lock', 'lock_conflict', 'stratum', 'split']
    rows = []
    for o in objs:
        g = gkey[o]
        rows.append(dict(object_id=o, object_name=obj_name[o], group=g, group_size=len(groups[g]), sets='|'.join(sorted(obj_sets[o])),
                         n_win=n_ok[o], **{n: obj_cls[o][c] for c, n in enumerate(names)}, lock=lock[g], lock_conflict=conflict[g],
                         stratum=stratum.get(g, ''), split=osplit[o]))
    write_csv(os.path.join(out, 'split_objects.csv'), fields, rows)
    frames = {s: sorted({r['frame'] for _, r, _, _ in wins if osplit[r['object_id']] == s}) for s in SPLITS}
    with open(os.path.join(out, 'test_frames.txt'), 'w') as f:
        f.write(''.join(x + '\n' for x in frames['test']))
    write_csv(os.path.join(out, 'val_frames.csv'), ['frame'], [dict(frame=x) for x in frames['val']])
    for nm, cnt in ((a.lock_train_set, in_set), (a.lock_test_name, in_time)):
        write_csv(os.path.join(out, f'objects_{nm}.csv'), ['object_id', 'object_name', 'n_win', 'split'],
                  [dict(object_id=o, object_name=obj_name[o], n_win=cnt[o], split=osplit[o]) for o in objs if cnt[o]])

    # 요약
    sets = sorted({win_set(r) for _, r, _, _ in wins})
    print(f'{out}: 제품 {len(objs)}, 묶음 {len(groups)} (2개 이상 {sum(1 for v in groups.values() if len(v) > 1)}), '
          f'창 {len(wins)} (ok {sum(1 for w in wins if w[2])})')
    print('  층 순서 (전체 인스턴스 적은 클래스부터): ' + ' < '.join(f'{names[c]} {total[c]}' for c in order))
    print('  잠금 묶음: ' + ', '.join(f'{k} {v}' for k, v in sorted(collections.Counter(lock[g] for g in groups if lock[g]).items())))
    print('  남은 묶음 층: ' + ', '.join(f'{k} {len(v)}' for k, v in sorted(free.items())))
    print('| 분할 | 묶음 | 제품 (ok 창 있음) | ok 창 | ' + ' | '.join(sets) + ' | ' + ' | '.join(names[:4])
          + ' | not_defect (' + '/'.join(sets) + ') | 프레임 |')
    print('|' + '---|' * (6 + len(sets) + 4))
    for s in SPLITS:
        ok = [(r, cls) for _, r, o, cls in wins if o and osplit[r['object_id']] == s]
        so = [o for o in objs if osplit[o] == s]
        ns = collections.Counter(win_set(r) for r, _ in ok)
        ci = collections.Counter(c for _, cls in ok for c in cls)
        nd = collections.Counter(win_set(r) for r, cls in ok for c in cls if c == 4)
        print(f'| {s} | {len({gkey[o] for o in so})} | {len(so)} ({sum(1 for o in so if n_ok[o])}) | {len(ok)} | '
              + ' | '.join(str(ns[x]) for x in sets) + ' | ' + ' | '.join(str(ci[c]) for c in range(4))
              + f' | {ci[4]} (' + '/'.join(str(nd[x]) for x in sets) + f') | {len(frames[s])} |')
    conf = [(g, lock[g], conflict[g]) for g in groups if conflict[g]]
    print(f'  잠금 충돌 묶음 {len(conf)}: ' + ('; '.join(f'{g} ({len(groups[g])} 제품) {lk} ← {c}' for g, lk, c in conf) or '없음'))
    # 걸침 검사: 프레임 목록으로 다시 정한 창의 분할 (make_window_tiles.py 와 같은 방식)
    test_set, val_set = set(frames['test']), set(frames['val'])
    wsplit = [('test' if r['frame'] in test_set else 'val' if r['frame'] in val_set else 'train', r) for _, r, _, _ in wins]
    by_obj, by_frame = collections.defaultdict(set), collections.defaultdict(set)
    for s, r in wsplit:
        by_obj[r['object_id']].add(s)
        by_frame[r['frame']].add(s)
    by_spot = collections.defaultdict(set)
    for r in spot_rows:
        if r['object_id'] in osplit and r['spot_id']:
            by_spot[r['spot_id']].add(osplit[r['object_id']])
    n_obj = sum(1 for v in by_obj.values() if len(v) > 1)
    n_frame = sum(1 for v in by_frame.values() if len(v) > 1)
    n_spot = sum(1 for v in by_spot.values() if len(v) > 1)
    print(f'  두 분할에 걸친 수: spot_id {n_spot}, object_id {n_obj}, 프레임 {n_frame}, '
          f'test·val 프레임 목록 겹침 {len(test_set & val_set)}')
    if n_obj or n_frame or n_spot or test_set & val_set:
        sys.exit('오류: 분할에 걸친 단위가 있다')


if __name__ == '__main__':
    main()
