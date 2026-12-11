#!/usr/bin/env python3
"""전수 검수 부분 폴더(split_review_parts.py 의 part*)의 검수 결과를 라벨 기준표에 맞춰 하나로 모은다.

기준표: SL_defects/docs/label_criteria_20261209.md. 부분 폴더마다 labels/(검수 전)·labels_reviewed/(검수자 편집)·review_state.json 을 읽는다.
라벨 수치는 원본 px (manifest w·h), 폴리곤 여유는 창 px (manifest width·height, 0.714 배) 로 계산한다.

출력 (같은 창 이미지 하드링크)
  OUT     : 판정 ok·reject 창. labels = 최종 라벨, manifest 에 status·train_exclude(ok 가 아니면 1)·edited 열, review_state.json, changes.csv.
            ok 창에는 기준표 수치 규칙을 적용한다:
              - 면적 < --min-area 삭제, 패턴 밖(폴리곤 안 w 최대 < --w-thresh, --raw 를 줄 때) 삭제
              - waterstain: 긴변 < --ws-min 이면 무늬 판정을 하지 않고 spot 으로 보고 아래 수치 규칙을 적용 (여유를 더하기 전 폴리곤으로 잰다)
              - spot: 길쭉함 ≥ 3 → scratch(두께 ≤ 18)/streak, 긴변 > 60 → streak
              - scratch: 길쭉함 < 3 → spot(긴변 > 60 이면 streak), 두께 > 18 → streak
              - 검수자가 다시 그리지 않은 waterstain·streak 폴리곤에 --margin 창 px 여유를 더한다 (검수자가 다시 그린 폭에 맞춤)
            streak 은 눈으로 정하는 범주(경계선 위 결함, 무늬 없는 흐린 덩어리)가 있어 자동으로 바꾸지 않고, 작거나 가늘고 긴 것만 RECHECK 로 보낸다.
            not_defect(클래스 4, 5클래스 데이터셋)는 검수자 라벨 그대로 둔다 — 위 수치 규칙·여유·패턴 밖 삭제·재확인 표시를 모두 건너뛴다.
            같은 창 합치기: 여러 part 의 ok 창이 manifest (frame, x, y, w, h) 가 같으면(같은 그림을 두 번 검수) 규칙 적용 뒤 라벨로 한 창에 모은다.
              남길 창 = 최종 라벨이 가장 많은 창(같으면 --parts 순서상 앞). 다른 창의 라벨은 남길 창의 라벨과 같은 자국(창 px 마스크 IoU ≥ 0.1,
              한쪽 무게중심이 다른 쪽 폴리곤 안, 또는 무게중심 거리 ≤ 3 창 px)이면 남길 창의 것을 쓰고(클래스가 다르면 changes.csv
              dup_class_conflict + RECHECK chk_dup_class), 없으면 더한다(dup_add). 남기지 않은 창은 OUT 에 넣지 않고 OUT/dup_windows.csv 에 적는다.
  HOLD    : 판정 보류(pending, 판정 없음 = 툴에서 보류로 보임) 창. 부분 폴더의 labels/·labels_reviewed/·review_state 를 그대로 옮긴 검수 폴더 — 학습에서 뺀다.
  RECHECK : OUT 의 ok 창 중 범주 확인이 필요한 창 (code = 확인 종류, 메모 = 위치·질문, 상태 보류). 고친 뒤 --apply-recheck 로 OUT 에 반영.
              chk_streak_small : 길쭉하지 않고 긴변 ≤ 60 인 streak — 경계선 위·흐린 덩어리면 streak, 20px 이상이고 무늬가 보이면 waterstain, 또렷한 점이면 spot
                                 길쭉하고 가는 streak — 경계선 위(기준표 §2.1)면 streak, 그 밖의 가는 선이면 scratch
              chk_ws_from_streak : 검수자가 streak → waterstain 으로 바꾼 것 — 경계선 위면 streak, 아니고 고리·간섭무늬가 보이면 waterstain,
                                 무늬 없는 흐린 덩어리면 streak, 그 밖은 수치 규칙
              chk_edge : streak 이 아닌데 밝은 경계선에 닿은 것 (--raw 를 줄 때, defect_edge_line.py) — 경계선 위(기준표 §2.1)면 streak, 아니면 그대로
                         (chk_ws_from_streak 로 이미 묻는 인스턴스에는 붙이지 않는다)
              chk_dup_class : 같은 창 합치기에서 같은 자국의 클래스가 part 마다 다른 것 — 남길 창의 클래스로 두었으니 맞는 클래스로 고친다

python scripts/merge_review_parts.py PARTS_DIR --parts part2 part3 --out OUT --hold HOLD --recheck RECHECK [--raw RAW_FRAMES] [--margin 1.5] [--ws-min 20]
python scripts/merge_review_parts.py --apply-recheck RECHECK --out OUT     # 재확인 결과(labels_reviewed·상태)를 OUT 에 반영
"""
import argparse
import collections
import json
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
from mask_reviewer import maskops  # noqa: E402
from split_by_category import NAMES5, ds_names, link_or_copy, read_csv, write_csv  # noqa: E402

SPOT, WS, SC, ST = range(4)
RULE_CLASSES = (SPOT, WS, SC, ST)  # 수치 규칙·여유·재확인을 적용하는 클래스 (not_defect 는 검수자 라벨 그대로)
DUP_IOU, DUP_DIST = 0.1, 3.0       # 같은 창 합치기: 같은 자국으로 보는 마스크 IoU, 무게중심 거리(창 px)
EPS, MIN_AREA_WIN = 0.7, 0.0  # 검수 툴 저장과 같은 폴리곤 단순화 (면적 하한 없음)


def read_labels(path):
    out = []
    if os.path.exists(path):
        for ln in open(path):
            p = ln.split()
            if len(p) >= 7:
                out.append((int(p[0]), np.array(p[1:], np.float32).reshape(-1, 2)))
    return out


def write_labels(path, insts):
    with open(path, 'w') as f:
        for c, q in insts:
            f.write(f'{c} ' + ' '.join(f'{v:.6f}' for v in q.ravel()) + '\n')


def masks(insts, W, H):
    return [maskops.polygon_to_mask(q * [W, H], H, W) for _, q in insts]


def best_iou(m, others):
    best = 0.0
    for o in others:
        inter = np.count_nonzero(m & o)
        if inter:
            best = max(best, inter / np.count_nonzero(m | o))
    return best


def fix_class(c, k, a):
    if c == WS and k['maxside'] < a.ws_min:
        c = SPOT  # 무늬 판정 하한 미만 — spot 으로 보고 수치 규칙을 적용
    if c == SPOT:
        if k['elong'] >= a.elong:
            return SC if k['thick'] <= a.thick else ST
        if k['maxside'] > a.big:
            return ST
    elif c == SC:
        if k['elong'] < a.elong:
            return ST if k['maxside'] > a.big else SPOT
        if k['thick'] > a.thick:
            return ST
    return c


def process(job):
    """ok 창 하나: 기준 수치 적용 + 여유 + 재확인 표시.
    반환 (stem, 최종 인스턴스, 변경 목록, 재확인 목록 [(최종 인스턴스 번호, 종류, 메모)], 원본 프레임을 못 읽었는지)."""
    stem, r, orig, fin, edited, a = job
    cv2.setNumThreads(1)  # 작업자마다 OpenCV 내부 스레드가 겹치지 않게
    W, H = int(r['width']), int(r['height'])      # 창 px
    w, h = int(r['w']), int(r['h'])               # 원본 px
    wmap = maps = None
    if a.raw and fin:
        im = cv2.imread(os.path.join(a.raw, r['frame'] + '.png'), cv2.IMREAD_GRAYSCALE)
        if im is not None:
            from defect_edge_line import on_edge_line, window_maps
            x, y = int(r['x']), int(r['y'])
            maps = window_maps(im[y:y + h, x:x + w])
            wmap = maps['w']
    no_raw = bool(a.raw and fin and maps is None)
    # 검수자가 다시 그리지 않은 인스턴스: 원래 라벨의 툴 저장 왕복본과 IoU ≥ 0.95
    if edited:
        rt = []
        for c, q in orig:
            ln = maskops.mask_to_yolo_line(c, maskops.polygon_to_mask(q * [W, H], H, W), W, H, EPS, MIN_AREA_WIN)
            if ln:
                v = ln.split()
                rt.append((int(v[0]), np.array(v[1:], np.float32).reshape(-1, 2)))
        rt_m, fin_m = masks(rt, W, H), masks(fin, W, H)
        org_m = masks(orig, W, H)
    out, changes, checks = [], [], []
    for i, (c, q) in enumerate(fin):
        if c not in RULE_CLASSES:
            out.append((c, q))
            continue
        q0 = q  # 여유를 더하기 전 폴리곤
        k = metrics(q * [w, h])
        cx, cy = (q.mean(0) * [W, H]).round().astype(int)
        base = dict(stem=stem, part=r['part'], inst=i, cls_from=NAMES5[c], x=cx, y=cy,
                    area=round(k['area'], 1), maxside=round(k['maxside'], 1), thick=round(k['thick'], 1), elong=round(k['elong'], 2))
        if k['area'] < a.min_area:
            changes.append(dict(base, action='delete_small', cls_to=''))
            continue
        if wmap is not None:
            mk = maskops.polygon_to_mask(q * [w, h], h, w)
            if mk.any() and float(wmap[mk].max()) < a.w_thresh:
                changes.append(dict(base, action='delete_outside', cls_to=''))
                continue
        c2 = fix_class(c, k, a)
        if c2 != c:
            changes.append(dict(base, action='class', cls_to=NAMES5[c2]))
        untouched = (not edited) or best_iou(fin_m[i], [m for (cr, _), m in zip(rt, rt_m) if cr == c]) >= 0.95
        if a.margin > 0 and c2 in (WS, ST) and untouched:
            m = maskops.polygon_to_mask(q * [W, H], H, W)
            d = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
            ln = maskops.mask_to_yolo_line(c2, d <= a.margin, W, H, EPS, MIN_AREA_WIN)
            if ln:
                q = np.array(ln.split()[1:], np.float32).reshape(-1, 2)
                changes.append(dict(base, action='margin', cls_to=NAMES5[c2]))
        if c2 == ST and k['elong'] < a.elong and k['maxside'] <= a.big:
            checks.append((len(out), 'chk_streak_small', f'streak 작음 ({cx},{cy}): 경계선 위·흐린 덩어리=streak / 20px 이상이고 무늬 보임=waterstain / 또렷한 점=spot'))
        elif c2 == ST and k['elong'] >= a.elong and k['thick'] <= a.thick:
            checks.append((len(out), 'chk_streak_small', f'streak 가늘고 김 ({cx},{cy}): 경계선 위(선 모양 바뀜·선을 따라 붙음, 가로지르는 긁힘 제외)=streak / 그 밖의 가는 선=scratch'))
        from_st = False
        if edited and c2 == WS:
            # 원래 streak 이던 자리를 waterstain 으로 바꾼 것
            i_st = best_iou(fin_m[i], [m for (co, _), m in zip(orig, org_m) if co == ST])
            i_ws = best_iou(fin_m[i], [m for (co, _), m in zip(orig, org_m) if co == WS])
            from_st = i_st >= 0.1 and i_st > i_ws
            if from_st:
                checks.append((len(out), 'chk_ws_from_streak', f'streak→waterstain ({cx},{cy}): 경계선 위=streak / 아니고 고리·간섭무늬 보임=waterstain / '
                                                     '무늬 없는 흐린 덩어리=streak / 그 밖은 수치 규칙'))
        if maps is not None and c2 != ST and not from_st and on_edge_line(maps, q0 * [w, h]):
            checks.append((len(out), 'chk_edge', f'{NAMES5[c2]} 경계선 후보 ({cx},{cy}): 경계선 위(선 모양 바뀜·선을 따라 붙음, 가로지르는 긁힘 제외)=streak / 아니면 그대로'))
        out.append((c2, q))
    return stem, out, changes, checks, no_raw


def save_yaml(src_yaml, dst_dir, names, **extra):
    y = yaml.safe_load(open(src_yaml, encoding='utf-8'))
    for k in ('part', 'parts', 'seed'):
        y.pop(k, None)
    y.update(path=dst_dir, names={i: n for i, n in enumerate(names)}, **extra)
    with open(os.path.join(dst_dir, 'dataset.yaml'), 'w', encoding='utf-8') as f:
        yaml.safe_dump(y, f, allow_unicode=True, sort_keys=False)


def dump_state(path, st):
    json.dump(st, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, sort_keys=True)


def window_geom(insts, W, H):
    """인스턴스마다 (창 px 마스크, 무게중심, 창 px 폴리곤)."""
    out = []
    for _, q in insts:
        p = (q * [W, H]).astype(np.float32)
        m = maskops.polygon_to_mask(p, H, W)
        ys, xs = np.nonzero(m)
        out.append((m, np.array([xs.mean(), ys.mean()]) if xs.size else p.mean(0), p))
    return out


def same_mark(g1, g2):
    """같은 자국이면 (IoU, 무게중심 거리), 아니면 None."""
    (m1, c1, p1), (m2, c2, p2) = g1, g2
    iou = np.count_nonzero(m1 & m2) / max(np.count_nonzero(m1 | m2), 1)
    dist = float(np.hypot(*(c1 - c2)))
    if (iou >= DUP_IOU or dist <= DUP_DIST or cv2.pointPolygonTest(p2, (float(c1[0]), float(c1[1])), False) >= 0
            or cv2.pointPolygonTest(p1, (float(c2[0]), float(c2[1])), False) >= 0):
        return iou, dist
    return None


def merge_dup_windows(rows_all, kept, changes, checks):
    """같은 창(frame, x, y, w, h)을 두 번 이상 검수한 ok 창을 한 창(남길 창)에 모은다.
    남기지 않은 창은 rows_all·kept·checks·changes 에서 빼고(그 창의 라벨은 OUT 에 쓰이지 않는다), 그 창마다 dup_windows.csv 행을 돌려준다."""
    groups = collections.defaultdict(list)
    for k, (_, r) in enumerate(rows_all):
        if r['status'] == 'ok' and r.get('frame'):
            groups[win_key(r)].append(k)
    dup_rows, drop = [], set()
    for ks in groups.values():
        if len(ks) < 2:
            continue
        keep = max(ks, key=lambda k: (len(kept[rows_all[k][1]['stem']]), -k))  # 라벨이 가장 많은 창, 같으면 --parts 순서상 앞
        rk = rows_all[keep][1]
        sk = rk['stem']
        W, H, w, h = (int(rk[c]) for c in ('width', 'height', 'w', 'h'))
        insts = kept[sk]
        geo = window_geom(insts, W, H)
        src = [rk['part']] * len(insts)  # 남길 창 라벨마다 처음 그린 part
        for k in ks:
            if k == keep:
                continue
            r = rows_all[k][1]
            s = r['stem']
            n_add = n_conf = 0
            n0 = len(geo)  # 이 창에서 더한 라벨끼리는 비교하지 않는다 (한 창 안의 겹친 라벨은 그대로 둔다)
            added = {}  # 이 창의 인스턴스 번호 → 남길 창에 더한 번호
            for j, ((c, q), g) in enumerate(zip(kept[s], window_geom(kept[s], W, H))):
                km = metrics(q * [w, h])
                cx, cy = g[1].round().astype(int)
                base = dict(stem=sk, part=rk['part'], x=cx, y=cy, area=round(km['area'], 1), maxside=round(km['maxside'], 1),
                            thick=round(km['thick'], 1), elong=round(km['elong'], 2))
                cand = [(m[0], -m[1], i) for i, gk in enumerate(geo[:n0]) for m in [same_mark(g, gk)] if m]
                if cand:
                    i = max(cand)[2]
                    ck = insts[i][0]
                    if ck != c:
                        n_conf += 1
                        changes.append(dict(base, inst=i, action='dup_class_conflict', cls_from=NAMES5[c], cls_to=NAMES5[ck]))
                        checks[sk].append((i, 'chk_dup_class', f'같은 창 클래스 충돌 ({cx},{cy}): {src[i]} {NAMES5[ck]} ↔ {r["part"]} {NAMES5[c]}'
                                                               f' — {NAMES5[ck]} 로 둠, 맞는 클래스로 고친다'))
                    continue
                insts.append((c, q))
                geo.append(g)
                src.append(r['part'])
                added[j] = len(insts) - 1
                n_add += 1
                changes.append(dict(base, inst=len(insts) - 1, action='dup_add', cls_from=NAMES5[c], cls_to=NAMES5[c]))
            for j, kind, note in checks.pop(s, []):  # 더한 라벨의 재확인 표시는 남길 창으로 옮긴다
                if j in added:
                    checks[sk].append((added[j], kind, note))
            drop.add(k)
            dup_rows.append(dict(stem=s, part=r['part'], dup_of=sk, n_labels=len(kept[s]), n_added=n_add, n_conflict=n_conf))
    rows_all[:] = [x for k, x in enumerate(rows_all) if k not in drop]
    dropped = {d['stem'] for d in dup_rows}
    changes[:] = [d for d in changes if d['stem'] not in dropped]
    for s in dropped:
        kept.pop(s)
    return dup_rows


def win_key(r):
    return tuple(r[c] for c in ('frame', 'x', 'y', 'w', 'h'))


def classes_of(insts):
    return '+'.join(sorted({NAMES5[c] for c, _ in insts}, key=NAMES5.index))


def merge(a):
    root = os.path.abspath(os.path.expanduser(a.parts_dir))
    out, hold, rchk = (os.path.abspath(os.path.expanduser(p)) for p in (a.out, a.hold, a.recheck))
    for d in (out, hold, rchk):
        if os.path.exists(d):
            sys.exit(f'이미 있음: {d} (새 날짜 폴더로 만든다)')
    fields, rows_all, jobs, st_all, kept = None, [], [], {}, {}
    hold_rows, part_names = [], []
    for p in a.parts:
        pd = os.path.join(root, p)
        part_names.append(ds_names(pd))
        f, rows = read_csv(os.path.join(pd, 'manifest.csv'))
        fields = fields or f
        st = json.load(open(os.path.join(pd, 'review_state.json'), encoding='utf-8'))
        for r in rows:
            s = r['stem']
            status = st.get(s, {}).get('status', 'pending')
            rp = os.path.join(pd, 'labels_reviewed', s + '.txt')
            edited = os.path.exists(rp)
            if status not in ('ok', 'reject'):
                hold_rows.append((pd, r, st.get(s)))
                continue
            orig = read_labels(os.path.join(pd, 'labels', s + '.txt'))
            fin = read_labels(rp) if edited else orig
            bad = [c for c, _ in fin if c >= len(part_names[-1])]
            if bad:
                sys.exit(f'{pd}: {s} 라벨 클래스 {sorted(set(bad))} 가 dataset.yaml names {part_names[-1]} 밖이다')
            r = dict(r, status=status, train_exclude=int(status != 'ok'), edited=int(edited))
            rows_all.append((pd, r))
            st_all[s] = st[s]
            if status == 'ok':
                jobs.append((s, r, orig, fin, edited, a))
            else:
                kept[s] = fin
    names = max(part_names, key=len)  # 4범주 part 와 5클래스 part 를 섞으면 5클래스
    if any(n != names for n in part_names):
        print(f'알림: part 마다 names 가 다르다 — 가장 긴 목록 {names} 을 쓴다')
    changes, checks, no_raw = [], collections.defaultdict(list), []
    with Pool(a.workers) as pool:
        for s, insts, ch, ck, nr in pool.imap_unordered(process, jobs, chunksize=4):
            kept[s] = insts
            changes += ch
            if ck:
                checks[s] = ck
            if nr:
                no_raw.append(s)
    dup_rows = merge_dup_windows(rows_all, kept, changes, checks)
    for d in dup_rows:
        st_all.pop(d['stem'])
    # OUT
    for sub in ('images', 'labels'):
        os.makedirs(os.path.join(out, sub))
    if dup_rows:
        write_csv(os.path.join(out, 'dup_windows.csv'), ['stem', 'part', 'dup_of', 'n_labels', 'n_added', 'n_conflict'], dup_rows)
    fo = [x for x in fields if x != 'part'] + ['part', 'status', 'train_exclude', 'edited']
    rows_out = []
    for pd, r in rows_all:
        s = r['stem']
        link_or_copy(os.path.join(pd, 'images', s + '.png'), os.path.join(out, 'images', s + '.png'))
        write_labels(os.path.join(out, 'labels', s + '.txt'), kept[s])
        r['n_inst'], r['classes'] = len(kept[s]), classes_of(kept[s])
        rows_out.append(r)
    write_csv(os.path.join(out, 'manifest.csv'), fo, rows_out)
    dump_state(os.path.join(out, 'review_state.json'), st_all)
    write_csv(os.path.join(out, 'changes.csv'),
              ['stem', 'part', 'inst', 'action', 'cls_from', 'cls_to', 'x', 'y', 'area', 'maxside', 'thick', 'elong'],
              sorted(changes, key=lambda d: (d['stem'], d['inst'])))
    first = os.path.join(root, a.parts[0], 'dataset.yaml')
    save_yaml(first, out, names, merged_parts=a.parts, criteria='SL_defects/docs/label_criteria_20261209.md', margin_win_px=a.margin, ws_min_px=a.ws_min,
              note='status·train_exclude 는 manifest 와 review_state.json. reject(train_exclude=1)는 학습에서 뺀다.')
    # HOLD
    os.makedirs(os.path.join(hold, 'images'))
    os.makedirs(os.path.join(hold, 'labels'))
    hst = {}
    for pd, r, e in hold_rows:
        s = r['stem']
        link_or_copy(os.path.join(pd, 'images', s + '.png'), os.path.join(hold, 'images', s + '.png'))
        for sub in ('labels', 'labels_reviewed'):
            sp = os.path.join(pd, sub, s + '.txt')
            if os.path.exists(sp):
                os.makedirs(os.path.join(hold, sub), exist_ok=True)
                shutil.copy2(sp, os.path.join(hold, sub, s + '.txt'))
        if e:
            hst[s] = e
    write_csv(os.path.join(hold, 'manifest.csv'), fields, [r for _, r, _ in hold_rows])
    dump_state(os.path.join(hold, 'review_state.json'), hst)
    save_yaml(first, hold, names, held_from=[os.path.join(root, p) for p in a.parts],
              note='판정 보류·판정 없음 창. 학습에서 뺀다. 확인이 끝나면 부분 폴더처럼 merge_review_parts.py 로 모은다.')
    # RECHECK
    for sub in ('images', 'labels'):
        os.makedirs(os.path.join(rchk, sub))
    rst, rrows = {}, []
    byst = {r['stem']: r for _, r in rows_all}
    for s in sorted(checks):
        link_or_copy(os.path.join(out, 'images', s + '.png'), os.path.join(rchk, 'images', s + '.png'))
        shutil.copy2(os.path.join(out, 'labels', s + '.txt'), os.path.join(rchk, 'labels', s + '.txt'))
        ck = checks[s]
        rrows.append(dict(byst[s], code=ck[0][1]))
        rst[s] = {'status': 'pending', 'note': ' | '.join(n for _, _, n in ck)}
    write_csv(os.path.join(rchk, 'manifest.csv'), fo, rrows)
    dump_state(os.path.join(rchk, 'review_state.json'), rst)
    save_yaml(first, rchk, names, recheck_of=out, note='code = 확인 종류, 메모 = 위치(창 px)·질문. 고친 뒤 merge_review_parts.py --apply-recheck.')
    # 요약
    cnt = collections.Counter((r['part'], r['status']) for _, r in rows_all)
    print(f'{out}: ' + ', '.join(f'part{p} {s} {n}' for (p, s), n in sorted(cnt.items())))
    fin_cls = collections.Counter(NAMES5[c] for s, insts in kept.items() if byst[s]['status'] == 'ok' for c, _ in insts)
    print('  ok 창 최종 인스턴스:', dict(fin_cls))
    print('  변경:', dict(collections.Counter((d['action'], d['cls_from'], d['cls_to']) for d in changes)))
    if dup_rows:
        print(f'  같은 창 합치기: {len(dup_rows)} 창을 남길 창에 모음 (라벨 더함 {sum(d["n_added"] for d in dup_rows)}, '
              f'클래스 충돌 {sum(d["n_conflict"] for d in dup_rows)}) → {out}/dup_windows.csv')
    ok_keys = {win_key(r): s for s, r in byst.items() if r['status'] == 'ok' and r.get('frame')}
    other = [(r['stem'], ok_keys[win_key(r)]) for r in [r for _, r in rows_all if r['status'] != 'ok'] + [r for _, r, _ in hold_rows]
             if r.get('frame') and win_key(r) in ok_keys]
    if other:
        print(f'알림: ok 창과 같은 창(frame, x, y, w, h)이 reject·HOLD 에도 {len(other)} 개 있다 — 합치지 않았다. '
              f'make_window_patches.py --hold 에 그대로 주면 그 ok 창의 패치도 버려진다 (예: {other[0][0]} ↔ {other[0][1]})')
    print(f'{hold}: {len(hold_rows)} 창 (' + ', '.join(f'{k} {v}' for k, v in sorted(collections.Counter(
        (r['part'], (e or {}).get('status', '없음')) for _, r, e in hold_rows).items())) + ')')
    print(f'{rchk}: {len(checks)} 창, ' + str(dict(collections.Counter(k for v in checks.values() for _, k, _ in v))))
    if no_raw:
        print(f'경고: 원본 프레임을 못 읽은 창 {len(no_raw)}개 — 패턴 밖 삭제와 chk_edge 를 건너뜀 (예: {no_raw[0]})')


def apply_recheck(a):
    rchk, out = (os.path.abspath(os.path.expanduser(p)) for p in (a.apply_recheck, a.out))
    rs = json.load(open(os.path.join(rchk, 'review_state.json'), encoding='utf-8'))
    st = json.load(open(os.path.join(out, 'review_state.json'), encoding='utf-8'))
    fields, rows = read_csv(os.path.join(out, 'manifest.csv'))
    n = 0
    rd = os.path.join(rchk, 'labels_reviewed')
    for f in sorted(os.listdir(rd)) if os.path.isdir(rd) else []:
        shutil.copy2(os.path.join(rd, f), os.path.join(out, 'labels', f))
        n += 1
    for r in rows:
        s = r['stem']
        e = rs.get(s)
        if e is None:
            continue
        st.setdefault(s, {}).update({k: v for k, v in e.items() if k in ('status', 'updated', 'note')})
        r['status'] = st[s].get('status', 'pending')
        r['train_exclude'] = int(r['status'] != 'ok')
        insts = read_labels(os.path.join(out, 'labels', s + '.txt'))
        r['n_inst'], r['classes'] = len(insts), classes_of(insts)
    write_csv(os.path.join(out, 'manifest.csv'), fields, rows)
    dump_state(os.path.join(out, 'review_state.json'), st)
    left = sum(1 for e in rs.values() if e.get('status', 'pending') == 'pending')
    print(f'{out}: 라벨 {n} 파일 반영, 재확인 창 {len(rs)} 중 아직 보류 {left} (train_exclude=1)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('parts_dir', nargs='?')
    ap.add_argument('--parts', nargs='+', default=['part1', 'part2', 'part3'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--hold')
    ap.add_argument('--recheck')
    ap.add_argument('--apply-recheck')
    ap.add_argument('--raw', help='원본 프레임 폴더 (manifest frame.png). 주면 패턴 밖 라벨을 지우고 경계선 재확인 후보(chk_edge)를 고른다')
    ap.add_argument('--margin', type=float, default=1.5, help='다시 그리지 않은 waterstain·streak 에 더할 여유 (창 px)')
    ap.add_argument('--elong', type=float, default=3.0)
    ap.add_argument('--thick', type=float, default=18.0)
    ap.add_argument('--big', type=float, default=60.0)
    ap.add_argument('--min-area', type=float, default=0.0)
    ap.add_argument('--ws-min', type=float, default=20.0, help='waterstain 무늬 판정 하한 (긴변, 원본 px). 미만은 spot 으로 보고 수치 규칙 적용. 0 이면 끔')
    ap.add_argument('--w-thresh', type=float, default=0.1)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    if a.raw:
        a.raw = os.path.abspath(os.path.expanduser(a.raw))
    if a.apply_recheck:
        return apply_recheck(a)
    if not (a.parts_dir and a.hold and a.recheck):
        ap.error('PARTS_DIR, --hold, --recheck 가 필요하다')
    merge(a)


if __name__ == '__main__':
    main()
