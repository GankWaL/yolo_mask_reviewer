#!/usr/bin/env python3
"""모델 자동 라벨(autolabel_defect_windows.py 의 dets.csv) ↔ field_collect 기존 분류(labels.csv) 일치도 비교 (2026-12-12).

기존 라벨은 검수 전 자동 라벨(에이전트 판독 유형 + 규칙으로 단 5클래스, 모양은 모델 마스크·상자)이다. 그래서 여기 수치는 "정답 대비 정확도"가
아니라 **두 자동 분류의 일치도**다. 기존 라벨에 누락(물방울·점이 많은 창, 나란한 선)이 있어 "추가 검출"을 전부 과검으로 읽으면 안 되고,
로봇 라벨의 모양·존재가 p23 에 기대어 있어(shape_src p23·src p23_extra) p23 과 닮은 모델일수록 일치도가 높게 나올 수 있다.

  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" ~/jhw/claude-harness/bin/lim.sh -m 8 -- \\
  python scripts/compare_autolabel_collect.py --collect FC --dets fmix=OUT_A/dets.csv raw10=OUT_B/dets.csv p23=OUT_C/dets.csv \\
      --out CMP [--conf 0.3] [--conf-sweep 0.1 0.2 0.3 0.5] [--conf-keep 0.1] [--flags collect_overlap.csv] [--n-examples 12]

입력
  --collect   field_collect 폴더 (windows.csv · labels.csv · held_units.csv · <folder>/{images,labels}). 읽기만 한다.
  --dets      이름=autolabel 출력의 dets.csv (여럿이면 모델별 열로 나란히). 같은 폴더의 frames.csv(처리한 프레임)·windows_used.csv 를 함께 읽는다.
              모델끼리 처리한 프레임이 다르면 **모두가 처리한 프레임만** 비교한다 (--limit 실행끼리도 같은 수면 같은 프레임).
              4클래스 모델(not_defect 없음)도 된다 — not_defect 열이 비고, 과검 판정은 "검출 없음" 만으로 한다.
  --flags     겹침 목록 (wf2 collect_overlap.csv: frame_key, 겹침 단위, 겹친 곳). 같은 날(windows.csv split_unit_lock = train_nd)은
              windows.csv 에서 읽으므로 이 파일 없이도 나온다. 없으면 7절은 same_day / 그 밖 두 구간만 내고 summary.md 에 그렇게 적는다.

짝짓기 (프레임 px)
  FC 라벨 = labels/<stem>.txt 의 line 번째 폴리곤(창 정규화) → X = x + nx·w, Y = y + ny·h 로 원본 프레임 px 에 칠한 마스크.
  모델 검출 = dets.csv 의 mask (프레임 px 상자 크기). 같은 자리 = 마스크 IoU ≥ 0.1 또는 교집합 ÷ 작은 쪽 넓이 ≥ 0.5 (autolabel 합치기와 같은 규칙).
  라벨 하나에 검출 여럿 → conf 가 가장 높은 것이 대표 (n_det·det_list 에 전부). 검출 하나가 라벨 여럿에 걸리면 det_n_labels 에 그 수.
  임계 t 에서: 잡힘 = 짝 검출 중 conf ≥ t 가 있음 (클래스 무관). 모델 클래스 = 그 중 최고 conf 의 클래스.
             결함이냐 과검이냐 = conf ≥ t 짝 중 결함 클래스가 하나라도 있으면 "결함", not_defect 만 있으면 "not_defect 만", 없으면 "검출 없음".
             일치 = defect ↔ 결함, over ↔ not_defect 만 또는 검출 없음 (unsure·판독 없음은 표에만, 일치율에서 뺀다).
  판정을 섞지 않는다: over 줄은 잡힘이 원래 낮고(일치 = 대개 검출 없음) 큰 라벨·상자 꼴·type_conf high 에 몰려 있어, 판정을 합친 비율은
             구간의 over 몫을 보여 준다. 그래서 1절 구간표는 "defect 잡힘" 열을 함께 내고, 3·7·8절은 defect→결함 · over→nd·없음 을 따로 낸다
             (3절의 합친 일치율은 마지막 열). 7절은 구간마다 장비(robot / fixed)별로 나눠 적고, 클래스 일치·κ 는 판정 defect 인 잡힌 줄만 센다.
  상자 꼴(over) 라벨의 잡힘만 짝짓기 문턱에 민감하다 (모델 not_defect 는 띠 모양). 그 밖 라벨은 문턱을 바꿔도 거의 그대로다 (2026-12-12 검증).
  판단 제외: held_units.csv 중 frame_has_window = 1 인 단위의 상자(bx, by, bw, bh)와 같은 규칙으로 걸리는 검출은 추가 검출로 세지 않는다.
  추가 검출 = 어느 라벨과도 안 걸리고 판단 제외도 아닌 검출. extra_windows(--all-instances 새 창) 검출은 따로 센다.
  창 단위: 검출은 대표 창(folder·stem) + 마스크의 절반 이상이 들어간 창에 속한다. FC 창 "있음" = 판정 defect 인 결함 라벨이 있음,
             "없음" = not_defect 아닌 라벨이 없음. 결함 라벨이 unsure·판독 없음뿐인 창은 2×2·κ 에서 빼고 따로 센다.
  모든 모델이 처리한 공통 프레임이 없으면 멈춘다 (예: --limit 60 실행과 다른 프레임 집합 실행을 함께 넣음).

출력 OUT/
  matches_<모델>.csv  FC 라벨 1줄당 (짝·대표 검출·겹침 표시). size_win = 창 그림(0.714 배) px² 넓이.
  extras_<모델>.csv   라벨과 안 걸린 검출 (conf ≥ --conf-keep, held = 판단 제외 여부, new_window = extra_windows).
  summary.md / summary.json  1 잡힘 비율 · 2 클래스 일치(5×5 전체·판정별, κ) · 3 결함/과검 · 4 유형별 반응 · 5 추가 검출 · 6 창 단위 2×2 ·
      7 겹침별 · 8 conf-sweep · 검산 (verdict 빈 값 = "판독 없음", 검출이 없으면 "검출 없음")
  fig/confusion_<모델>.png · fig/type_result_<모델>.png · fig/examples_<모델>_<범주>.png (일치 / 클래스 다름 / 미검 / 추가 검출,
      FC 라벨 = 초록, 모델 검출 = 주황 외곽선, 칸 제목의 라벨·검출은 굵게. 미검 칸은 라벨에 닿았지만 규칙 미달인 검출을 제목에 적는다.
      표본은 키의 md5 순 — 같은 입력이면 같은 그림).
"""
import argparse
import base64
import collections
import csv
import hashlib
import json
import math
import os
import sys

import cv2
import numpy as np

csv.field_size_limit(2 ** 31 - 1)   # dets.csv mask 는 큰 not_defect 면 수십만 글자

CLS5 = ['spot', 'waterstain', 'scratch', 'streak', 'not_defect']
ND = 'not_defect'
MISS = '미검'
MATCH_IOU, MATCH_CONTAIN = 0.1, 0.5
SIZE_BINS = [(0, 30, '<30'), (30, 100, '30\\~100'), (100, 300, '100\\~300'), (300, 1000, '300\\~1k'),
             (1000, 3000, '1k\\~3k'), (3000, math.inf, '≥3k')]
NOV = '판독 없음'                                            # verdict·type 빈 값 (같은 43줄)
VERDICTS = ['defect', 'over', 'unsure', NOV]
RES3 = ['결함', 'not_defect 만', '검출 없음']
FLAG_NAMES = {'same_day': '학습과 같은 날 (train_nd 구간)', 'same_product': '학습과 같은 제품 (field_nd_review object_id)',
              'fixedold_frame': 'fixedold 평가셋과 같은 프레임'}
SURFACE, TEXT, TEXT2 = '#191919', '#efefef', '#9c9c9c'      # defect_feature_cluster.py 와 같은 어두운 면
GREEN, ORANGE = (80, 220, 100), (255, 150, 40)              # 예시 그림 외곽선 (RGB)


# ---------------------------------------------------------------- 읽기
def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def write_text(path, text):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write(text)
    os.replace(tmp, path)


def mb_decode(s, w, h):     # make_field_review_windows.mb_decode 와 같음
    return np.unpackbits(np.frombuffer(base64.b64decode(s), np.uint8))[:w * h].reshape(h, w).astype(bool)


def parse_named(s):
    if '=' not in s:
        raise SystemExit(f'--dets 는 이름=경로 형식: {s}')
    n, p = s.split('=', 1)
    return n, p


def poly_mask(pts):
    """프레임 px 폴리곤 → 상자 로컬 마스크 dict (x0, y0, x1, y1 끝 제외, m, area). 아주 작아도 외곽선을 그려 0 화소가 안 되게 한다."""
    x0, y0 = int(np.floor(pts[:, 0].min())), int(np.floor(pts[:, 1].min()))
    x1, y1 = int(np.ceil(pts[:, 0].max())) + 1, int(np.ceil(pts[:, 1].max())) + 1
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    p = np.round((pts - [x0, y0]) * 16).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(m, [p], 1, lineType=cv2.LINE_8, shift=4)
    cv2.polylines(m, [p], True, 1, lineType=cv2.LINE_8, shift=4)
    return dict(x0=x0, y0=y0, x1=x1, y1=y1, m=m.astype(bool), area=int(m.sum()))


def rect_mask(x, y, w, h):
    return dict(x0=x, y0=y, x1=x + w, y1=y + h, m=np.ones((h, w), bool), area=w * h)


def overlap(a, b):
    """(마스크 IoU, 교집합 ÷ 작은 쪽) — autolabel_defect_windows.overlap 과 같은 식."""
    ix0, iy0 = max(a['x0'], b['x0']), max(a['y0'], b['y0'])
    ix1, iy1 = min(a['x1'], b['x1']), min(a['y1'], b['y1'])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0, 0.0
    inter = int(np.count_nonzero(a['m'][iy0 - a['y0']:iy1 - a['y0'], ix0 - a['x0']:ix1 - a['x0']]
                                 & b['m'][iy0 - b['y0']:iy1 - b['y0'], ix0 - b['x0']:ix1 - b['x0']]))
    if not inter:
        return 0.0, 0.0
    return inter / (a['area'] + b['area'] - inter), inter / min(a['area'], b['area'])


def frac_in_rect(d, x, y, w, h):
    """검출 마스크 중 사각형(프레임 px) 안에 든 몫."""
    ix0, iy0, ix1, iy1 = max(d['x0'], x), max(d['y0'], y), min(d['x1'], x + w), min(d['y1'], y + h)
    if ix1 <= ix0 or iy1 <= iy0 or not d['area']:
        return 0.0
    return np.count_nonzero(d['m'][iy0 - d['y0']:iy1 - d['y0'], ix0 - d['x0']:ix1 - d['x0']]) / d['area']


def same_place(a, b):
    iou, cont = overlap(a, b)
    return (iou >= MATCH_IOU or cont >= MATCH_CONTAIN), iou, cont


def size_bin(a):
    for lo, hi, name in SIZE_BINS:
        if lo <= a < hi:
            return name
    return SIZE_BINS[-1][2]


# ---------------------------------------------------------------- field_collect
def load_collect(fc, flags_path):
    wins = {(r['folder'], r['stem']): r for r in read_csv(os.path.join(fc, 'windows.csv'))}
    for r in wins.values():
        for k in ('x', 'y', 'w', 'h', 'width', 'height'):
            r[k] = int(r[k])
    labels = read_csv(os.path.join(fc, 'labels.csv'))
    held = [r for r in read_csv(os.path.join(fc, 'held_units.csv')) if r['frame_has_window'] == '1']
    # 겹침 표시 (프레임 단위)
    fflags = collections.defaultdict(set)
    for r in wins.values():
        if r.get('split_unit_lock') == 'train_nd':
            fflags[r['frame_key']].add('same_day')
    if flags_path:
        for r in read_csv(flags_path):
            unit, where = r.get('겹침 단위', ''), r.get('겹친 곳', '')
            if unit.startswith('제품(object_id)'):
                fflags[r['frame_key']].add('same_product')
            elif unit.startswith('프레임') and r.get('그쪽 split') == 'test' and 'fixedold' in where:
                fflags[r['frame_key']].add('fixedold_frame')
    # shape_src 상위 8개 (전체 labels 기준 — 실행 범위와 무관하게 같은 구간)
    top_shape = [k for k, _ in collections.Counter(r['shape_src'] for r in labels).most_common(8)]
    return wins, labels, held, fflags, top_shape


def label_geometry(fc, wins, labels):
    """라벨 줄 → 프레임 px 마스크, 창 정규화 폴리곤, 창 그림 px² 넓이. 라벨 파일은 창마다 한 번 읽는다."""
    cache = {}
    out = []
    for r in labels:
        key = (r['folder'], r['stem'])
        if key not in cache:
            p = os.path.join(fc, r['folder'], 'labels', r['stem'] + '.txt')
            with open(p, encoding='utf-8') as f:
                cache[key] = [ln.split() for ln in f if ln.strip()]
        toks = cache[key][int(r['line']) - 1]
        if int(toks[0]) != int(r['cls_id']):
            raise SystemExit(f'라벨 줄 클래스가 labels.csv 와 다름: {key} line {r["line"]}')
        norm = np.array(toks[1:], float).reshape(-1, 2)
        w = wins[key]
        pts = norm * [w['w'], w['h']] + [w['x'], w['y']]
        g = poly_mask(pts)
        pw = norm * [w['width'], w['height']]
        g['norm'] = norm
        g['area_win'] = 0.5 * abs(float(np.dot(pw[:, 0], np.roll(pw[:, 1], 1)) - np.dot(pw[:, 1], np.roll(pw[:, 0], 1))))
        out.append(g)
    return out


# ---------------------------------------------------------------- 모델 출력
def load_run(path):
    d = os.path.dirname(os.path.abspath(path))
    frames = {r['frame'] for r in read_csv(os.path.join(d, 'frames.csv'))}     # autolabel frames.csv 의 프레임 키 열은 frame
    used = read_csv(os.path.join(d, 'windows_used.csv'))
    dets = []
    for r in read_csv(path):
        if r['frame_key'] not in frames:
            continue
        x, y, w, h = (int(r[k]) for k in ('x', 'y', 'w', 'h'))
        m = mb_decode(r['mask'], w, h)
        dets.append(dict(row=r, frame_key=r['frame_key'], folder=r['folder'], stem=r['stem'], det_id=int(r['det_id']),
                         cls=r['cls_name'], conf=float(r['conf']), kind=r['kind'],
                         x0=x, y0=y, x1=x + w, y1=y + h, m=m, area=int(m.sum())))
    return dict(dir=d, frames=frames, used=used, dets=dets)


def pair_model(run, frames, wins_by_frame, labs, held_by_frame, extra_wins):
    """프레임마다 라벨 × 검출 짝짓기. 결과: lab_pairs[i] = [(det, iou, cont)], det 에 labs(걸린 라벨 번호)·held·wins(속한 창)."""
    by_frame = collections.defaultdict(list)
    for d in run['dets']:
        if d['frame_key'] in frames:
            by_frame[d['frame_key']].append(d)
    lab_by_frame = collections.defaultdict(list)
    for i, L in enumerate(labs):
        lab_by_frame[L['frame_key']].append(i)
    lab_pairs = [[] for _ in labs]
    for fk, ds in by_frame.items():
        hr = [rect_mask(*h) for h in held_by_frame.get(fk, [])]
        wl = wins_by_frame.get(fk, []) + extra_wins.get(fk, [])
        for d in ds:
            d['labs'] = []
            d['held'] = any(same_place(d, h)[0] for h in hr)
            d['wins'] = {(d['folder'], d['stem'])}
            for w in wl:
                if frac_in_rect(d, w['x'], w['y'], w['w'], w['h']) >= 0.5:
                    d['wins'].add((w['folder'], w['stem']))
            for i in lab_by_frame.get(fk, []):
                ok, iou, cont = same_place(labs[i]['g'], d)
                if ok:
                    lab_pairs[i].append((d, iou, cont))
                    d['labs'].append(i)
    for ps in lab_pairs:
        ps.sort(key=lambda p: -p[0]['conf'])
    dets = [d for fk in sorted(frames) for d in by_frame.get(fk, [])]      # 정렬해서 돈다 (set 순서는 실행마다 달라 summary.json 이 흔들린다)
    return lab_pairs, dets


def result_at(pairs, t):
    """임계 t 에서 (잡힘, 대표 클래스 또는 미검, 결함/과검 결과)."""
    P = [p for p in pairs if p[0]['conf'] >= t]
    if not P:
        return False, MISS, '검출 없음'
    rep = P[0][0]['cls']
    res3 = '결함' if any(p[0]['cls'] != ND for p in P) else 'not_defect 만'
    return True, rep, res3


# ---------------------------------------------------------------- 수치
def kappa(pairs, cats):
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = collections.Counter(a for a, _ in pairs), collections.Counter(b for _, b in pairs)
    pe = sum(ca[c] * cb[c] for c in cats) / n / n
    return None if pe >= 1 else (po - pe) / (1 - pe)


def pct(a, b):
    return None if not b else 100.0 * a / b


def fmt_pct(v, nd=1):
    return '—' if v is None else f'{v:.{nd}f}%'


def fmt_k(v):
    return '—' if v is None else f'{v:.3f}'


def vname(L):
    return L['verdict'] or NOV


def verdict_split(items):
    """[(L, result_at)] → defect → 결함 / over → nd 만·검출 없음 / unsure 잡힘 수 (합친 일치율은 over 몫에 끌려가므로 따로 낸다)."""
    o = dict(d_hit=0, d_n=0, o_ok=0, o_none=0, o_n=0, u_caught=0, u_n=0)
    for L, (c, _, r3) in items:
        v = vname(L)
        if v == 'defect':
            o['d_n'] += 1
            o['d_hit'] += r3 == '결함'
        elif v == 'over':
            o['o_n'] += 1
            o['o_ok'] += r3 != '결함'
            o['o_none'] += r3 == '검출 없음'
        elif v == 'unsure':
            o['u_n'] += 1
            o['u_caught'] += c
    return o


def label_groups(L, top_shape):
    """잡힘 비율을 나눌 구간들: (표 이름, 값) 목록."""
    v = vname(L)
    out = [('전체', '전체'), ('판정 × 장비', f'{v} · {L["kind"]}'), ('유형', L['type'] or NOV),
           ('FC 클래스', L['cls_name']), ('폴더', L['folder']),
           ('shape_src', L['shape_src'] if L['shape_src'] in top_shape else '그 밖'),
           ('크기 (창 그림 px²)', size_bin(L['g']['area_win'])), ('type_conf', L['type_conf'] or '(없음)')]
    if L['subtype'] == 'droplet':
        out.append(('유형', 'droplet (물방울, 위 유형과 겹침)'))
    return out


def model_stats(labs, pairs, dets, wins_sel, t, cls_names, top_shape, full=True):
    """한 모델·한 임계의 수치 dict."""
    S = {}
    res = [result_at(p, t) for p in pairs]
    # 1. 잡힘
    # 구간마다 판정별로도 센다 — over 는 잡힘이 원래 낮고 큰 라벨·상자 꼴·type_conf high 에 몰려 있어 합친 비율은 over 몫을 보여 준다
    grp = collections.defaultdict(lambda: [0, 0, collections.Counter(), collections.Counter()])
    grp[('전체', '전체')]       # 라벨 0 줄이어도 키가 있게
    for L, (c, _, _) in zip(labs, res):
        for g, v in label_groups(L, top_shape):
            G = grp[(g, v)]
            G[0] += c
            G[1] += 1
            G[2][vname(L)] += c
            G[3][vname(L)] += 1
    S['caught'] = {f'{g}|{v}': {'n': n, 'caught': k, 'by_verdict': {x: {'n': vn[x], 'caught': vc[x]} for x in VERDICTS if vn[x]}}
                   for (g, v), (k, n, vc, vn) in grp.items()}
    # 3. 결함 / 과검
    vt = collections.Counter()
    for L, (_, _, r3) in zip(labs, res):
        vt[(vname(L), r3)] += 1
    agree = vt[('defect', '결함')] + vt[('over', 'not_defect 만')] + vt[('over', '검출 없음')]
    nd_o = sum(vt[(v, r)] for v in ('defect', 'over') for r in RES3)
    S['verdict_table'] = {f'{v}|{r}': vt[(v, r)] for v in VERDICTS for r in RES3}
    S['verdict_agree'] = {'agree': agree, 'n': nd_o,
                          'defect_hit': vt[('defect', '결함')], 'n_defect': sum(vt[('defect', r)] for r in RES3),
                          'over_ok': vt[('over', 'not_defect 만')] + vt[('over', '검출 없음')], 'over_none': vt[('over', '검출 없음')],
                          'n_over': sum(vt[('over', r)] for r in RES3)}
    # 5. 추가 검출 (결함 클래스, 판단 제외 아님, conf ≥ t)
    ex = [d for d in dets if d['conf'] >= t and not d['labs'] and not d['held']]
    exd = [d for d in ex if d['cls'] != ND]
    exd_old = [d for d in exd if d['folder'] != 'extra_windows']
    n_win = sum(1 for w in wins_sel if w['folder'] != 'extra_windows')
    S['extras'] = {'n_defect': len(exd_old), 'n_windows': n_win,
                   'per_window': (len(exd_old) / n_win) if n_win else None,
                   'n_nd': sum(1 for d in ex if d['cls'] == ND and d['folder'] != 'extra_windows'),
                   'by_cls': dict(sorted(collections.Counter(d['cls'] for d in exd_old).items())),
                   'by_kind': dict(sorted(collections.Counter(d['kind'] for d in exd_old).items())),
                   'new_window_defect': sum(1 for d in exd if d['folder'] == 'extra_windows'),
                   'new_window_all': sum(1 for d in dets if d['conf'] >= t and d['folder'] == 'extra_windows'),
                   'held_excluded': sum(1 for d in dets if d['conf'] >= t and not d['labs'] and d['held'])}
    # 창 단위 (5 의 t9_clean, 6)
    win_def = collections.Counter()
    for d in dets:
        if d['conf'] >= t and d['cls'] != ND and not d['held']:
            for k in d['wins']:
                win_def[k] += 1
    t9 = [w for w in wins_sel if w['folder'] == 't9_clean']
    S['extras']['t9_windows'] = len(t9)
    S['extras']['t9_with_defect'] = sum(1 for w in t9 if win_def[(w['folder'], w['stem'])])
    if not full:
        return S, res
    # 2. 클래스 일치
    cats = list(dict.fromkeys(CLS5 + cls_names))
    by_v = collections.defaultdict(list)
    for L, (c, rc, _) in zip(labs, res):
        if c:
            by_v['전체'].append((L['cls_name'], rc))
            by_v[vname(L)].append((L['cls_name'], rc))
    conf_all = collections.Counter(by_v.get('전체', []))     # get: 잡힌 줄이 0 이면 '전체' 키를 만들지 않는다 (2절 칸은 —)
    S['cls_matrix'] = {f'{a}|{b}': conf_all[(a, b)] for a in CLS5 for b in cats}
    S['cls_matrix_by_verdict'] = {}
    for v in VERDICTS:
        cv = collections.Counter(by_v.get(v, []))
        S['cls_matrix_by_verdict'][v] = {f'{a}|{b}': cv[(a, b)] for a in CLS5 for b in cats}
    S['cls_agree'] = {v: {'n': len(p), 'agree': sum(a == b for a, b in p), 'kappa': kappa(p, cats)} for v, p in by_v.items()}
    # 4. 유형별 반응
    tr = collections.defaultdict(collections.Counter)
    fcd = collections.defaultdict(collections.Counter)
    tagree = collections.defaultdict(lambda: [0, 0])
    for L, (c, rc, _) in zip(labs, res):
        keys = [L['type'] or NOV] + (['droplet'] if L['subtype'] == 'droplet' else [])
        for k in keys:
            tr[k][rc] += 1
            fcd[k][L['cls_name']] += 1
            if c:
                tagree[k][0] += rc == L['cls_name']
                tagree[k][1] += 1
    S['type_result'] = {k: dict(v) for k, v in tr.items()}
    S['type_fc'] = {k: dict(v) for k, v in fcd.items()}
    S['type_agree'] = {k: {'agree': a, 'n': n} for k, (a, n) in tagree.items()}
    # 6. 창 2×2
    # FC 창 = D(판정 defect 인 결함 라벨 있음) / U(결함 라벨이 unsure·판독 없음 뿐) / 0(결함 라벨 없음). 2×2·κ 는 D·0 창만, U 는 따로.
    fc_state = {}
    for L in labs:
        if L['cls_name'] != ND:
            k = (L['folder'], L['stem'])
            fc_state[k] = 'D' if vname(L) == 'defect' or fc_state.get(k) == 'D' else 'U'
    w22 = {}
    for scope in ('전체', 'robot', 'fixed'):
        ws = [w for w in wins_sel if w['folder'] != 'extra_windows' and scope in ('전체', w['kind'])]
        st = [(fc_state.get((w['folder'], w['stem']), '0'), bool(win_def[(w['folder'], w['stem'])])) for w in ws]
        pr = [(a == 'D', b) for a, b in st if a != 'U']
        c4 = collections.Counter(pr)
        w22[scope] = {'fc1_m1': c4[(True, True)], 'fc1_m0': c4[(True, False)], 'fc0_m1': c4[(False, True)],
                      'fc0_m0': c4[(False, False)], 'n': len(pr), 'agree': sum(a == b for a, b in pr),
                      'kappa': kappa(pr, [True, False]),
                      'n_windows': len(ws), 'unsure_only': sum(1 for a, _ in st if a == 'U'),
                      'unsure_only_m1': sum(1 for a, b in st if a == 'U' and b)}
    S['window_2x2'] = w22
    # 7. 겹침별
    ov = collections.defaultdict(list)
    for L, r in zip(labs, res):
        fl = L['flags']
        for f in fl:
            ov[f].append((L, r))
        if fl:
            ov['any'].append((L, r))
        else:
            ov['none'].append((L, r))
    # 구간 × 장비 (구간마다 장비 구성이 달라 섞으면 장비 차이가 구간 차이로 보인다).
    # 클래스 일치·κ 는 판정 defect 인 잡힌 줄만 — over 줄은 nd→nd 로 거의 일치해 over 몫이 큰 구간의 값을 끌어올린다.
    S['overlap'] = {}
    for g, items in ov.items():
        for kind in ('robot', 'fixed'):
            it = [(L, r) for L, r in items if L['kind'] == kind]
            if not it:
                continue
            cp = [(L['cls_name'], r[1]) for L, r in it if r[0] and vname(L) == 'defect']
            S['overlap'][f'{g}|{kind}'] = {'n': len(it), 'caught': sum(r[0] for _, r in it), 'cls_defect_n': len(cp),
                                           'cls_defect_agree': sum(a == b for a, b in cp), 'kappa_defect': kappa(cp, cats),
                                           'nov_n': sum(1 for L, _ in it if vname(L) == NOV), **verdict_split(it)}
    return S, res


# ---------------------------------------------------------------- 그림
def setup_plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    fams = {f.name for f in fm.fontManager.ttflist}
    font = next((f for f in ['Noto Sans CJK KR', 'Noto Sans CJK JP', 'NanumGothic', 'Noto Serif CJK KR'] if f in fams), 'DejaVu Sans')
    plt.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'axes.unicode_minus': False, 'text.color': TEXT,
                         'axes.labelcolor': TEXT2, 'xtick.color': TEXT2, 'ytick.color': TEXT2, 'axes.edgecolor': '#383838',
                         'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE})
    return plt


def seq_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('seq_dark', ['#222a33', '#1f5f9e', '#338ced', '#9cc9f7'])   # 한 색상, 어두움 → 밝음


def heatmap(plt, M, counts, rows, cols, title, path, xlabel, ylabel):
    """M = 줄 비율(0\\~1), counts = 칸 수. 칸에 비율%와 수."""
    fig, ax = plt.subplots(figsize=(1.1 * len(cols) + 3.2, 0.42 * len(rows) + 2.2))
    ax.imshow(M, cmap=seq_cmap(), vmin=0, vmax=1, aspect='auto')
    for i in range(len(rows)):
        for j in range(len(cols)):
            if counts[i][j]:
                ax.text(j, i, f'{100 * M[i][j]:.0f}%\n{counts[i][j]}', ha='center', va='center', fontsize=8,
                        color='#111111' if M[i][j] > 0.6 else TEXT)
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha='right')
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    tmp = path + '.tmp.png'
    fig.savefig(tmp, dpi=110)
    plt.close(fig)
    os.replace(tmp, path)


def det_contours_win(d, w):
    """프레임 px 검출 마스크 → 창 그림 px 외곽선 목록."""
    cs, _ = cv2.findContours(d['m'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    sx, sy = w['width'] / w['w'], w['height'] / w['h']
    return [((c.reshape(-1, 2) + [d['x0'], d['y0']] - [w['x'], w['y']]) + 0.5) * [sx, sy] - 0.5 for c in cs]


def example_cell(img, focus, labels_win, dets_win, cell=256):
    """창 그림의 focus(창 px x0,y0,x1,y1) 둘레를 잘라 확대하고 라벨(초록)·검출(주황) 외곽선을 그린다.
    labels_win·dets_win = [(외곽선 점, 대상인가)] — 대상(칸 제목이 가리키는 라벨·검출)은 굵게, 이웃은 가늘게."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = focus
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) / 2 + 24
    half = max(half, 48)
    a0, b0 = int(max(0, cx - half)), int(max(0, cy - half))
    a1, b1 = int(min(W, cx + half)), int(min(H, cy + half))
    crop = img[b0:b1, a0:a1]
    k = cell / max(crop.shape[:2])
    big = cv2.resize(crop, (max(1, int(crop.shape[1] * k)), max(1, int(crop.shape[0] * k))), interpolation=cv2.INTER_LINEAR)
    big = cv2.cvtColor(big, cv2.COLOR_GRAY2RGB)
    for pts, main in labels_win:
        p = np.round((pts - [a0, b0]) * k).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(big, [p], True, GREEN, 3 if main else 1, cv2.LINE_AA)
    for pts, main in dets_win:
        p = np.round((pts - [a0, b0]) * k).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(big, [p], True, ORANGE, 2 if main else 1, cv2.LINE_AA)
    return big


def md5key(*a):
    return hashlib.md5('|'.join(map(str, a)).encode()).hexdigest()


def examples(plt, name, run, labs, pairs, res, dets, wins, fc, t, n, figdir):
    """범주별 예시 그림 4장."""
    cats = {'match': [], 'clsdiff': [], 'miss': [], 'extra': []}
    for i, (L, (c, rc, _)) in enumerate(zip(labs, res)):
        k = md5key(name, L['folder'], L['stem'], L['line'])
        if not c:
            cats['miss'].append((k, 'lab', i))
        elif rc == L['cls_name']:
            cats['match'].append((k, 'lab', i))
        else:
            cats['clsdiff'].append((k, 'lab', i))
    for d in dets:
        if d['conf'] >= t and not d['labs'] and not d['held'] and d['cls'] != ND:
            cats['extra'].append((md5key(name, d['frame_key'], d['det_id']), 'det', d))
    title = {'match': '일치 (같은 자리 · 같은 클래스)', 'clsdiff': '클래스 다름', 'miss': f'미검 (conf ≥ {t} 짝 없음)',
             'extra': f'추가 검출 (라벨 없는 자리의 결함 검출, conf ≥ {t})'}
    labs_by_win = collections.defaultdict(list)
    for j, L in enumerate(labs):
        labs_by_win[(L['folder'], L['stem'])].append(j)
    dets_by_frame = collections.defaultdict(list)
    for d in dets:
        if d['conf'] >= t:
            dets_by_frame[d['frame_key']].append(d)
    out = {}
    for cat, items in cats.items():
        items.sort(key=lambda x: x[0])
        items = items[:n]
        out[cat] = []
        if not items:
            continue
        cols = 4
        rows = (len(items) + cols - 1) // cols
        cell_in, title_in, top_in = 3.0, 0.72, 0.55      # 칸 그림 · 칸 제목 띠(4줄까지) · 맨 위 제목 (인치)
        H = rows * (cell_in + title_in) + top_in
        fig, axs = plt.subplots(rows, cols, figsize=(cols * 3.1, H), squeeze=False)
        fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01 * 10 / H, top=1 - (top_in + title_in) / H,
                            wspace=0.06, hspace=title_in / cell_in)
        for ax in axs.ravel():
            ax.axis('off')
        for ax, (_, typ, obj) in zip(axs.ravel(), items):
            main_det = None
            if typ == 'lab':
                L = labs[obj]
                key = (L['folder'], L['stem'])
                w = wins[key]
                pw = L['g']['norm'] * [w['width'], w['height']]
                focus = [pw[:, 0].min(), pw[:, 1].min(), pw[:, 0].max(), pw[:, 1].max()]
                if pairs[obj] and pairs[obj][0][0]['conf'] >= t:
                    main_det = pairs[obj][0][0]
                    for c in det_contours_win(main_det, w):
                        focus = [min(focus[0], c[:, 0].min()), min(focus[1], c[:, 1].min()),
                                 max(focus[2], c[:, 0].max()), max(focus[3], c[:, 1].max())]
                rc = res[obj][1]
                cf = f' {main_det["conf"]:.2f}' if main_det else ''
                txt = (f'{L["type"] or NOV}{"/droplet" if L["subtype"] == "droplet" else ""} · {vname(L)}\n'
                       f'FC {L["cls_name"]} → 모델 {rc}{cf}\n{L["stem"][:34]} #{L["line"]}')
                if not res[obj][0]:
                    # 미검 칸에 그려지는 주황 = 라벨에 닿았지만 같은 자리 규칙 미달인 검출 (또는 짝인데 conf < t)
                    touch = []
                    for dd in dets_by_frame[w['frame_key']]:
                        iou, cont = overlap(L['g'], dd)
                        if iou > 0:
                            touch.append((iou, cont, dd))
                    if touch:
                        iou, cont, dd = max(touch, key=lambda x: x[0])
                        more = f' 외 {len(touch) - 1}' if len(touch) > 1 else ''
                        txt += f'\n닿은 검출 {dd["cls"]} {dd["conf"]:.2f} (IoU {iou:.2f} · 포함 {cont:.2f}, 규칙 미달){more}'
                    elif pairs[obj]:
                        dd = pairs[obj][0][0]
                        txt += f'\n짝은 conf < {t}: {dd["cls"]} {dd["conf"]:.2f}'
                out[cat].append(f'{L["folder"]}/{L["stem"]}#{L["line"]}')
                target_lab = obj
            else:
                d = main_det = obj
                key = (d['folder'], d['stem'])
                w = wins[key]
                cs = det_contours_win(d, w)
                allp = np.concatenate(cs) if cs else np.zeros((1, 2))
                focus = [allp[:, 0].min(), allp[:, 1].min(), allp[:, 0].max(), allp[:, 1].max()]
                txt = f'{d["cls"]} {d["conf"]:.2f} · {d["kind"]}\n{d["stem"][:34]}\ndet {d["det_id"]}'
                out[cat].append(f'{d["frame_key"]}#det{d["det_id"]}')
                target_lab = None
            ip = os.path.join(fc, key[0], 'images', key[1] + '.png')
            if not os.path.exists(ip):
                ip = os.path.join(run['dir'], 'review', key[0], 'images', key[1] + '.png')
            img = cv2.imread(ip, cv2.IMREAD_GRAYSCALE)
            lw = [(labs[j]['g']['norm'] * [w['width'], w['height']], j == target_lab) for j in labs_by_win[key]]
            dw = [(c, dd is main_det) for dd in dets_by_frame[w['frame_key']] for c in det_contours_win(dd, w)]
            ax.imshow(example_cell(img, focus, lw, dw))
            ax.set_title(txt, fontsize=7.5, loc='left', color=TEXT, pad=3)
        fig.suptitle(f'{name} — {title[cat]}  (초록 = FC 라벨, 주황 = 모델 검출 conf ≥ {t}; 굵은 선 = 칸 제목의 라벨·검출)', fontsize=11,
                     y=1 - 0.2 / H)
        p = os.path.join(figdir, f'examples_{name}_{cat}.png')
        fig.savefig(p + '.tmp.png', dpi=100)
        plt.close(fig)
        os.replace(p + '.tmp.png', p)
    return out


# ---------------------------------------------------------------- summary.md
def md_table(head, rows):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    out += ['| ' + ' | '.join(str(c).replace('|', '\\|') for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def caught_cell(c, v=None):
    """잡힘 칸: v 가 주어지면 그 판정 줄만."""
    if v is not None:
        c = c.get('by_verdict', {}).get(v, {'n': 0, 'caught': 0})
    return '—' if not c['n'] else f'{fmt_pct(pct(c["caught"], c["n"]))} ({c["caught"]}/{c["n"]})'


def split_cell(o, with_unsure=False):
    """defect → 결함 · over → nd 만·검출 없음 (· unsure 잡힘)."""
    s = (f'defect→결함 {fmt_pct(pct(o["d_hit"], o["d_n"]), 0)} ({o["d_hit"]}/{o["d_n"]}) · '
         f'over→nd·없음 {fmt_pct(pct(o["o_ok"], o["o_n"]), 0)} ({o["o_ok"]}/{o["o_n"]})')
    if with_unsure:
        s += f' · unsure 잡힘 {o["u_caught"]}/{o["u_n"]}'
    return s


def write_summary(path, names, ST, SW, sweep, t, ctx):
    L = [f'# 모델 자동 라벨 ↔ field_collect 기존 분류 일치도', '',
         f'- field_collect: `{ctx["collect"]}`', f'- 모델: ' + ' · '.join(f'`{n}` = `{ctx["dets"][n]}`' for n in names),
         f'- 비교 범위: 모든 모델이 처리한 프레임 {ctx["n_frames"]} 장 · 창 {ctx["n_windows"]} (t9_clean {ctx["n_t9"]}) · FC 라벨 {ctx["n_labels"]} 줄. 임계 conf ≥ {t}.',
         f'- 겹침 목록 (`--flags`): ' + (f'`{ctx["flags"]}`' if ctx['flags'] else '**없음** — 7절은 같은 날(same_day)만 나누고, 나머지 줄에 같은 제품·fixedold 평가셋 프레임이 섞인다.'),
         '- **기존 라벨은 검수 전 자동 라벨이다** — 정확도가 아니라 두 자동 분류의 일치도다. 기존 라벨에 누락이 있어 추가 검출을 전부 과검으로 읽지 않는다.',
         '  로봇 라벨 모양·존재가 p23 에 기대어 있어 p23 과 닮은 모델일수록 일치도가 높게 나올 수 있다.',
         '- **판정(defect / over / unsure)을 섞어 읽지 않는다.** over 라벨은 잡힘이 원래 낮고(일치 = 검출 없음) 큰 라벨·상자 꼴(shape_src box)·type_conf high 에 몰려 있어,',
         '  판정을 합친 비율은 그 구간의 over 몫을 보여 준다. 그래서 구간 비교는 "defect 잡힘" 열과 "defect→결함 · over→nd·없음" 을 쓴다.',
         f'- 같은 자리 = 프레임 px 마스크 IoU ≥ {MATCH_IOU} 또는 교집합 ÷ 작은 쪽 ≥ {MATCH_CONTAIN}. 상자 꼴(over) 라벨의 잡힘만 이 문턱에 민감하고(모델 nd 는 띠 모양), 그 밖 라벨은 거의 그대로다.',
         '  판단 제외(held 15 단위 자리) 검출 수는 5절.', '']
    # 1
    L += ['## 1. 잡힘 비율 (라벨 자리에 conf ≥ t 검출, 클래스 무관)', '',
          '"defect 잡힘" = 그 구간의 판정 defect 줄 중 잡힌 몫 (구간 비교는 이 열로). "전체 잡힘" 은 판정을 합친 값이라 over 몫이 크면 낮아진다.', '']
    groups = collections.OrderedDict()
    for key in ST[names[0]]['caught']:
        g, v = key.split('|', 1)
        groups.setdefault(g, []).append(v)
    order = {'판정 × 장비': [f'{v} · {k}' for v in VERDICTS for k in ('robot', 'fixed')],
             '크기 (창 그림 px²)': [b[2] for b in SIZE_BINS], 'FC 클래스': CLS5, 'type_conf': ['high', 'mid', 'low', '(없음)']}
    for g, vals in groups.items():
        if g in order:
            vals = [v for v in order[g] if v in vals] + [v for v in vals if v not in order[g]]
        else:
            vals = sorted(vals, key=lambda v: -ST[names[0]]['caught'][f'{g}|{v}']['n'])
        rows = []
        for v in vals:
            c0 = ST[names[0]]['caught'][f'{g}|{v}']
            n = c0['n']
            if g == '판정 × 장비':
                rows.append([v, n] + [caught_cell(ST[m]['caught'][f'{g}|{v}']) for m in names])
                continue
            bv = c0.get('by_verdict', {})
            nv = ' / '.join(str(bv.get(x, {}).get('n', 0)) for x in VERDICTS)
            rows.append([v, n, nv, fmt_pct(pct(bv.get('over', {}).get('n', 0), n), 0)]
                        + [c for m in names for c in (caught_cell(ST[m]['caught'][f'{g}|{v}'], 'defect'),
                                                      caught_cell(ST[m]['caught'][f'{g}|{v}']))])
        if g == '판정 × 장비':
            L += [f'### {g}', '', md_table([g, '줄'] + names, rows), '']
        else:
            L += [f'### {g}', '', md_table([g, '줄', 'defect / over / unsure / 판독 없음', 'over 몫']
                                          + [h for m in names for h in (f'{m}: defect 잡힘', f'{m}: 전체 잡힘')], rows), '']
        if g == 'shape_src':
            L += ['상자 꼴(box*) 라벨은 거의 over 다. 그 잡힘은 짝짓기 문턱에 민감하다 (모델 not_defect 는 경계를 따르는 띠라 상자와 IoU 가 낮다). over 는 3절로 읽는다.', '']
    # 2
    L += ['## 2. 클래스 일치 (잡힌 라벨: FC 클래스 × 모델 대표 클래스)', '']
    rows = []
    for v in ['전체'] + VERDICTS:
        r = [v]
        for m in names:
            a = ST[m]['cls_agree'].get(v)
            r.append('—' if not a or not a['n'] else f'{fmt_pct(pct(a["agree"], a["n"]))} ({a["agree"]}/{a["n"]}) · κ {fmt_k(a["kappa"])}')
        rows.append(r)
    L += [md_table(['판정'] + [f'{m}: 일치율 · κ' for m in names], rows), '',
          'over 줄은 FC 클래스가 전부 not_defect 라 κ 가 의미 없다 (— 이거나 0 근처). 판정별 5×5 는 FC 줄이 하나도 없는 클래스 줄을 뺀다.', '']
    for m in names:
        cols = [c for c in dict.fromkeys(CLS5 + ctx['cls_names'][m])]
        for v in ['전체'] + VERDICTS:
            cm = ST[m]['cls_matrix'] if v == '전체' else ST[m]['cls_matrix_by_verdict'][v]
            rows = [[a] + [cm.get(f'{a}|{b}', 0) for b in cols] + [sum(cm.get(f'{a}|{b}', 0) for b in cols)] for a in CLS5]
            if v != '전체':
                rows = [r for r in rows if r[-1]]
                if not rows:
                    continue
            L += [f'### {m} — 5×5 {v} (줄 = FC, 열 = 모델)', '', md_table(['FC \\ 모델'] + cols + ['합'], rows), '']
    # 3
    L += ['## 3. 결함이냐 과검이냐 (FC 판정 × 모델 결과)', '',
          '일치 = defect ↔ 결함 검출, over ↔ not_defect 만 또는 검출 없음. unsure·판독 없음은 일치율에서 뺀다.',
          '**over 일치는 대부분 "검출 없음" 이다** — 아무것도 안 내는 모델도 over 는 다 맞는다. 그래서 defect·over 를 따로 읽고, 합친 일치율(마지막 열)은 over 몫에 따라 움직인다.', '']
    rows = []
    for m in names:
        a = ST[m]['verdict_agree']
        rows.append([m, f'{fmt_pct(pct(a["defect_hit"], a["n_defect"]))} ({a["defect_hit"]}/{a["n_defect"]})',
                     f'{fmt_pct(pct(a["over_ok"], a["n_over"]))} ({a["over_ok"]}/{a["n_over"]})',
                     f'{a["over_none"]} / {a["over_ok"]}',
                     f'{fmt_pct(pct(a["agree"], a["n"]))} ({a["agree"]}/{a["n"]})'])
    L += [md_table(['모델', 'defect → 결함', 'over → nd 만·검출 없음', '그중 검출 없음', '합친 일치율 (defect+over)'], rows), '']
    for m in names:
        vt = ST[m]['verdict_table']
        rows = []
        for v in VERDICTS:
            n = sum(vt[f'{v}|{r}'] for r in RES3)
            if n:
                rows.append([v, n] + [f'{vt[f"{v}|{r}"]} ({fmt_pct(pct(vt[f"{v}|{r}"], n), 0)})' for r in RES3])
        L += [f'### {m}', '', md_table(['FC 판정', '줄'] + RES3, rows), '']
    # 4
    L += ['## 4. 유형별 모델 반응', '',
          '줄 비율 = 그 유형 라벨 중 모델 대표 클래스(또는 미검)의 몫. "최다" 는 잡힌 줄 중 가장 많은 모델 클래스, "FC 최다" 는 FC 가 그 유형에 준 클래스 중 가장 많은 것,',
          '"클래스 일치" 는 잡힌 줄 중 모델 클래스 = FC 클래스. droplet 줄은 자기 유형 줄에도 들어 있다.', '']
    types = sorted(ST[names[0]]['type_result'], key=lambda k: (k == 'droplet', -sum(ST[names[0]]['type_result'][k].values())))
    rows = []
    for k in types:
        n = sum(ST[names[0]]['type_result'][k].values())
        fcd = ST[names[0]]['type_fc'][k]
        top_fc = max(fcd, key=fcd.get)
        r = [k, n, f'{top_fc} {fmt_pct(pct(fcd[top_fc], n), 0)}']
        for m in names:
            tr = {c: v for c, v in ST[m]['type_result'][k].items() if c != MISS}
            ta = ST[m]['type_agree'].get(k, {'agree': 0, 'n': 0})
            if tr:
                top = max(tr, key=tr.get)
                r.append(f'{top} {fmt_pct(pct(tr[top], sum(tr.values())), 0)} · 일치 {fmt_pct(pct(ta["agree"], ta["n"]), 0)} · 잡힘 {fmt_pct(pct(sum(tr.values()), n), 0)}')
            else:
                r.append('잡힘 0')
        rows.append(r)
    L += [md_table(['유형', '줄', 'FC 최다'] + [f'{m}: 최다 · 클래스 일치 · 잡힘' for m in names], rows), '']
    for m in names:
        cols = list(dict.fromkeys(CLS5 + ctx['cls_names'][m])) + [MISS]
        rows = []
        for k in types:
            tr = ST[m]['type_result'][k]
            n = sum(tr.values())
            rows.append([k, n] + [fmt_pct(pct(tr.get(c, 0), n), 0) if tr.get(c) else '' for c in cols])
        L += [f'### {m} — 유형 × 모델 결과 (줄 비율)', '', md_table(['유형', '줄'] + cols, rows), '']
    # 5
    L += ['## 5. 추가 검출 (어느 라벨과도 안 걸린 검출, 판단 제외 빼고, conf ≥ t)', '']
    rows = []
    for m in names:
        e = ST[m]['extras']
        rows.append([m, e['n_defect'], f'{e["per_window"]:.3f}' if e['per_window'] is not None else '—',
                     ' · '.join(f'{c} {e["by_cls"][c]}' for c in CLS5 if c in e['by_cls']) or '0',
                     ' · '.join(f'{k} {v}' for k, v in sorted(e['by_kind'].items())) or '0', e['n_nd'],
                     f'{fmt_pct(pct(e["t9_with_defect"], e["t9_windows"]))} ({e["t9_with_defect"]}/{e["t9_windows"]})',
                     f'{e["new_window_defect"]} / {e["new_window_all"]}', e['held_excluded']])
    L += [md_table(['모델', '결함 추가 검출', '창당', '클래스별', '장비별', 'not_defect 추가', 't9_clean 결함 검출 창',
                    '새 창(extra_windows) 결함 / 전체', '판단 제외로 뺀 검출'], rows), '',
          '창당 = 결함 추가 검출 ÷ 비교한 기존 창 수 (새 창 제외). t9_clean 은 p23 conf 0.10 에서 검출 0 으로 고른 창이라 p23 에 유리하다.', '']
    # 6
    L += ['## 6. 창 단위 (FC 결함 라벨 × 모델 결함 검출)', '',
          'FC 쪽: "있음" = 판정 defect 인 결함 라벨이 있는 창, "없음" = 결함(not_defect 아닌) 라벨이 없는 창. 결함 라벨이 unsure·판독 없음뿐인 창은 2×2·κ 에서 빼고 마지막 열에 따로 센다.', '']
    rows = []
    for m in names:
        for sc in ('전체', 'robot', 'fixed'):
            w = ST[m]['window_2x2'][sc]
            rows.append([m, sc, w['n'], w['fc1_m1'], w['fc1_m0'], w['fc0_m1'], w['fc0_m0'],
                         fmt_pct(pct(w['agree'], w['n'])), fmt_k(w['kappa']), f'{w["unsure_only_m1"]} / {w["unsure_only"]}'])
    L += [md_table(['모델', '장비', '창 (2×2)', 'FC 있음·모델 있음', 'FC 있음·모델 없음', 'FC 없음·모델 있음', 'FC 없음·모델 없음', '일치', 'κ',
                    'unsure 만인 창: 모델 있음 / 창'], rows), '']
    # 7
    if ctx['flags']:
        groups = list(FLAG_NAMES) + ['any', 'none']
        desc = ' · '.join(f'`{k}` = {v}' for k, v in FLAG_NAMES.items()) + ' · `any` = 셋 중 하나라도 · `none` = 겹침 없음.'
    else:
        groups = ['same_day', 'none']
        desc = (f'`same_day` = {FLAG_NAMES["same_day"]} · `none` = same_day 아님. **`--flags` 를 주지 않아** 같은 제품·fixedold 평가셋 프레임을 '
                '가르지 못했다 — none 에 섞여 있다.')
    L += ['## 7. 학습·평가셋과 겹친 프레임별 (구간 × 장비)', '',
          '구간: ' + desc,
          '구간마다 장비(robot / fixed)별로 나눠 적는다. 결함/과검은 합치지 않고 defect·over 를 따로 적는다 — 합친 값은 over 몫에 따라 움직인다.',
          '클래스(defect) = 판정 defect 인 잡힌 줄만의 클래스 일치율·κ (over 줄은 nd→nd 로 거의 일치해 섞으면 over 몫이 큰 구간이 올라간다).', '']
    rows = []
    for g in groups:
        if not any(f'{g}|{kind}' in ST[names[0]]['overlap'] for kind in ('robot', 'fixed')):
            rows.append([g, '—', 0, ''] + ['—'] * len(names))
        for kind in ('robot', 'fixed'):
            k = f'{g}|{kind}'
            o0 = ST[names[0]]['overlap'].get(k)
            if not o0:
                continue
            r = [g, kind, o0['n'], f'{o0["d_n"]} / {o0["o_n"]} / {o0["u_n"]} / {o0["nov_n"]}']
            for m in names:
                o = ST[m]['overlap'][k]
                r.append(f'{split_cell(o, True)} · 클래스(defect) {fmt_pct(pct(o["cls_defect_agree"], o["cls_defect_n"]), 0)} '
                         f'({o["cls_defect_agree"]}/{o["cls_defect_n"]}) κ(defect) {fmt_k(o["kappa_defect"])}')
            rows.append(r)
    L += [md_table(['구간', '장비', '줄', 'defect / over / unsure / 판독 없음'] + names, rows), '']
    # 8
    L += ['## 8. conf 임계별 요약', '',
          'defect 잡힘 = 판정 defect 줄 중 잡힌 몫(클래스 무관). 결함/과검은 defect·over 를 따로 (합치지 않는다).', '']
    rows = []
    for s in sweep:
        r = [s]
        for m in names:
            S = SW[m][s]
            a = S['verdict_agree']
            e = S['extras']
            r.append(f'defect 잡힘 {caught_cell(S["caught"]["전체|전체"], "defect")} · '
                     f'defect→결함 {fmt_pct(pct(a["defect_hit"], a["n_defect"]))} · over→nd·없음 {fmt_pct(pct(a["over_ok"], a["n_over"]))} · '
                     f'추가 {e["n_defect"]} ({e["per_window"] or 0:.2f}/창) · t9 {fmt_pct(pct(e["t9_with_defect"], e["t9_windows"]), 0)}')
        rows.append(r)
    L += [md_table(['conf ≥'] + names, rows), '']
    # 검산
    L += ['## 검산', '', md_table(['항목', '값'], [[k, v] for k, v in ctx['check'].items()]), '']
    write_text(path, '\n'.join(L) + '\n')


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--collect', required=True)
    ap.add_argument('--dets', nargs='+', required=True, help='이름=OUT/dets.csv (여럿)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--conf', type=float, default=0.3)
    ap.add_argument('--conf-sweep', type=float, nargs='*', default=[0.1, 0.2, 0.3, 0.5])
    ap.add_argument('--conf-keep', type=float, default=0.1, help='extras_<모델>.csv 에 넣는 최소 conf')
    ap.add_argument('--flags', default=None, help='collect_overlap.csv (겹침 표시)')
    ap.add_argument('--n-examples', type=int, default=12, help='예시 그림 범주당 칸 수 (0 = 그림 안 그림)')
    a = ap.parse_args()

    os.makedirs(os.path.join(a.out, 'fig'), exist_ok=True)
    models = [parse_named(s) for s in a.dets]
    names = [n for n, _ in models]
    if len(set(names)) != len(names):
        raise SystemExit('모델 이름이 겹친다')
    wins, labels_all, held_all, fflags, top_shape = load_collect(a.collect, a.flags)
    runs = {n: load_run(p) for n, p in models}

    frames = set.intersection(*(r['frames'] for r in runs.values()))
    unknown = {fk for fk in frames if fk not in {w['frame_key'] for w in wins.values()}}
    frames -= unknown
    if not frames:
        raise SystemExit('모든 모델이 처리한 공통 프레임이 없다 (모델별 처리 프레임: '
                         + ', '.join(f'{n} {len(r["frames"])}' for n, r in runs.items()) + ') — 같은 프레임을 돌린 dets.csv 끼리 넣는다')
    for n, r in runs.items():
        if len(r['frames']) != len(frames):
            print(f'[{n}] 처리 프레임 {len(r["frames"])} 중 공통 {len(frames)} 만 비교', flush=True)
    wins_sel = [w for w in wins.values() if w['frame_key'] in frames]
    sel_keys = {(w['folder'], w['stem']) for w in wins_sel}
    wins_by_frame = collections.defaultdict(list)
    for w in wins_sel:
        wins_by_frame[w['frame_key']].append(w)
    labs = [dict(r) for r in labels_all if (r['folder'], r['stem']) in sel_keys]
    geo = label_geometry(a.collect, wins, labs)
    for L, g in zip(labs, geo):
        w = wins[(L['folder'], L['stem'])]
        L['g'] = g
        L['kind'] = w['kind']
        L['flags'] = sorted(fflags.get(L['frame_key'], ()))
    held_by_frame = collections.defaultdict(list)
    for h in held_all:
        if h['frame_key'] in frames:
            held_by_frame[h['frame_key']].append(tuple(int(float(h[k])) for k in ('bx', 'by', 'bw', 'bh')))

    # 검산 값
    n_lines_files = 0
    for k in sel_keys:
        p = os.path.join(a.collect, k[0], 'labels', k[1] + '.txt')
        if os.path.exists(p):
            with open(p, encoding='utf-8') as f:
                n_lines_files += sum(1 for ln in f if ln.strip())
    check = collections.OrderedDict()
    check['비교 프레임'] = len(frames)
    check['비교 창 (FC windows.csv)'] = len(wins_sel)
    check['FC labels.csv 줄 (비교 창)'] = len(labs)
    check['FC 라벨 파일 줄 합 (비교 창)'] = n_lines_files
    check['windows.csv n_label 합 (비교 창)'] = sum(int(w['n_label'] or 0) for w in wins_sel)
    check['판단 제외 상자 (held, 창 있는 프레임)'] = sum(len(v) for v in held_by_frame.values())

    plt = setup_plt()
    ST, SW, ctx_cls = {}, {}, {}
    summary_json = {'collect': a.collect, 'conf': a.conf, 'conf_sweep': a.conf_sweep, 'models': {}}
    for n, path in models:
        run = runs[n]
        used = {(r['folder'], r['stem']) for r in run['used'] if r['frame_key'] in frames}
        miss_w = sel_keys - used
        if miss_w:
            raise SystemExit(f'[{n}] windows_used.csv 에 없는 비교 창 {len(miss_w)} (예: {sorted(miss_w)[:2]})')
        extra_w = collections.defaultdict(list)
        for r in run['used']:
            if r['folder'] == 'extra_windows' and r['frame_key'] in frames:
                rr = dict(r)
                for k in ('x', 'y', 'w', 'h', 'width', 'height'):
                    rr[k] = int(rr[k])
                extra_w[r['frame_key']].append(rr)
                wins[(rr['folder'], rr['stem'])] = rr
        lab_pairs, dets = pair_model(run, frames, wins_by_frame, labs, held_by_frame, extra_w)
        cls_names = sorted({d['cls'] for d in dets}, key=lambda c: CLS5.index(c) if c in CLS5 else 99)
        ctx_cls[n] = cls_names
        wins_all = wins_sel + [w for v in extra_w.values() for w in v]
        S, res = model_stats(labs, lab_pairs, dets, wins_all, a.conf, cls_names, top_shape)
        ST[n] = S
        SW[n] = {s: model_stats(labs, lab_pairs, dets, wins_all, s, cls_names, top_shape, full=False)[0] for s in a.conf_sweep}
        # matches_<모델>.csv
        rows = []
        for L, ps, (c, rc, r3) in zip(labs, lab_pairs, res):
            rep = ps[0] if ps else None
            rows.append({**{k: L[k] for k in ('folder', 'stem', 'line', 'frame_key', 'kind', 'type', 'subtype', 'verdict', 'cls_name',
                                              'type_conf', 'shape_src', 'primary')},
                         'size_win': f'{L["g"]["area_win"]:.1f}', 'size_bin': size_bin(L['g']['area_win']).replace('\\', ''),
                         'area_frame': L['g']['area'],
                         'det_id': rep[0]['det_id'] if rep else '', 'det_cls': rep[0]['cls'] if rep else '',
                         'det_conf': f'{rep[0]["conf"]:.4f}' if rep else '', 'iou': f'{rep[1]:.3f}' if rep else '',
                         'contain': f'{rep[2]:.3f}' if rep else '', 'det_n_labels': len(rep[0]['labs']) if rep else '',
                         'n_det': len(ps), 'det_list': ';'.join(f'{p[0]["det_id"]}:{p[0]["cls"]}:{p[0]["conf"]:.3f}' for p in ps),
                         f'caught_{a.conf}': int(c), f'model_cls_{a.conf}': rc, f'result_{a.conf}': r3,
                         'flags': '|'.join(L['flags'])})
        fields = list(rows[0].keys()) if rows else ['folder', 'stem', 'line']
        write_csv(os.path.join(a.out, f'matches_{n}.csv'), fields, rows)
        check[f'[{n}] matches 줄'] = len(rows)
        # extras_<모델>.csv
        ex = []
        for d in dets:
            if d['labs'] or d['conf'] < a.conf_keep:
                continue
            ex.append({'frame_key': d['frame_key'], 'folder': d['folder'], 'stem': d['stem'], 'det_id': d['det_id'], 'kind': d['kind'],
                       'cls_name': d['cls'], 'conf': f'{d["conf"]:.4f}', 'area': d['area'], 'x': d['x0'], 'y': d['y0'],
                       'w': d['x1'] - d['x0'], 'h': d['y1'] - d['y0'], 'held': int(d['held']),
                       'new_window': int(d['folder'] == 'extra_windows'), 'flags': '|'.join(sorted(fflags.get(d['frame_key'], ())))})
        ex.sort(key=lambda r: (r['frame_key'], int(r['det_id'])))
        write_csv(os.path.join(a.out, f'extras_{n}.csv'),
                  ['frame_key', 'folder', 'stem', 'det_id', 'kind', 'cls_name', 'conf', 'area', 'x', 'y', 'w', 'h', 'held', 'new_window', 'flags'], ex)
        check[f'[{n}] 검출 (dets.csv, 비교 프레임)'] = len(dets)
        check[f'[{n}] 라벨과 걸린 검출 / 안 걸린 검출'] = f'{sum(1 for d in dets if d["labs"])} / {sum(1 for d in dets if not d["labs"])}'
        check[f'[{n}] 라벨 여럿에 걸린 검출'] = sum(1 for d in dets if len(d['labs']) > 1)
        c1 = S['caught']['전체|전체']
        check[f'[{n}] 1절 판정×장비 줄 합 = 전체'] = (sum(v['n'] for k, v in S['caught'].items() if k.startswith('판정 × 장비|')), c1['n'])
        check[f'[{n}] 3절 표 줄 합'] = sum(S['verdict_table'].values())
        check[f'[{n}] 2절 5×5 합 = 1절 잡힘'] = (sum(S['cls_matrix'].values()), c1['caught'])
        check[f'[{n}] 2절 판정별 5×5 합 = 전체 5×5 합'] = (sum(sum(v.values()) for v in S['cls_matrix_by_verdict'].values()),
                                                     sum(S['cls_matrix'].values()))
        w6 = S['window_2x2']['전체']
        check[f'[{n}] 6절 2×2 창 + unsure 만인 창 = 비교 창 (새 창 제외)'] = (w6['n'] + w6['unsure_only'], w6['n_windows'])
        check[f'[{n}] 7절 any + none 줄 (장비 합) = 전체'] = (
            sum(v['n'] for k, v in S['overlap'].items() if k.split('|')[0] in ('any', 'none')), c1['n'])
        # 그림
        cats = list(dict.fromkeys(CLS5 + cls_names))
        cm = S['cls_matrix']
        cnt = [[cm.get(f'{x}|{y}', 0) for y in cats] for x in CLS5]
        M = [[v / max(1, sum(r)) for v in r] for r in cnt]
        ag = S['cls_agree'].get('전체', {'n': 0, 'agree': 0, 'kappa': None})
        heatmap(plt, M, cnt, CLS5, cats, f'{n}: FC 클래스 × 모델 클래스 (잡힌 {ag["n"]} 줄, 일치 {fmt_pct(pct(ag["agree"], ag["n"]))}, '
                f'κ {fmt_k(ag["kappa"])}, conf ≥ {a.conf})', os.path.join(a.out, 'fig', f'confusion_{n}.png'), '모델', 'FC (기존 분류)')
        types = sorted(S['type_result'], key=lambda k: (k == 'droplet', -sum(S['type_result'][k].values())))
        cols = cats + [MISS]
        cnt = [[S['type_result'][k].get(c, 0) for c in cols] for k in types]
        M = [[v / max(1, sum(r)) for v in r] for r in cnt]
        heatmap(plt, M, cnt, [f'{k} ({sum(r)})' for k, r in zip(types, cnt)], cols, f'{n}: 유형 × 모델 결과 (줄 비율, conf ≥ {a.conf})',
                os.path.join(a.out, 'fig', f'type_result_{n}.png'), '모델 결과', '판독 유형 (줄)')
        ex_list = {}
        if a.n_examples > 0:
            ex_list = examples(plt, n, run, labs, lab_pairs, res, dets, wins, a.collect, a.conf, a.n_examples, os.path.join(a.out, 'fig'))
        summary_json['models'][n] = {'dets': path, 'cls_names': cls_names, 'stats': S,
                                     'sweep': {str(s): v for s, v in SW[n].items()}, 'examples': ex_list}
        print(f'[{n}] 라벨 {len(labs)} · 잡힘 {c1["caught"]} · 검출 {len(dets)} · 추가(결함) {S["extras"]["n_defect"]}', flush=True)

    ctx = {'collect': a.collect, 'dets': dict(models), 'flags': a.flags, 'n_frames': len(frames), 'n_windows': len(wins_sel),
           'n_t9': sum(1 for w in wins_sel if w['folder'] == 't9_clean'), 'n_labels': len(labs), 'cls_names': ctx_cls,
           'check': {k: (f'{v[0]} = {v[1]}' + ('' if v[0] == v[1] else '  ← 다름') if isinstance(v, tuple) else v) for k, v in check.items()}}
    summary_json['check'] = ctx['check']
    summary_json['range'] = {k: ctx[k] for k in ('n_frames', 'n_windows', 'n_t9', 'n_labels')}
    write_summary(os.path.join(a.out, 'summary.md'), names, ST, SW, a.conf_sweep, a.conf, ctx)
    write_text(os.path.join(a.out, 'summary.json'), json.dumps(summary_json, ensure_ascii=False, indent=1, default=str))
    print(f'완료: {a.out}/summary.md', flush=True)


if __name__ == '__main__':
    sys.exit(main())
