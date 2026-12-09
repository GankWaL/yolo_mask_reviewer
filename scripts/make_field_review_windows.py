#!/usr/bin/env python3
"""현장 결함 검출 분석 자료(index.csv)를 사람이 검수할 "창 그림 한 장 = 프레임 하나" 데이터셋 6개로 만든다 (not_defect 추가 클래스용).

클래스: 0 spot / 1 waterstain / 2 scratch / 3 streak / 4 not_defect (기존 4범주 뒤에 추가).
폴더: 판정(not_defect / defect) × 세트(O 현장 로봇 구형 / F 현장 고정식 구형 / P p23 표본). 그 세트의 검출 중 과검(verdict over)이
하나라도 있는 프레임은 not_defect 폴더, 아니면 defect 폴더. 배제(exclude)는 넣지 않는다.

창 (기존 전수 검수 make_review_windows.py 와 같은 형식):
  프레임 → 마스킹 모델(make_defect_patches.Masker; 로봇 O·P 와 고정식 F 는 ONNX 가 다르다) → 패턴 인스턴스 bbox±margin 을 align 배수 창
  (make_review_windows.full_window) → scale 배(INTER_AREA, align 배수) → 1채널 PNG. 그림은 --image raw(기본, 전처리 없는 원본 흑백)
  또는 v5(preprocess_v5 → to_gray, 기존 전수 검수 창과 같은 전처리).
  검출마다 상자와 가장 많이 겹치는 창 하나에 주 배정하고, 주 배정된 검출이 있는 창만 낸다. 어느 창에도 안 걸리는 검출은
  상자 중심 896×896 창(프레임 안으로 밀기, win_src=det_box)으로 낸다. 낸 창에 걸치는 같은 세트의 다른 검출도 그 창에 그린다 (primary 0).
처음 라벨 (검수자가 고칠 자동 라벨, 검수 상태는 전부 보류):
  모양  O·F: DB 모델 마스크(--db-dets 의 mask_rle, 상자 로컬 COCO RLE). 현장 DB 마스크는 상자 왼쪽 위로 쏠려 결함 일부만 덮는 것이 많아
        가로·세로 폭이 상자의 --db-fill-min 미만이거나 (정탐) 결함 영역 윤곽을 --blob-cover-min 미만으로 덮으면 버린다.
        P: p23 재추론 마스크(--p-masks, field_p23_masks.py)를 상자 IoU 로 짝지음.
        모델 마스크를 못 쓰면: 정탐 → 결함 영역 윤곽(--blob-contours, 외접 상자가 검출 상자와 IoU ≥ --blob-iou-min) → 상자 내접 타원 / 과검 → 상자.
        같은 프레임·판정·유형에서 상자 IoU ≥ --dup-iou 인 검출(고정식 DB 의 중복)은 모양 합집합 한 줄로 묶는다 (labels.csv merged_det_ids).
        프레임 좌표 마스크를 창으로 잘라 가장 큰 조각의 바깥 윤곽 1줄.
        검수 툴이 저장할 때 윤곽이 3점 미만인 조각(1~2px)은 폴리곤이 안 되므로 그 왕복에서 사라질 라벨은 창 그림 px 에서 1px 씩 최대 3회 팽창, 안 되면 상자.
  클래스  과검 → not_defect. P 정탐 → p23 이 낸 클래스. O·F 정탐 → 유형(type_final) + 라벨 기준표 수치 규칙 (initial_class, 대응표 TYPE_RULE).
        수치는 위에서 정한 모양으로 잰다. ring 의 긴 변은 모양과 검출 상자 긴 변 중 큰 값.
출력 OUT/:
  <폴더>/images/*.png, labels/*.txt, manifest.csv, dataset.yaml, review_state.json("{}")
  windows.csv (창 한 줄, 프레임 좌표 복원 X = x + nx·w, Y = y + ny·h), labels.csv (라벨 한 줄, det_id·유형·판정·출처)
  --raw-links DIR: 원본 프레임을 DIR/images/<result_id>.png 로 하드링크 (검수 뒤 make_window_tiles.py --raw 용).
  --overwrite: OUT 의 산출물(폴더 6개·windows.csv·labels.csv)만 지운다 (README 등 다른 파일은 둔다). 검수 결과가 있으면 멈춘다.

python scripts/make_field_review_windows.py --index AN/index.csv --out OUT --db-dets dets_b1204.csv --p-masks p23_masks.jsonl \\
    --blob-contours size_contours.json --masking-robot ROBOT.onnx --masking-fixed FIXED.onnx [--raw-links DIR] [--workers 4]
"""
import argparse
import base64
import collections
import csv
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
import make_defect_patches as mp  # noqa: E402
from apply_label_criteria import metrics  # noqa: E402
from make_review_windows import full_window  # noqa: E402
from mask_reviewer import maskops  # noqa: E402
from preprocess_dataset import PREPROCESS_PARAMS, preprocess_v5, to_gray  # noqa: E402

NAMES = ['spot', 'waterstain', 'scratch', 'streak', 'not_defect']
ND = 4
SETS = {'O': ('O_robot_old', 'O 현장 로봇(구형)'), 'F': ('F_fixed_old', 'F 현장 고정식(구형)'), 'P': ('P_p23', 'P p23 표본')}
FOLDERS = {('over', 'O'): '1_not_defect_O_robot_old', ('over', 'F'): '2_not_defect_F_fixed_old', ('over', 'P'): '3_not_defect_P_p23',
           ('defect', 'O'): '4_defect_O_robot_old', ('defect', 'F'): '5_defect_F_fixed_old', ('defect', 'P'): '6_defect_P_p23'}

# 라벨 기준표(label_criteria_20261123.md) ④\~⑦ 수치 — apply_label_criteria.py 기본값과 같다
ELONG, THICK, BIG, WS_MIN = 3.0, 18.0, 60.0, 20.0
# O·F 정탐 유형 → 처음 클래스 규칙 (README 대응표와 같다)
#   numeric   : 길쭉함 ≥ 3 → 두께 ≤ 18 이면 scratch, 아니면 streak / 긴변 > 60 → streak / 나머지 spot
#   ring      : 긴변 ≥ 20 → waterstain, 미만 → numeric (고리·무늬는 눈 판정 → 검수자)
#   streak    : 늘 streak
#   line      : 두께 ≤ 18 → scratch, 아니면 streak
TYPE_RULE = {'dot_dark': 'numeric', 'dot_bright': 'numeric', 'bipolar_blob': 'numeric', 'debris_fragment': 'numeric', 'mold_repeat': 'numeric',
             'blot_round': 'numeric', 'ring_crater': 'ring', 'deform_large': 'streak', 'line_thin': 'line'}


def numeric_class(m):
    if m['elong'] >= ELONG:
        return 2 if m['thick'] <= THICK else 3
    if m['maxside'] > BIG:
        return 3
    return 0


def initial_class(type_final, m, box_long=0.0, approx=False):
    """O·F 정탐의 처음 4범주 클래스 번호와 근거 문자열. ring 의 긴 변은 모양과 검출 상자 긴 변 중 큰 값으로 잰다
    (모양이 결함 영역 윤곽이면 결함보다 작게 나오므로). approx = 모양이 상자·타원(두께를 모름) → line 은 scratch."""
    r = TYPE_RULE.get(type_final, 'numeric')
    if r == 'ring' and max(m['maxside'], box_long) >= WS_MIN:
        return 1, 'type_ring>=20'
    if r == 'streak':
        return 3, 'type_streak'
    if r == 'line':
        return (2, 'type_line') if approx or m['thick'] <= THICK else (3, 'type_line')
    return numeric_class(m), 'numeric'


# ---------------------------------------------------------------- 마스크 원천
def rle_decode(counts, w, h):
    """rov schema FromRle (COCO 압축 RLE, 열 우선) → (h, w) u8. 실패하면 None (pp_nas/region/region.py rle_decode 와 같은 식)."""
    runs, at, n = [], 0, len(counts)
    while at < n:
        value = shift = 0
        while True:
            c = ord(counts[at]) - 48
            at += 1
            if c < 0 or c > 63:
                return None
            value |= (c & 0x1f) << shift
            shift += 5
            if (c & 0x20) and at == n:
                return None
            if not (c & 0x20):
                break
        if c & 0x10:
            value -= (1 << shift)
        if len(runs) > 2:
            value += runs[-2]
        runs.append(value)
    if any(r < 0 for r in runs) or sum(runs) != w * h:
        return None
    flat = np.zeros(w * h, np.uint8)
    idx, cur = 0, 0
    for r in runs:
        if cur:
            flat[idx:idx + r] = 1
        idx += r
        cur ^= 1
    return flat.reshape(w, h).T.copy()


def mb_decode(s, w, h):
    return np.unpackbits(np.frombuffer(base64.b64decode(s), np.uint8))[:w * h].reshape(h, w)


def box_iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    un = aw * ah + bw * bh - inter
    return inter / un if un > 0 else 0.0


def blob_mask(blob, box, iou_min):
    """결함 영역 윤곽(가장 큰 조각) → (x0, y0, u8 mask). 외접 상자가 검출 상자와 IoU < iou_min 이면 None (엉뚱한 조각)."""
    if not blob:
        return None
    cs = [np.array(c, np.float32).reshape(-1, 2) for c in blob if len(c) >= 3]
    if not cs:
        return None
    c = max(cs, key=lambda q: cv2.contourArea(q))
    x0, y0 = np.floor(c.min(0)).astype(int)
    x1, y1 = np.ceil(c.max(0)).astype(int) + 1
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round(c - [x0, y0]).astype(np.int32)], 1)
    if not m.any() or box_iou([int(x0), int(y0), int(x1 - x0), int(y1 - y0)], box) < iou_min:
        return None
    return int(x0), int(y0), m


def ellipse_mask(box):
    """검출 상자에 내접하는 타원."""
    bx, by, bw, bh = box
    yy, xx = np.mgrid[0:bh, 0:bw]
    m = (((xx + 0.5 - bw / 2) / (bw / 2)) ** 2 + ((yy + 0.5 - bh / 2) / (bh / 2)) ** 2 <= 1.0).astype(np.uint8)
    if not m.any():
        m[bh // 2, bw // 2] = 1
    return bx, by, m


def _cover(a, b):
    """프레임 좌표 마스크 a 가 b 를 덮는 비율 |a∩b| / |b|."""
    ax, ay, am = a
    bx, by, bm = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + am.shape[1], bx + bm.shape[1]), min(ay + am.shape[0], by + bm.shape[0])
    nb = int(bm.sum())
    if nb == 0:
        return 1.0
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = int((am[y0 - ay:y1 - ay, x0 - ax:x1 - ax] & bm[y0 - by:y1 - by, x0 - bx:x1 - bx]).sum())
    return inter / nb


def _fallback(d, blob, cfg):
    """모델 마스크를 못 쓸 때: 정탐 → 결함 영역 윤곽 → 상자 내접 타원 / 과검 → 상자."""
    box = d['box']
    if d['verdict'] == 'defect':
        b = blob_mask(blob, box, cfg['blob_iou_min'])
        if b is not None:
            return b, 'blob'
        return ellipse_mask(box), 'ellipse'
    bx, by, bw, bh = box
    return (bx, by, np.ones((bh, bw), np.uint8)), 'box'


def det_mask(d, praw, blob, cfg):
    """검출 → (프레임 좌표 상자 로컬 마스크 (x0, y0, u8 mask), shape_src, shape_note, match_iou, match_score).
    O·F 의 DB 마스크는 상자 왼쪽 위로 쏠려 결함 일부만 덮는 것이 많다 — 마스크의 가로·세로 폭이 상자의 db_fill_min 미만이거나
    (정탐) 결함 영역 윤곽을 blob_cover_min 미만으로 덮으면 버리고 _fallback 을 쓴다 (shape_note 에 이유)."""
    box = d['box']
    if d['set'] in 'OF':
        x, y, w, h = d['db_box']
        m = rle_decode(d['rle'], w, h)
        if m is None or not m.any():
            mk, src = _fallback(d, blob, cfg)
            return mk, src, 'db_none', '', ''
        ys, xs = np.nonzero(m)
        fw, fh = (xs.max() - xs.min() + 1) / w, (ys.max() - ys.min() + 1) / h
        if min(fw, fh) < cfg['db_fill_min']:
            mk, src = _fallback(d, blob, cfg)
            return mk, src, f'db_short{min(fw, fh):.2f}', '', ''
        if d['verdict'] == 'defect':
            b = blob_mask(blob, box, cfg['blob_iou_min'])
            if b is not None:
                cv = _cover((x, y, m), b)
                if cv < cfg['blob_cover_min']:
                    return b, 'blob', f'db_cover{cv:.2f}', '', ''
        return (x, y, m), 'db_mask', '', '', ''
    else:
        best, bi = None, 0.0
        for r in praw:
            v = box_iou(r['box'], box)
            if v > bi:
                best, bi = r, v
        if best is not None and bi >= 0.5:
            x, y, w, h = best['box']
            return (x, y, mb_decode(best['mb'], w, h)), 'p23_reinfer', '', f'{bi:.3f}', f"{best['score']:.4f}"
        bx, by, bw, bh = box
        part = []
        for r in praw:
            if r['cls'] != d['model_cls']:
                continue
            rx, ry, rw, rh = r['box']
            iw = max(0, min(rx + rw, bx + bw) - max(rx, bx))
            ih = max(0, min(ry + rh, by + bh) - max(ry, by))
            if rw * rh > 0 and iw * ih >= 0.7 * rw * rh:
                part.append(r)
        if part:
            x0 = min(r['box'][0] for r in part); y0 = min(r['box'][1] for r in part)
            x1 = max(r['box'][0] + r['box'][2] for r in part); y1 = max(r['box'][1] + r['box'][3] for r in part)
            ub = [x0, y0, x1 - x0, y1 - y0]
            v = box_iou(ub, box)
            if v >= 0.5:
                m = np.zeros((y1 - y0, x1 - x0), np.uint8)
                for r in part:
                    rx, ry, rw, rh = r['box']
                    m[ry - y0:ry - y0 + rh, rx - x0:rx - x0 + rw] |= mb_decode(r['mb'], rw, rh)
                return (x0, y0, m), 'p23_reinfer_union', '', f'{v:.3f}', f"{max(r['score'] for r in part):.4f}"
    mk, src = _fallback(d, blob, cfg)
    return mk, src, 'no_p23_match', '', ''


def union_masks(ms):
    """프레임 좌표 마스크 여러 개의 합집합 (x0, y0, mask)."""
    x0 = min(x for x, _, _ in ms); y0 = min(y for _, y, _ in ms)
    x1 = max(x + m.shape[1] for x, _, m in ms); y1 = max(y + m.shape[0] for _, y, m in ms)
    u = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for x, y, m in ms:
        u[y - y0:y - y0 + m.shape[0], x - x0:x - x0 + m.shape[1]] |= m
    return x0, y0, u


def merge_dups(dets, iou_min):
    """같은 (세트, 프레임)에서 상자 IoU ≥ iou_min 이고 판정·유형이 같은 검출을 하나로 묶는다 (고정식 DB 가 같은 자국을 두세 번 낸 것).
    점수가 가장 높은 것을 대표로 남기고 나머지는 대표의 'dups' 로. 반환: 대표 목록."""
    if iou_min <= 0 or len(dets) < 2:
        return dets
    par = list(range(len(dets)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for i in range(len(dets)):
        for j in range(i + 1, len(dets)):
            a, b = dets[i], dets[j]
            if a['verdict'] == b['verdict'] and a['type_final'] == b['type_final'] and box_iou(a['box'], b['box']) >= iou_min:
                par[find(i)] = find(j)
    groups = collections.defaultdict(list)
    for i, d in enumerate(dets):
        groups[find(i)].append(d)
    out = []
    for g in groups.values():
        g = sorted(g, key=lambda d: -float(d['score'] or 0))
        lead = g[0]
        lead['dups'] = g[1:]
        lead['merged'] = ';'.join(d['det_id'] for d in g[1:])
        out.append(lead)
    return sorted(out, key=lambda d: dets.index(d))


def largest_contour(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = [c for c in cs if len(c) >= 1]
    if not cs:
        return None
    c = max(cs, key=lambda q: (cv2.contourArea(q), len(q)))
    return maskops.simplify(c.reshape(-1, 2).astype(np.float64), 0.5)


# ---------------------------------------------------------------- 작업자
_W = {}


def _init(onnx_robot, onnx_fixed, cfg):
    cv2.setNumThreads(1)
    _W.update(onnx={'robot': onnx_robot, 'fixed': onnx_fixed}, cfg=cfg, masker={})


def _masker(kind):
    if kind not in _W['masker']:
        _W['masker'][kind] = mp.Masker(_W['onnx'][kind])
    return _W['masker'][kind]


def _det_window(box, W, H, side):
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    ww, hh = min(side, W), min(side, H)
    x = int(min(max(round(cx - ww / 2), 0), W - ww))
    y = int(min(max(round(cy - hh / 2), 0), H - hh))
    return x, y, ww, hh


def _overlap(box, win):
    bx, by, bw, bh = box
    x, y, w, h = win
    return max(0, min(bx + bw, x + w) - max(bx, x)) * max(0, min(by + bh, y + h) - max(by, y))


def _label_line(cls, sub, ww, hh, sw, sh):
    """창(원본 px) 마스크 sub → (정규화 라벨 줄, 창 그림 px 다각형, 모양 꼬리표). 툴 저장 왕복에서 사라지면 팽창 → 상자."""
    cnt = largest_contour(sub)
    if cnt is None:
        return None
    norm = cnt / [ww, hh]
    if len(cnt) >= 3:
        pimg = norm * [sw, sh]
        if maskops.mask_to_yolo_line(cls, maskops.polygon_to_mask(pimg, sh, sw), sw, sh, 0.7, 0.0):
            return maskops.yolo_line(cls, norm, 1.0, 1.0), pimg, ''
    # 창 그림 px 에서 팽창
    mimg = np.zeros((sh, sw), np.uint8)
    if len(cnt) >= 3:
        cv2.fillPoly(mimg, [np.round(cnt / [ww, hh] * [sw, sh]).astype(np.int32)], 1)
    else:
        for p in np.round(cnt / [ww, hh] * [sw, sh]).astype(int):
            mimg[min(max(p[1], 0), sh - 1), min(max(p[0], 0), sw - 1)] = 1
    k = np.ones((3, 3), np.uint8)
    for it in range(1, 4):
        mimg = cv2.dilate(mimg, k)
        poly = maskops.mask_to_polygon(mimg.astype(bool), 0.7, 0.0)
        if poly is not None:
            return maskops.yolo_line(cls, poly, sw, sh), poly, f'+dilate{it}'
    ys, xs = np.nonzero(sub)
    x0, x1, y0, y1 = xs.min() / ww * sw, (xs.max() + 1) / ww * sw, ys.min() / hh * sh, (ys.max() + 1) / hh * sh
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max((x1 - x0) / 2, (y1 - y0) / 2, 3.0)
    poly = np.array([[cx - half, cy - half], [cx + half, cy - half], [cx + half, cy + half], [cx - half, cy + half]])
    poly = np.clip(poly, 0, [sw, sh])
    return maskops.yolo_line(cls, poly, sw, sh), poly, '+box'


_DROP = ('mask', 'rle', 'praw', 'blob', 'primary_win', 'db_box', 'dups')


def _job(job):
    st, rid, fpath, dets, out_root, folder = job
    cfg = _W['cfg']
    img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {'error': f'프레임 읽기 실패 {fpath}', 'set': st, 'result_id': rid}
    H, W = img.shape
    kind = 'fixed' if st == 'F' else 'robot'
    inst = _masker(kind)(img)
    pwins = []
    for bbox, _m, _s in inst:
        r = full_window(bbox, W, H, cfg['margin'], cfg['align'])
        if r not in pwins:
            pwins.append(r)
    # 검출 마스크(프레임 좌표)와 처음 클래스
    for d in dets:
        praw = d.pop('praw')
        (mx, my, mm), d['shape_src'], d['shape_note'], d['match_iou'], d['match_score'] = det_mask(d, praw, d.pop('blob'), cfg)
        dups = d.pop('dups', [])
        if dups:   # 같은 자국을 여러 번 낸 검출 → 모양 합집합 한 줄
            ms = [(mx, my, mm)]
            for o in dups:
                mk, src, note, _, _ = det_mask(o, [], o.pop('blob'), cfg)
                ms.append(mk)
                d['shape_src'] += f'|{src}'
                d['shape_note'] = ';'.join(x for x in (d['shape_note'], note) if x)
            mx, my, mm = union_masks(ms)
            bs = [d['box']] + [o['box'] for o in dups]
            x0, y0 = min(b[0] for b in bs), min(b[1] for b in bs)
            d['box'] = [x0, y0, max(b[0] + b[2] for b in bs) - x0, max(b[1] + b[3] for b in bs) - y0]   # 묶음 합집합 상자
        d['mask'] = (mx, my, mm)
        cnt = largest_contour(mm)
        met = metrics(cnt + [mx, my]) if cnt is not None and len(cnt) >= 3 else {'area': float(mm.sum()), 'maxside': float(max(mm.shape)),
                                                                                  'thick': float(min(mm.shape)), 'elong': 1.0}
        d['met'] = met
        if d['verdict'] == 'over':
            d['cls_id'], d['cls_src'] = ND, 'verdict_over'
        elif st == 'P':
            d['cls_id'], d['cls_src'] = int(d['model_cls']), 'p23_cls'
        else:
            d['cls_id'], d['cls_src'] = initial_class(d['type_final'], met, float(max(d['box'][2], d['box'][3])),
                                                      approx=d['shape_src'] in ('ellipse', 'box'))
    # 주 배정
    wins = []   # [(rect, win_src)]
    for d in dets:
        best, bo = None, 0
        for r in pwins:
            o = _overlap(d['box'], r)
            if o > bo:
                best, bo = r, o
        if best is None:
            best = _det_window(d['box'], W, H, cfg['det_win'])
            src = 'det_box'
        else:
            src = 'pattern'
        if (best, src) not in wins and not any(w[0] == best for w in wins):
            wins.append((best, src))
        d['primary_win'] = best
    win_rows, lab_rows, man_rows = [], [], []
    used = set()
    for (x, y, ww, hh), src in wins:
        sh = max(cfg['align'], int(round(hh * cfg['scale'] / cfg['align'])) * cfg['align'])
        sw = max(cfg['align'], int(round(ww * cfg['scale'] / cfg['align'])) * cfg['align'])
        stem = f'{st}_{rid}_x{x:04d}_y{y:04d}'
        k = 2
        while stem in used:
            stem = f'{st}_{rid}_x{x:04d}_y{y:04d}_{k}'
            k += 1
        used.add(stem)
        lines, labs = [], []
        for d in dets:
            mx, my, mm = d['mask']
            mh_, mw_ = mm.shape
            ix0, iy0 = max(mx, x), max(my, y)
            ix1, iy1 = min(mx + mw_, x + ww), min(my + mh_, y + hh)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            part = mm[iy0 - my:iy1 - my, ix0 - mx:ix1 - mx]
            if not part.any():
                continue
            sub = np.zeros((hh, ww), np.uint8)
            sub[iy0 - y:iy1 - y, ix0 - x:ix1 - x] = part
            res = _label_line(d['cls_id'], sub, ww, hh, sw, sh)
            if res is None:
                continue
            line, _poly, tag = res
            primary = int(d['primary_win'] == (x, y, ww, hh))
            lines.append(line)
            keep = {k_: v for k_, v in d.items() if k_ not in _DROP}
            labs.append(dict(keep, line=len(lines), primary=primary, clip_frac=round(float(part.sum()) / max(1, int(mm.sum())), 4),
                             shape_tag=tag))
        if not any(l_['primary'] for l_ in labs):
            continue
        crop = img[y:y + hh, x:x + ww]
        if (sh, sw) != (hh, ww):
            crop = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA)
        if cfg['image'] == 'v5':
            z, wh, bh, _ = preprocess_v5(crop)
            crop = to_gray(z, wh, bh)
        ipath = os.path.join(out_root, folder, 'images', stem + '.png')
        tmp = ipath + '.tmp.png'
        cv2.imwrite(tmp, crop)
        os.replace(tmp, ipath)
        with open(os.path.join(out_root, folder, 'labels', stem + '.txt'), 'w') as f:
            f.write('\n'.join(lines) + '\n')
        prim = [l_ for l_ in labs if l_['primary']]
        n_over = sum(1 for l_ in labs if l_['verdict'] == 'over')
        n_def = len(labs) - n_over
        win_rows.append(dict(stem=stem, x=x, y=y, w=ww, h=hh, width=sw, height=sh, win_src=src, n_mask=len(inst), n_label=len(labs),
                             n_over=n_over, n_defect=n_def, labs=labs, prim=prim))
        for l_ in labs:
            lab_rows.append((stem, l_))
    return {'set': st, 'result_id': rid, 'folder': folder, 'W': W, 'H': H, 'windows': win_rows, 'n_inst': len(inst)}


# ---------------------------------------------------------------- 메인
def _write(path, fields, rows):
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        wr.writeheader()
        wr.writerows(rows)
    os.replace(tmp, path)


def pick_code(labs, type_total):
    """창의 묶음(code) = 유형: 과검 유형이 있으면 그중에서, 없으면 전체에서 건수 많은 것 (동률은 index 전체 건수 많은 유형)."""
    over = [l_['type_final'] for l_ in labs if l_['verdict'] == 'over']
    pool = over or [l_['type_final'] for l_ in labs]
    cnt = collections.Counter(pool)
    return max(cnt, key=lambda t: (cnt[t], type_total.get(t, 0), t))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--index', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--db-dets', required=True, help='O·F 모델 마스크 (segment_id, bbox, mask_rle)')
    ap.add_argument('--p-masks', required=True, help='field_p23_masks.py 출력 jsonl')
    ap.add_argument('--blob-contours', required=True, help='결함 영역 윤곽 json {det_id: {cont}}')
    ap.add_argument('--masking-robot', required=True)
    ap.add_argument('--masking-fixed', required=True)
    ap.add_argument('--raw-links', default='', help='원본 프레임 하드링크 폴더 (DIR/images/<result_id>.png)')
    ap.add_argument('--image', choices=('raw', 'v5'), default='raw', help='창 그림: raw = 전처리 없는 원본 흑백, v5 = v5 전처리 흑백')
    ap.add_argument('--scale', type=float, default=0.714)
    ap.add_argument('--margin', type=int, default=30)
    ap.add_argument('--align', type=int, default=32)
    ap.add_argument('--det-win', type=int, default=896, help='어느 패턴 창에도 안 걸리는 검출의 창 크기 (원본 px)')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0, help='세트마다 앞 N 프레임만 (시험용)')
    ap.add_argument('--db-fill-min', type=float, default=0.75, help='O·F DB 마스크의 가로·세로 폭이 상자의 이 비율 미만이면 버린다')
    ap.add_argument('--blob-cover-min', type=float, default=0.7, help='O·F 정탐 DB 마스크가 결함 영역 윤곽을 이 비율 미만으로 덮으면 버린다')
    ap.add_argument('--blob-iou-min', type=float, default=0.3, help='결함 영역 윤곽 외접 상자와 검출 상자 IoU 가 이 값 미만이면 윤곽을 쓰지 않는다')
    ap.add_argument('--dup-iou', type=float, default=0.3, help='같은 프레임·판정·유형에서 상자 IoU 가 이 값 이상인 검출은 한 줄로 묶는다 (0 = 묶지 않음)')
    ap.add_argument('--overwrite', action='store_true',
                    help='OUT 의 이 스크립트 산출물(폴더 6개·windows.csv·labels.csv)만 지우고 새로 만든다. 검수 결과가 있으면 멈춘다')
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    if os.path.exists(out):
        if not a.overwrite:
            sys.exit(f'{out} 가 이미 있다 (--overwrite 로 새로 만든다)')
        for fd in FOLDERS.values():
            root = os.path.join(out, fd)
            rs = os.path.join(root, 'review_state.json')
            if any(os.path.exists(os.path.join(root, s)) for s in ('labels_reviewed', 'labels_auto')) or \
                    (os.path.exists(rs) and open(rs).read().strip() not in ('', '{}')):
                sys.exit(f'{root} 에 검수 결과(labels_reviewed·labels_auto·review_state)가 있다 — 지우지 않는다. 다른 --out 으로 만든다')
        for fd in FOLDERS.values():
            shutil.rmtree(os.path.join(out, fd), ignore_errors=True)
        for fn in ('windows.csv', 'labels.csv'):
            if os.path.exists(os.path.join(out, fn)):
                os.remove(os.path.join(out, fn))
    for fd in FOLDERS.values():
        for sub in ('images', 'labels'):
            os.makedirs(os.path.join(out, fd, sub), exist_ok=True)

    rows = [r for r in csv.DictReader(open(a.index, newline='')) if r['verdict'] in ('over', 'defect')]
    type_total = collections.Counter(r['type_final'] for r in rows)
    segs = {r['segment_id'] for r in rows if r['set'] in 'OF'}
    db = {}
    csv.field_size_limit(1 << 30)
    for r in csv.DictReader(open(a.db_dets, newline='')):
        if r['segment_id'] in segs:
            db[r['segment_id']] = r
    praw = {}
    for ln in open(a.p_masks):
        d = json.loads(ln)
        praw[d['result_id']] = d['raw']
    blobs = json.load(open(a.blob_contours))
    frames = collections.OrderedDict()
    n_nomask = 0
    for r in rows:
        st = r['set']
        box = [int(round(float(r[k]))) for k in ('x', 'y', 'w', 'h')]
        d = {'det_id': r['det_id'], 'set': st, 'result_id': r['result_id'], 'verdict': r['verdict'], 'type_final': r['type_final'],
             'box': box, 'score': r['score'], 'model_cls': int(r['cls']), 'object_id': r['object_id'], 'object_name': r['object_name'],
             'spot_id': r['spot_id'], 'praw': [], 'blob': (blobs.get(r['det_id']) or {}).get('cont')}
        if st in 'OF':
            g = db[r['segment_id']]
            bb = [int(v) for v in g['bbox'].strip('{}').split(',')]
            assert bb == box, (r['det_id'], bb, box)
            d['db_box'], d['rle'] = bb, g['mask_rle']
        else:
            if r['result_id'] not in praw:
                n_nomask += 1
            d['praw'] = praw.get(r['result_id'], [])
        key = (st, r['result_id'])
        if key not in frames:
            frames[key] = {'path': r['frame_path'], 'dets': [], 'meta': r}
        frames[key]['dets'].append(d)
    n_merged = 0
    for f in frames.values():
        f['dets'] = merge_dups(f['dets'], a.dup_iou)
        n_merged += sum(len(d.get('dups', [])) for d in f['dets'])
    print(f'검출 {len(rows)} (P 재추론 없는 프레임의 검출 {n_nomask}), (세트, 프레임) {len(frames)}, 중복으로 묶인 검출 {n_merged}', flush=True)
    jobs, per_set = [], collections.Counter()
    for (st, rid), f in frames.items():
        per_set[st] += 1
        if a.limit and per_set[st] > a.limit:
            continue
        verdict = 'over' if any(d['verdict'] == 'over' for d in f['dets']) else 'defect'
        jobs.append((st, rid, f['path'], f['dets'], out, FOLDERS[(verdict, st)]))
    cfg = {'scale': a.scale, 'margin': a.margin, 'align': a.align, 'det_win': a.det_win, 'db_fill_min': a.db_fill_min,
           'blob_cover_min': a.blob_cover_min, 'blob_iou_min': a.blob_iou_min, 'image': a.image}
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.masking_robot, a.masking_fixed, cfg)) as ex:
        for k, res in enumerate(ex.map(_job, jobs, chunksize=2)):
            if 'error' in res:
                print(res['error'], flush=True)
                continue
            results.append(res)
            if (k + 1) % 100 == 0:
                print(f'  {k + 1}/{len(jobs)} {time.time() - t0:.0f}s', flush=True)

    # 같은 프레임이 다른 세트에도 있으면 also_in (상대 폴더/stem)
    by_rid = collections.defaultdict(list)
    for res in results:
        for w in res['windows']:
            by_rid[res['result_id']].append((res['set'], f"{res['folder']}/{w['stem']}"))
    man = collections.defaultdict(list)
    win_csv, lab_csv = [], []
    shape_cnt, cls_cnt, src_cnt = collections.Counter(), collections.Counter(), collections.Counter()
    for res in results:
        st, rid, fd = res['set'], res['result_id'], res['folder']
        meta = frames[(st, rid)]['meta']
        fp = frames[(st, rid)]['path']
        also = ';'.join(p for s, p in by_rid[rid] if s != st)
        for w in res['windows']:
            labs = w['labs']
            code = pick_code(w['prim'], type_total)
            over_t = sorted({l_['type_final'] for l_ in labs if l_['verdict'] == 'over'})
            def_t = sorted({l_['type_final'] for l_ in labs if l_['verdict'] == 'defect'})
            dev = meta['tasker'].replace('_tasker', '') if st != 'F' else meta['device']
            source = (f"{SETS[st][1]} | " + ' | '.join(x for x in (('과검 ' + ','.join(over_t)) if over_t else '', ('정탐 ' + ','.join(def_t)) if def_t else '') if x)
                      + f" | {meta['object_name']} {dev} s{meta['shot']}")
            classes = sorted({l_['cls_id'] for l_ in labs})
            types = '+'.join(sorted({l_['type_final'] for l_ in labs}))
            det_ids = ';'.join(';'.join(x for x in (l_['det_id'], l_.get('merged', '')) if x) for l_ in labs)
            row = dict(stem=w['stem'], source=source, code=code, n_inst=len(labs), classes='+'.join(NAMES[c] for c in classes),
                       width=w['width'], height=w['height'], frame=rid, x=w['x'], y=w['y'], w=w['w'], h=w['h'], scale=a.scale, n_mask=w['n_mask'],
                       part=fd, set=st, result_id=rid, win_src=w['win_src'], n_over=w['n_over'], n_defect=w['n_defect'], types=types, det_ids=det_ids,
                       also_in=also, object_id=meta['object_id'], object_name=meta['object_name'], tasker=meta['tasker'], device=meta['device'],
                       shot=meta['shot'], captured_at_local=meta['captured_at_local'])
            man[fd].append(row)
            win_csv.append(dict(row, folder=fd, group=SETS[st][0], frame_path=fp, n_label=w['n_label']))
            for l_ in labs:
                m = l_['met']
                bx, by, bw, bh = l_['box']
                lab_csv.append(dict(folder=fd, stem=w['stem'], line=l_['line'], det_id=l_['det_id'], merged_det_ids=l_.get('merged', ''), set=st,
                                    result_id=rid, verdict=l_['verdict'],
                                    type_final=l_['type_final'], cls_id=l_['cls_id'], cls_name=NAMES[l_['cls_id']], cls_src=l_['cls_src'],
                                    shape_src=l_['shape_src'] + l_['shape_tag'], shape_note=l_['shape_note'],
                                    match_iou=l_['match_iou'], match_score=l_['match_score'],
                                    primary=l_['primary'], clip_frac=l_['clip_frac'], bx=bx, by=by, bw=bw, bh=bh, area_px=round(m['area'], 1),
                                    maxside=round(m['maxside'], 1), thick=round(m['thick'], 1), elong=round(m['elong'], 2), score=l_['score'],
                                    model_cls=l_['model_cls'], object_id=l_['object_id'], object_name=l_['object_name'], spot_id=l_['spot_id']))
                if l_['primary']:
                    shape_cnt[(st, l_['shape_src'] + l_['shape_tag'], re.sub(r'[0-9.]+', '', l_['shape_note']))] += 1
                    cls_cnt[(fd, NAMES[l_['cls_id']])] += 1
                    src_cnt[(st, l_['cls_src'])] += 1
    man_fields = ['stem', 'source', 'code', 'n_inst', 'classes', 'width', 'height', 'frame', 'x', 'y', 'w', 'h', 'scale', 'n_mask', 'part',
                  'set', 'result_id', 'win_src', 'n_over', 'n_defect', 'types', 'det_ids', 'also_in', 'object_id', 'object_name', 'tasker',
                  'device', 'shot', 'captured_at_local']
    onnx = {'O': a.masking_robot, 'P': a.masking_robot, 'F': a.masking_fixed}
    for (verdict, st), fd in FOLDERS.items():
        root = os.path.join(out, fd)
        _write(os.path.join(root, 'manifest.csv'), man_fields, sorted(man[fd], key=lambda r: (r['code'], r['stem'])))
        y = {'path': root, 'train': 'images', 'val': 'images', 'names': {i: n for i, n in enumerate(NAMES)},
             'images': f'프레임의 패턴 창(bbox±{a.margin}, align {a.align})을 {a.scale} 배로 줄인 '
                       + ('v5 전처리 흑백 (기존 전수 검수 창과 같은 형식)' if a.image == 'v5' else '원본 흑백 (전처리 없음)')
                       + ('. 고정식은 현장 입력(crop_static 1344 → 480)과 다르다 — 검수용' if st == 'F' else ''),
             'window': {'margin': a.margin, 'align': a.align, 'scale': a.scale, 'det_win': a.det_win, 'masking_onnx': onnx[st],
                        'masking_onnx_md5': mp.md5(onnx[st])},
             'preprocess': PREPROCESS_PARAMS if a.image == 'v5' else None,
             'labels': '처음 라벨(자동, 검수 전): 과검 → not_defect, 정탐 → 4범주. 모양·클래스 출처는 ../labels.csv (shape_src, cls_src)',
             'set': st, 'group': f'{"not_defect" if verdict == "over" else "defect"}_{SETS[st][0]}', 'source_index': os.path.abspath(a.index)}
        with open(os.path.join(root, 'dataset.yaml'), 'w', encoding='utf-8') as f:
            yaml.safe_dump(y, f, allow_unicode=True, sort_keys=False)
        with open(os.path.join(root, 'review_state.json'), 'w') as f:
            f.write('{}')
    win_fields = ['folder', 'stem', 'set', 'group', 'result_id', 'frame_path', 'x', 'y', 'w', 'h', 'width', 'height', 'scale', 'win_src', 'n_mask',
                  'n_label', 'n_over', 'n_defect', 'code', 'types', 'det_ids', 'also_in', 'object_id', 'object_name', 'tasker', 'device', 'shot',
                  'captured_at_local']
    lab_fields = ['folder', 'stem', 'line', 'det_id', 'merged_det_ids', 'set', 'result_id', 'verdict', 'type_final', 'cls_id', 'cls_name', 'cls_src',
                  'shape_src', 'shape_note', 'match_iou', 'match_score', 'primary', 'clip_frac', 'bx', 'by', 'bw', 'bh', 'area_px', 'maxside', 'thick', 'elong', 'score',
                  'model_cls', 'object_id', 'object_name', 'spot_id']
    _write(os.path.join(out, 'windows.csv'), win_fields, sorted(win_csv, key=lambda r: (r['folder'], r['stem'])))
    _write(os.path.join(out, 'labels.csv'), lab_fields, sorted(lab_csv, key=lambda r: (r['folder'], r['stem'], int(r['line']))))

    if a.raw_links:
        rd = os.path.join(os.path.abspath(a.raw_links), 'images')
        os.makedirs(rd, exist_ok=True)
        n_link = 0
        for (st, rid), f in frames.items():
            dst = os.path.join(rd, f'{rid}.png')
            if not os.path.exists(dst) and rid in by_rid:
                os.link(f['path'], dst)
                n_link += 1
        print(f'원본 하드링크 {n_link} → {rd}')

    print(f'\n완료 {time.time() - t0:.0f}s')
    print('폴더별 창 / 라벨(주 배정) / 라벨(전체):')
    for fd in FOLDERS.values():
        nl = sum(1 for r in lab_csv if r['folder'] == fd)
        npr = sum(1 for r in lab_csv if r['folder'] == fd and r['primary'] == 1)
        print(f'  {fd}: 창 {len(man[fd])}, 프레임 {len({r["frame"] for r in man[fd]})}, 주 라벨 {npr}, 전체 라벨 {nl}, '
              + ', '.join(f'{c} {cls_cnt[(fd, c)]}' for c in NAMES if cls_cnt[(fd, c)]))
    print('모양 출처 (주 배정):', dict(sorted(shape_cnt.items())))
    print('클래스 출처 (주 배정):', dict(sorted(src_cnt.items())))
    print('창 출처:', dict(collections.Counter((r['set'], r['win_src']) for r in win_csv)))


if __name__ == '__main__':
    main()
