#!/usr/bin/env python3
"""결함 폴리곤이 패턴 가장자리의 밝은 가는 선(경계선)에 닿았는지 본다 — 재확인 후보 선별용.

기준표(SL_defects/docs/label_criteria_20261123.md §2 ①)의 "경계선 위 결함 → streak" 은 눈으로 정한다.
여기서는 검수자가 다시 볼 후보만 고른다 (merge_review_parts.py 의 chk_edge). 범주를 자동으로 바꾸는 데 쓰지 않는다.

방법 (전부 원본 px): 창의 국소 z-score 영상에서 헤시안 능선으로 긴 밝은 선을 찾고, 폴리곤이 그 선에 닿았으며
선이 폴리곤 밖으로 길게 이어지면 후보다. 패턴 안의 가는 줄무늬를 줄이려고 선 양쪽 밝기 계단이 있거나 패턴 가장자리 근처인 것만 남긴다.
수치는 판독 정답(streak ↔ waterstain 불일치 163건 중 경계선 위 91건)을 모두 잡도록 정했다.

    maps = window_maps(원본 그레이 창)            # 창마다 한 번. maps['w'] 는 pattern_weight 의 w
    on_edge_line(maps, 원본 px 폴리곤) -> bool
"""
import cv2
import numpy as np

from preprocess_dataset import pattern_weight

PAD, TOUCH = 120, 6                                   # 폴리곤 둘레에서 보는 범위, 능선에 닿았다고 보는 거리
RIDGE_LO, RIDGE_HI, RIDGE_MIN_LEN, RIDGE_MAX_W = 0.08, 0.16, 100, 20
STEP_SIGMA = 8.0
RULE = dict(ridge_in=8, ridge_ext=80,                 # 능선에 8px 이상 닿고, 그 능선이 폴리곤 밖으로 80px 이상 이어짐
            step=0.05, w_min=0.97, sd50=80)           # 그리고 셋 중 하나: 밝기 계단 ≥ 0.05 / 폴리곤 안 w 최소 < 0.97 / w ≥ 0.5 윤곽까지 ≤ 80px


def _ridge_strength(z, sigmas=(2.0, 3.5)):
    """밝은 능선 세기. 계단 가장자리는 기울기 항으로, 점은 둘째 고유값으로 뺀다."""
    best = np.zeros_like(z)
    for s in sigmas:
        g = cv2.GaussianBlur(z, (0, 0), s)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8
        gxx = cv2.Sobel(gx, cv2.CV_32F, 1, 0, ksize=3) / 8
        gyy = cv2.Sobel(gy, cv2.CV_32F, 0, 1, ksize=3) / 8
        gxy = cv2.Sobel(gx, cv2.CV_32F, 0, 1, ksize=3) / 8
        half = np.sqrt(((gxx - gyy) / 2) ** 2 + gxy ** 2)
        l1, l2 = (gxx + gyy) / 2 - half, (gxx + gyy) / 2 + half
        best = np.maximum(best, (-l1 - np.maximum(-l2, 0)) * s * s - np.sqrt(gx * gx + gy * gy) * s)
    return np.maximum(best, 0)


def window_maps(im, outside_floor=6.0, inside_floor=2.0):
    """원본 px 그레이 창 → dict(w 패턴 가중, ridge_lab 긴 능선 라벨, ridge_len·ridge_area·ridge_step 능선별 값, step 밝기 계단)."""
    x = im.astype(np.float32)
    m, v, sn_loc, w = pattern_weight(im)
    floor = outside_floor + (inside_floor - outside_floor) * w
    r = _ridge_strength(np.clip((x - m) / np.sqrt(v + (floor * sn_loc) ** 2), -3, 3))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate((r >= RIDGE_LO).astype(np.uint8), np.ones((3, 3), np.uint8)), connectivity=8)
    g = cv2.GaussianBlur(x, (0, 0), STEP_SIGMA)
    step = STEP_SIGMA * np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8) / (g + 2.0)
    out = np.zeros(lab.shape, np.int32)
    lens, areas, steps = [0.0], [0], [0.0]
    for i in range(1, n):
        x0, y0, bw, bh, area = stats[i]
        if max(bw, bh) < RIDGE_MIN_LEN * 0.7 or area / max(np.hypot(bw, bh), 1.0) > RIDGE_MAX_W:
            continue
        sub = lab[y0:y0 + bh, x0:x0 + bw] == i
        if r[y0:y0 + bh, x0:x0 + bw][sub].max() < RIDGE_HI:
            continue
        ys, xs = np.nonzero(sub)
        (_, _), (rw, rh), _ = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
        if max(rw, rh) < RIDGE_MIN_LEN:
            continue
        out[y0:y0 + bh, x0:x0 + bw][sub] = len(lens)
        lens.append(float(max(rw, rh)))
        areas.append(int(area))
        steps.append(float(np.median(step[y0:y0 + bh, x0:x0 + bw][sub])))
    return dict(w=w, ridge_lab=out, ridge_len=np.array(lens), ridge_area=np.array(areas), ridge_step=np.array(steps), step=step)


def edge_features(maps, poly):
    """폴리곤(원본 px) → dict(ridge_in 닿은 능선 px, ridge_ext 능선이 폴리곤 밖으로 이어진 길이, step 밝기 계단, w_min, sd50)."""
    wmap = maps['w']
    hh, ww = wmap.shape[:2]
    pts = np.asarray(poly, np.float32)
    x0, y0 = np.maximum(np.floor(pts.min(0)).astype(int) - PAD, 0)
    x1, y1 = np.minimum(np.ceil(pts.max(0)).astype(int) + PAD + 1, [ww, hh])
    f = dict(ridge_in=0, ridge_ext=0.0, step=0.0, w_min=1.0, sd50=float(PAD))
    if x1 <= x0 or y1 <= y0:
        return f
    mk = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(mk, [np.round(pts - [x0, y0]).astype(np.int32)], 1)
    if not mk.any():
        q = np.clip(np.round(pts - [x0, y0]).astype(int), 0, [x1 - x0 - 1, y1 - y0 - 1])
        mk[q[:, 1], q[:, 0]] = 1
    mb = mk.astype(bool)
    wc = wmap[y0:y1, x0:x1]
    f['w_min'] = float(wc[mb].min())
    d = cv2.distanceTransform(1 - mk, cv2.DIST_L2, 5)             # 폴리곤까지 거리
    inside = wc >= 0.5                                            # w ≥ 0.5 윤곽까지 부호 거리: > 0 전체가 안, 0 걸침, < 0 전체가 밖
    n_in = int(inside[mb].sum())
    if 0 < n_in < int(mb.sum()):
        sd = 0.0
    elif n_in:
        sd = float(d[~inside].min()) if not inside.all() else float(PAD)
    else:
        sd = -float(d[inside].min()) if inside.any() else -float(PAD)
    f['sd50'] = float(np.clip(sd, -PAD, PAD))
    lab = maps['ridge_lab'][y0:y1, x0:x1]
    near = (lab > 0) & (d <= TOUCH)
    if near.any():
        f['ridge_in'] = int(near.sum())
        ids = np.unique(lab[near])
        best = -1.0
        for i in ids:                                             # 닿은 능선 중 폴리곤 밖으로 가장 길게 이어진 것
            ext = maps['ridge_len'][i] * (1.0 - (near & (lab == i)).sum() / max(maps['ridge_area'][i], 1))
            if ext > best:
                best, f['ridge_ext'], f['step'] = ext, float(ext), float(maps['ridge_step'][i])
        loc = (d <= 40) & np.isin(lab, ids)
        f['step'] = max(f['step'], float(np.median(maps['step'][y0:y1, x0:x1][loc])))
    return f


def on_edge_line(maps, poly, rule=RULE):
    f = edge_features(maps, poly)
    return bool(f['ridge_in'] >= rule['ridge_in'] and f['ridge_ext'] >= rule['ridge_ext']
                and (f['step'] >= rule['step'] or f['w_min'] < rule['w_min'] or f['sd50'] <= rule['sd50']))
