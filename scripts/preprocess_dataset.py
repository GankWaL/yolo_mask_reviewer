#!/usr/bin/env python3
"""검수·학습 데이터셋의 이미지에 밝기·줄무늬 정규화 전처리를 적용한 사본 폴더를 만든다 (라벨·manifest·dataset.yaml 은 복사).

전처리(v5, 2026-10-21; v3 는 SL_defects/docs/label_criteria_analysis_20261020.md §5c):
  ch0 국소 z-score   : (x − 국소평균σ25) / sqrt(국소분산 + (잡음바닥·패치별 센서잡음)²)  → 프레임·띠 밝기 차이 제거
  ch1 top-hat        : 줄무늬 방향 61px 선형 SE 와 원형 41px SE 의 opening 중 큰 쪽을 배경으로 뺀 밝은 작은 구조 (/국소 std)
  ch2 black-hat      : 같은 방식의 어두운 작은 구조
  패턴 가중 w (0\~1, 연속): 변조 비율 r = 국소 std / 센서잡음 을 r0(1.5)→0, r1(4)→1 로 펴고 어두운 곳(국소평균 < 12)은 0. 패턴에 둘러싸인 구멍
  (큰 결함이 줄무늬를 지운 자리, w>0.5 를 101px 닫은 뒤 테두리에 닿지 않는 구멍)은 w=1. 마지막에 σ25 블러.
  잡음 바닥 = outside_floor(6) 과 inside_floor(2) 를 w 로 보간한 값 × 센서잡음, hat 은 w 를 곱한다 → 줄무늬가 약해지는 곳은 점진적으로 조용해질 뿐
  경계선이 없다. v3 의 임계값 유효마스크 + 볼록 껍질은 제품 옆 배경을 끌어들여 잡음 알갱이 덩어리를 만들고, 대비가 약한 패치에서는 패턴 조각 사이에
  "벽"(경계선)을 남겨 v4(닫힘+페더)를 거쳐 v5 에서 마스크 자체를 없앴다.
출력 --mode gray  : 128 + 40·z + 60·(top-hat − black-hat)  한 장 흑백 (육안 검수용, 기본)
     --mode 3ch   : B=top-hat, G=z-score, R=black-hat  3채널 PNG (학습 입력용)

python scripts/preprocess_dataset.py DS --out OUT [--mode gray|3ch] [--workers 10]
"""
import argparse
import os
import shutil
from multiprocessing import Pool

import cv2
import numpy as np
import yaml


def _orientation(x):
    gx = cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), 8).sum()
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), 8).sum()
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), 8).sum()
    return np.degrees(0.5 * np.arctan2(2 * jxy, jxx - jyy)) + 90  # 줄무늬 진행 방향


def _line_se(length, angle):
    k = np.zeros((length, length), np.uint8)
    c = length // 2
    a = np.radians(angle)
    for t in np.linspace(-c, c, 2 * length):
        k[np.clip(int(round(c + t * np.sin(a))), 0, length - 1), np.clip(int(round(c + t * np.cos(a))), 0, length - 1)] = 1
    return cv2.dilate(k, np.ones((3, 3), np.uint8))


def pattern_weight(im, sigma=25, valid_mean=12.0, r0=1.5, r1=4.0, hole_close=101, w_sigma=25):
    """8비트 그레이 → (m 국소평균, v 국소분산, sn_loc 센서잡음, w 패턴 가중 0\~1). preprocess_v5 의 앞부분이며 패턴 안/밖 판정에도 쓴다."""
    x = im.astype(np.float32)
    m = cv2.GaussianBlur(x, (0, 0), sigma)
    bright = m > valid_mean
    hp = x - cv2.GaussianBlur(x, (0, 0), 1.5)
    r = hp[bright] if bright.sum() > 1000 else hp.ravel()
    sn = 1.4826 * np.median(np.abs(r - np.median(r))) + 0.5
    mref = max(float(np.median(m[bright])) if bright.sum() > 1000 else float(m.mean()), 1.0)
    sn_loc = sn * np.sqrt(np.maximum(m, 1.0) / mref)
    v = cv2.GaussianBlur((x - m) ** 2, (0, 0), sigma)
    # 패턴 가중: 변조 비율 r0→0, r1→1, 어두운 곳 0
    w = np.clip((np.sqrt(v) / sn_loc - r0) / (r1 - r0), 0, 1) * np.clip((m - valid_mean) / valid_mean, 0, 1)
    # 패턴에 둘러싸인 구멍(큰 결함이 줄무늬를 지운 자리)은 패턴으로
    vm = (w > 0.5).astype(np.uint8)
    kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (hole_close, hole_close))
    vmc = cv2.morphologyEx(vm, cv2.MORPH_CLOSE, kc)
    h, wd = vm.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats((1 - vmc).astype(np.uint8), connectivity=4)
    for i in range(1, n):
        x0, y0, bw, bh_ = stats[i, :4]
        if x0 > 0 and y0 > 0 and x0 + bw < wd and y0 + bh_ < h:
            w[lab == i] = 1
    w = cv2.GaussianBlur(w.astype(np.float32), (0, 0), w_sigma)
    return m, v, sn_loc, w


def preprocess_v5(im, sigma=25, line=61, disk=41, denoise=1.2, valid_mean=12.0, r0=1.5, r1=4.0, outside_floor=6.0, inside_floor=2.0,
                  hole_close=101, w_sigma=25):
    """8비트 그레이 → (z, top-hat, black-hat, w). z 는 ±3, hat 은 0\~4, w 는 패턴 가중 0\~1."""
    x = im.astype(np.float32)
    m, v, sn_loc, w = pattern_weight(im, sigma, valid_mean, r0, r1, hole_close, w_sigma)
    floor = outside_floor + (inside_floor - outside_floor) * w
    s = np.sqrt(v + (floor * sn_loc) ** 2)
    z = np.clip((x - m) / s, -3, 3)
    d = cv2.GaussianBlur(x, (0, 0), denoise)
    se_l = _line_se(line, _orientation(x))
    se_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (disk, disk))
    op = np.maximum(cv2.morphologyEx(d, cv2.MORPH_OPEN, se_l), cv2.morphologyEx(d, cv2.MORPH_OPEN, se_c))
    cl = np.minimum(cv2.morphologyEx(d, cv2.MORPH_CLOSE, se_l), cv2.morphologyEx(d, cv2.MORPH_CLOSE, se_c))
    wh = np.clip((d - op) / s, 0, 4) * w
    bh = np.clip((cl - d) / s, 0, 4) * w
    return z, wh, bh, w


PREPROCESS_PARAMS = {'version': 'v5', 'sigma': 25, 'line_se': 61, 'disk_se': 41, 'denoise': 1.2, 'valid_mean': 12, 'r0': 1.5, 'r1': 4.0,
                     'outside_floor': 6.0, 'inside_floor': 2.0, 'hole_close': 101, 'w_sigma': 25}


def to_gray(z, wh, bh):
    return np.clip(128 + 40 * z + 60 * (wh - bh), 0, 255).astype(np.uint8)


def to_3ch(z, wh, bh):
    return cv2.merge([(wh / 4 * 255).astype(np.uint8), ((z + 3) / 6 * 255).astype(np.uint8), (bh / 4 * 255).astype(np.uint8)])


def _work(args):
    src, dst, mode, overwrite = args
    if os.path.exists(dst) and not overwrite:
        return 0
    im = cv2.imread(src, cv2.IMREAD_GRAYSCALE)
    if im is None:
        return 0
    z, wh, bh, _ = preprocess_v5(im)
    out = to_gray(z, wh, bh) if mode == 'gray' else to_3ch(z, wh, bh)
    tmp = dst + '.tmp.png'
    cv2.imwrite(tmp, out)
    os.replace(tmp, dst)  # 하드링크 끊김 보장 (새 파일)
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset')
    ap.add_argument('--out', required=True)
    ap.add_argument('--mode', choices=['gray', '3ch'], default='gray')
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--overwrite', action='store_true', help='이미 있는 출력 이미지도 다시 만든다 (새 파일로 교체 → 하드링크는 끊긴다)')
    a = ap.parse_args()
    root = os.path.abspath(os.path.expanduser(a.dataset))
    out = os.path.abspath(os.path.expanduser(a.out))
    os.makedirs(os.path.join(out, 'images'), exist_ok=True)
    img_dir = os.path.join(root, 'images')
    names = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')))
    jobs = [(os.path.join(img_dir, f), os.path.join(out, 'images', os.path.splitext(f)[0] + '.png'), a.mode, a.overwrite) for f in names]
    with Pool(a.workers) as p:
        n = sum(p.imap_unordered(_work, jobs, chunksize=4))
    if os.path.isdir(os.path.join(root, 'labels')):
        if os.path.isdir(os.path.join(out, 'labels')):
            shutil.rmtree(os.path.join(out, 'labels'))
        shutil.copytree(os.path.join(root, 'labels'), os.path.join(out, 'labels'))
    for f in ('manifest.csv', 'frames.csv', 'review_state.json'):
        if os.path.exists(os.path.join(root, f)):
            shutil.copy2(os.path.join(root, f), os.path.join(out, f))
    yp = os.path.join(root, 'dataset.yaml')
    y = yaml.safe_load(open(yp, encoding='utf-8')) or {} if os.path.exists(yp) else {}
    y['path'] = out
    y['preprocessed_from'] = root
    y['preprocess'] = dict(PREPROCESS_PARAMS, mode=a.mode, gray_formula='128 + 40*z + 60*(tophat - blackhat)' if a.mode == 'gray' else None,
                           doc='SL_defects/docs/label_criteria_analysis_20261020.md §5c (v3), v5 변경은 preprocess_dataset.py 머리말')
    with open(os.path.join(out, 'dataset.yaml'), 'w', encoding='utf-8') as f:
        yaml.safe_dump(y, f, allow_unicode=True, sort_keys=False)
    print(f'{out}: {n} 장 처리 (전체 {len(names)}), mode={a.mode}')


if __name__ == '__main__':
    main()
