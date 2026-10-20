#!/usr/bin/env python3
"""검수·학습 데이터셋의 이미지에 밝기·줄무늬 정규화 전처리를 적용한 사본 폴더를 만든다 (라벨·manifest·dataset.yaml 은 복사).

전처리(v3, 2026-10-20 SL_defects/docs/label_criteria_analysis_20261020.md §5c):
  ch0 국소 z-score   : (x − 국소평균σ25) / sqrt(국소분산 + 패치별 센서잡음²)  → 프레임·띠 밝기 차이 제거
  ch1 top-hat        : 줄무늬 방향 61px 선형 SE 와 원형 41px SE 의 opening 중 큰 쪽을 배경으로 뺀 밝은 작은 구조 (/국소 std)
  ch2 black-hat      : 같은 방식의 어두운 작은 구조
  패턴 밖(국소평균 < 12 이거나 줄무늬 변조 = 국소 std 가 센서잡음의 2.5배 미만) 은 중립값. 유효 마스크는 25px 열림·닫힘 뒤 패턴 성분마다 볼록 껍질로 채움(큰 결함이 줄무늬를 지운 자리 보존).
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


def preprocess_v3(im, sigma=25, line=61, disk=41, denoise=1.2, valid_mean=12.0, valid_mod=2.5):
    """8비트 그레이 → (z, top-hat, black-hat, valid). z 는 ±3, hat 은 0\~4 범위."""
    x = im.astype(np.float32)
    m = cv2.GaussianBlur(x, (0, 0), sigma)
    valid = m > valid_mean
    hp = x - cv2.GaussianBlur(x, (0, 0), 1.5)
    r = hp[valid] if valid.sum() > 1000 else hp.ravel()
    sn = 1.4826 * np.median(np.abs(r - np.median(r))) + 0.5
    mref = max(float(np.median(m[valid])) if valid.sum() > 1000 else float(m.mean()), 1.0)
    sn_loc = sn * np.sqrt(np.maximum(m, 1.0) / mref)
    v = cv2.GaussianBlur((x - m) ** 2, (0, 0), sigma)
    s = np.sqrt(v + sn_loc ** 2)
    z = np.clip((x - m) / s, -3, 3)
    # 유효 영역 = 밝고 + 줄무늬 변조가 잡음보다 뚜렷한 곳. 작은 구멍·섬은 25px 열림·닫힘으로 정리
    vm = (valid & (np.sqrt(v) > valid_mod * sn_loc)).astype(np.uint8)
    k25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    vm = cv2.morphologyEx(cv2.morphologyEx(vm, cv2.MORPH_OPEN, k25), cv2.MORPH_CLOSE, k25)
    # 큰 결함이 줄무늬를 지운 자리는 변조가 낮아 빠진다 → 패턴 영역(큰 성분)마다 볼록 껍질로 채운다
    n, lab, stats, _ = cv2.connectedComponentsWithStats(vm, connectivity=8)
    hull = np.zeros_like(vm)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 0.002 * vm.size:
            pts = cv2.findNonZero((lab == i).astype(np.uint8))
            cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
    valid = hull > 0 if hull.any() else vm > 0
    d = cv2.GaussianBlur(x, (0, 0), denoise)
    se_l = _line_se(line, _orientation(x))
    se_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (disk, disk))
    op = np.maximum(cv2.morphologyEx(d, cv2.MORPH_OPEN, se_l), cv2.morphologyEx(d, cv2.MORPH_OPEN, se_c))
    cl = np.minimum(cv2.morphologyEx(d, cv2.MORPH_CLOSE, se_l), cv2.morphologyEx(d, cv2.MORPH_CLOSE, se_c))
    wh = np.clip((d - op) / s, 0, 4)
    bh = np.clip((cl - d) / s, 0, 4)
    z[~valid] = 0
    wh[~valid] = 0
    bh[~valid] = 0
    return z, wh, bh, valid


def to_gray(z, wh, bh):
    return np.clip(128 + 40 * z + 60 * (wh - bh), 0, 255).astype(np.uint8)


def to_3ch(z, wh, bh):
    return cv2.merge([(wh / 4 * 255).astype(np.uint8), ((z + 3) / 6 * 255).astype(np.uint8), (bh / 4 * 255).astype(np.uint8)])


def _work(args):
    src, dst, mode = args
    if os.path.exists(dst):
        return 0
    im = cv2.imread(src, cv2.IMREAD_GRAYSCALE)
    if im is None:
        return 0
    z, wh, bh, _ = preprocess_v3(im)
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
    a = ap.parse_args()
    root = os.path.abspath(os.path.expanduser(a.dataset))
    out = os.path.abspath(os.path.expanduser(a.out))
    os.makedirs(os.path.join(out, 'images'), exist_ok=True)
    img_dir = os.path.join(root, 'images')
    names = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')))
    jobs = [(os.path.join(img_dir, f), os.path.join(out, 'images', os.path.splitext(f)[0] + '.png'), a.mode) for f in names]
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
    y['preprocess'] = {'version': 'v3', 'mode': a.mode, 'sigma': 25, 'line_se': 61, 'disk_se': 41, 'denoise': 1.2, 'valid_mean': 12, 'valid_mod': 2.5,
                       'gray_formula': '128 + 40*z + 60*(tophat - blackhat)' if a.mode == 'gray' else None,
                       'doc': 'SL_defects/docs/label_criteria_analysis_20261020.md §5c'}
    with open(os.path.join(out, 'dataset.yaml'), 'w', encoding='utf-8') as f:
        yaml.safe_dump(y, f, allow_unicode=True, sort_keys=False)
    print(f'{out}: {n} 장 처리 (전체 {len(names)}), mode={a.mode}')


if __name__ == '__main__':
    main()
