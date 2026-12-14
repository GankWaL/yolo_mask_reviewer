#!/usr/bin/env python3
"""결함 인스턴스(검수 확정 라벨)마다 모델의 neck 특징을 뽑아 클래스별 2차원 군집도(t-SNE·UMAP)를 그린다 (2026-12-10, 2026-12-12 확장).

하위 명령
  extract   검수 폴더들의 ok 창 인스턴스 → 모델 입력 크롭 → 헤드 직전 neck 특징(P3/P4/P5) → OUT/features.npz, 이어서 embed 까지.
  embed     features.npz → 표준화 → PCA(최대 50) → t-SNE·UMAP → OUT/{embed.csv, metrics.csv, cluster_tsne.png, cluster_umap.png}
            (seed·perplexity·색 열만 바꿔 다시 그릴 때). RUN/embed.csv 에 annotate 로 붙인 열이 있으면 그대로 옮긴다.
  annotate  OUT/embed.csv 에 열을 붙인다 (--meta CSV 의 열, --split-yaml 학습 yaml 기준 split 열). 추출은 다시 하지 않는다.
  metrics   --subset 열=값 마다 그 부분집합만으로 다시 센 OUT/metrics_<열>_<값>.csv (이웃도 부분집합 안에서).
  html      여러 run 의 embed.csv → 한 화면 비교 cluster.html (격자, 버튼으로 t-SNE/UMAP 전환, --color 열로 색; plotly.js 를 파일 안에 넣어 인터넷 없이 열림).
  summary   여러 run 의 metrics*.csv → 한 md 표 (모델 × 클래스, knn_same·knn_same_xobj·silhouette, 부분집합 표 포함).

입력 (--src [이름=]경로, 여러 개): yolo_mask_reviewer 검수 폴더 (images/<stem>.png = 원본 프레임 창을 width×height 로 줄인 흑백, manifest.csv 의
frame·x·y·w·h·width·height·also_in(·object_id), labels_reviewed/<stem>.txt 있으면 그것 아니면 labels/<stem>.txt 가 라벨, YOLO seg 창 기준 정규화).
  - 판정: manifest 에 status 열이 있으면 그것, 없으면 review_state.json 의 status. ok 창만 쓴다. --any-status 면 판정과 관계없이 모든 창
    (검수 전 자동 라벨 폴더 — review_state.json 이 {} — 용).
  - also_in 으로 짝지은 같은 창(O·P)은 한쪽만: P 쪽이 ok 면 P, 아니면 O. (짝 폴더가 --src 에 없으면 그대로 둔다)
  - 출처(src)·세트(set): 이름 없이 주면 src = 폴더 이름, set = stem 첫 글자(O/F/P). `이름=경로` 로 주면 src = set = 이름 (lab 처럼 stem 이 O_/F_/P_ 가 아닌 폴더용).
  - --limit N: 위 순서(폴더 순 → stem 순 → 줄 순)로 앞에서 N 개만 (시험용).
  - features.npz·embed.csv 에 folder(폴더 이름)·frame·object_id(manifest 에 있으면)를 같이 둔다.

모델 (--model 이름=경로) 과 입력 조건 — 인스턴스마다 자국(폴리곤 래스터) 무게중심을 가운데로 한 크롭을 모델 입력으로 만든다.
  .pt   (p23 방식): 창 그림에서 --crop(기본 640) 창 px 크롭, 학습 타일(make_window_tiles.py) 규칙 — 창이 crop 이상인 축은
        자국을 가운데로 하되 창 안으로 밀고, crop 보다 작은 축만 0 에서 시작해 오른쪽·아래를 0 으로 채운다.
        --imgsz(기본 640)와 다르면 INTER_LINEAR 로 맞춘다.
        0~1 로 나눠 3채널로 넣고 모델 안 전처리 층(FringeNormalizeLayer 등, 체크포인트 설정 그대로)을 거친다. ultralytics predict 처럼 fuse, eval, FP32.
        --src-scale 이름=S (--raw 필요): 그 출처의 창 그림은 images/<stem>.png 대신 원본 프레임(--raw/<frame>.png)의 x·y·w·h 를
        make_window_tiles.py --scale 규칙(각 변 max(32, round(변·S/32)·32), INTER_AREA)으로 줄여 만든다. 고정식을 1.0 배로 학습한 모델
        (fmix10 계열)에 F 인스턴스를 학습 배율로 넣을 때. 라벨은 정규화 좌표라 그대로 쓴다.
  .onnx (rov 방식): 원본 프레임(--raw/<frame>.png)에서 --crop(기본 896) 프레임 px 크롭, 프레임 밖은 0 → --imgsz(기본 448) 로 INTER_LINEAR 축소
        → /255 → 3채널 (scripts/eval_defects.py OnnxDetector 와 같은 식). onnxruntime CPU.
특징: 검출 헤드가 받는 세 스케일 neck 출력(P3 stride 8, P4 16, P5 32)에서 자국 폴리곤 마스크(입력 해상도로 그린 뒤 INTER_AREA 로
특징맵 해상도로 줄인 가중치)로 가중 평균한 벡터. 마스크가 하나도 그려지지 않으면 무게중심 위치를 쌍선형 보간. 스케일별 L2 정규화 후 이어 붙임.
  .pt   헤드(model.model[-1]) 의 입력 층 번호(.f) 에 forward hook.
  .onnx 스케일별 헤드 출력(rank 4, Concat) 의 입력 가지들이 공통으로 받는 가장 가까운 텐서를 그래프에서 찾아 출력에 더한 사본을 --work 에 저장해 돌린다.
        찾은 텐서·소비 노드를 출력하고, 첫 입력에서 원래 출력과 사본 출력의 최대 차를 출력한다. 못 찾거나 모양이 [1,C,imgsz/8..32] 가 아니면 멈춘다.

2차원·수치 (embed): StandardScaler → PCA(min(50, N, D)) → 같은 PCA 입력으로 두 가지
  t-SNE (sklearn, init pca, random_state --seed, --perplexity 30)
  UMAP  (umap-learn, n_neighbors 30, min_dist 0.1, euclidean, random_state --seed, compatibility_layout=True = 0.5.x 방식 그대로)
  embed.csv 열: src,stem,line,cls,set,area,tsne_x,tsne_y,umap_x,umap_y,folder,frame,object_id (+ annotate 로 붙인 열).
  metrics.csv: 클래스별 n, PCA 공간 k=10 최근접 이웃 같은 클래스 비율 평균(knn_same) 과 기대값(클래스 비율, knn_expected),
  t-SNE·UMAP 평면의 같은 비율(knn_same_tsne, knn_same_umap; seed 비교용), PCA 공간 실루엣 평균(silhouette),
  같은 창·같은 물체(object_id 가 있을 때)의 인스턴스를 이웃에서 뺀 knn_same(knn_same_xobj). 마지막 줄 all = 전체 평균.
  같은 물체 = object_id 와 object_name(manifest 에 있으면)이 같은 것 (field_collect 옛 고정식의 짧은 일련번호는 다른 제품에 다시 쓰였다).
  t-SNE perplexity 는 인스턴스 수보다 작아야 하므로, 인스턴스가 perplexity 이하면 (n−1)/3 로 낮추고 알린다 (5개 미만은 멈춤).
그림: cluster_tsne.png·cluster_umap.png (형식 같음) 왼쪽 = 클래스 색·모양, 오른쪽 = 같은 좌표의 --color 열(기본 set) 색 (어두운 배경).

annotate OUT
  --meta CSV --key 열… --cols 열…: CSV 의 열을 붙인다. --key 기본 folder stem line (CSV 열 이름 = embed.csv 열 이름; 다르면 csv열=embed열).
      --cols 는 csv열 또는 csv열=새이름 (기존 기본 열과 이름이 같으면 새이름을 준다). 대응 안 되는 줄 수를 출력한다. 대응 없는 줄은 빈 값.
      예: FC/labels.csv 의 type·subtype·verdict·cls_name·type_conf (에이전트 판독 유형).
  --split-yaml 학습.yaml: yaml 의 train/val/test 이미지 폴더 옆 manifest.csv 의 window 열(타일이 나온 창 stem)로 인스턴스의 창이
      train / val / unseen(그 밖, test 포함) 중 어디인지 split 열에 채운다 (train > val 우선). 출처·세트별 개수를 출력한다.
metrics OUT --subset 열=값[,값…] …: --subset 하나마다 파일 하나. 값을 쉼표로 여럿 주면 그중 하나. PCA 공간은 전체로 맞춘 그대로
  (embed 와 같은 표준화·PCA), t-SNE·UMAP 좌표는 embed.csv 그대로이고 이웃·기대값·실루엣만 부분집합 안에서 센다.
html RUN… [--cols N] [--color 열] [--subset 열=값…] [--title 문구]: 판 = run 하나 (제목 = 폴더 이름, 또는 이름=폴더 의 이름).
  --cols 기본 = run 수(한 줄). --color 기본 class(클래스 색·모양), 그 밖의 열은 범주 색(동그라미, 24색 넘으면 나머지는 '기타').
  --subset 은 점만 거른다(좌표는 전체로 만든 그대로). 여러 개면 모두 맞는 점, 값 쉼표는 그중 하나.
  html 에는 features.npz 가 있는 폴더가 좋다 (embed --out 다른 폴더처럼 없으면 클래스 순서는 기본 목록, 입력 조건은 비운다).
summary RUN… --out 표.md [--group-seeds]: RUN 은 폴더 또는 이름=폴더. metrics.csv 와 metrics_*.csv 를 모델 × 클래스 표로.
  --group-seeds: 이름이 _s0_/_s1_ … 로만 다른 run 을 묶어 묶음마다 평균 줄을 붙인다.

예)
  lim.sh -m 8 -g 1 -- python scripts/defect_feature_cluster.py extract --src M/op M/f --raw F_raw/images \\
      --model p23=RUNS/cat4_y26s_640_fn_dice_p23_20261108/weights/best.pt --device 0 --out OUT/p23 [--overlay SCRATCH/overlay_p23]
  lim.sh -m 8 -- python scripts/defect_feature_cluster.py extract --src ... --raw ... --model rov13=segment_model.onnx --work SCRATCH --out OUT/rov13
  lim.sh -m 8 -g 1 -- python scripts/defect_feature_cluster.py extract --src M/op M/f lab=LAB_REVIEW \\
      --model raw_fmix10_s0=RUNS/cls5_y26s_640_raw_dice_fmix10_s0_20261211/weights/last.pt --src-scale f=1.0 --raw F_raw/images --device 0 --out OUT/raw_fmix10_s0
  lim.sh -m 8 -- python scripts/defect_feature_cluster.py extract --src FC/t1_robot_nd FC/t1_fixed_top_nd --any-status --model ... --device cpu --out OUT/fc_x
  python scripts/defect_feature_cluster.py annotate OUT/raw_fmix10_s0 --split-yaml X/fmix10.yaml
  python scripts/defect_feature_cluster.py annotate OUT/fc_x --meta FC/labels.csv --cols type subtype verdict cls_name type_conf
  python scripts/defect_feature_cluster.py metrics OUT/raw_fmix10_s0 --subset split=train split=unseen
  python scripts/defect_feature_cluster.py embed OUT/p23 --seed 1 --out SCRATCH/p23_seed1 [--color split]
  python scripts/defect_feature_cluster.py html OUT/rov13 OUT/p23 --out OUT/cluster.html
  python scripts/defect_feature_cluster.py html OUT/*_fmix* --cols 4 --color split --subset set=O,P,F --title '현장 인스턴스 split' --out OUT/split.html
  python scripts/defect_feature_cluster.py summary OUT/*_fmix* --group-seeds --out OUT/summary.md
--overlay DIR: 입력 크롭 위에 폴리곤을 겹친 확인 그림 12장 (F 4·0 채움이 있는 것 4·나머지 4, 무작위).
"""
import argparse
import csv
import glob
import json
import os
import random
import re
import sys
import time
from collections import Counter

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from mask_reviewer import maskops  # noqa: E402

NAMES = 'spot,waterstain,scratch,streak,not_defect'
STRIDES = (8, 16, 32)
ALIGN = 32      # --src-scale 창 크기 배수 (make_window_tiles.py --scale 과 같음)
UMAP_NEIGHBORS, UMAP_MIN_DIST = 30, 0.1
# 어두운 면(#191919) 용 범주색 — dataviz 기본 팔레트 dark 단계 1~5 (고정 순서). 5색은 산점도 전 쌍 구분 한도(3)를 넘으므로 모양을 함께 쓴다.
SURFACE, TEXT, TEXT2 = '#191919', '#efefef', '#9c9c9c'
CLS_COLORS = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b']
CLS_MARKERS = ['o', 's', '^', 'D', 'X']
CLS_SYMBOLS = ['circle', 'square', 'triangle-up', 'diamond', 'x']
# 세트 판은 클래스 색과 겹치지 않게 — 같은 팔레트 dark 7(보라)·6(초록) + 밝은 회색. 세 색 전 쌍 정상 ΔE ≥ 25, 색각 이상 ΔE ≥ 10.8.
SET_COLORS = {'O': '#9887ef', 'F': '#0aac23', 'P': '#d9d9d9'}
SET_LABELS = {'O': 'O 로봇 (구형 모델 검출)', 'F': 'F 고정식', 'P': 'P 로봇 (p23 검출)'}
SPLIT_COLORS = {'train': '#338ced', 'val': '#d28e05', 'unseen': '#e24d8b'}
SPLIT_ORDER = ('train', 'val', 'unseen')
# 그 밖의 열(유형 등) 범주색 24 — 팔레트 dark 8색 → 같은 계열 밝은 단계·추가 색상. 어두운 면 대비 4.7 이상, 이웃 아닌 쌍까지 정상 ΔE(OKLab×100) ≥ 6.5.
# 24색 전 쌍 구분은 불가능하므로 마우스 설명(값)과 범례(누르면 숨김)로 정체를 확인한다. 넘치는 값은 '기타'.
PALETTE = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263',
           '#3bc6e0', '#a6c936', '#c86bd6', '#b07a4f', '#84b9f3', '#f6a77a', '#6fd9bf', '#f5c96a',
           '#f4aac8', '#7fd486', '#c3b8f7', '#6f86b8', '#c9b23b', '#e8e8e8', '#a3e4ff', '#ff6bd5']
EMPTY_COLOR, OTHER_COLOR = '#5a5a5a', '#8c8c8c'
FONT = ['Noto Sans CJK JP', 'DejaVu Sans']     # 한글 글리프는 Noto Sans CJK
BASE_COLS = ['src', 'stem', 'line', 'cls', 'set', 'area', 'tsne_x', 'tsne_y', 'umap_x', 'umap_y', 'folder', 'frame', 'object_id']


def parse_named(s):
    """'이름=경로' → (이름, 경로), 이름 없으면 (None, 경로). 이름에 / 가 있으면 경로로 본다."""
    if '=' in s:
        n, p = s.split('=', 1)
        if n and '/' not in n:
            return n, p
    return None, s


def run_title(spec):
    n, p = parse_named(spec)
    return n or os.path.basename(os.path.normpath(p)), p


def write_csv_atomic(path, header, rows):
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, path)


# ---------------------------------------------------------------- 인스턴스 목록
def read_manifest(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def ok_windows(src, any_status=False):
    """폴더 → {stem: manifest 행} (ok 창만, any_status 면 전부)."""
    rows = read_manifest(os.path.join(src, 'manifest.csv'))
    if any_status:
        return {r['stem']: r for r in rows}
    if rows and 'status' in rows[0]:
        status = {r['stem']: r['status'] for r in rows}
    else:
        p = os.path.join(src, 'review_state.json')
        st = json.load(open(p, encoding='utf-8')) if os.path.exists(p) else {}
        status = {k: (v or {}).get('status', '') for k, v in st.items()}
    return {r['stem']: r for r in rows if status.get(r['stem']) == 'ok'}


def collect(srcs, names, any_status=False):
    """라벨 → 인스턴스 목록. srcs = [(이름 또는 None, 폴더)]. also_in 짝은 P 쪽 우선. 반환 (인스턴스들, 통계)."""
    entries = []
    for label, path in srcs:
        fold = os.path.basename(os.path.normpath(path))
        entries.append((label or fold, label is not None, fold, path))
    dup = [k for k, c in Counter(e[0] for e in entries).items() if c > 1]
    if dup:
        raise SystemExit(f'--src 이름(폴더 이름)이 겹친다: {dup} — 이름=경로 로 구분한다')
    ok = {e[0]: ok_windows(e[3], any_status) for e in entries}
    ok_by_fold = {e[2]: ok[e[0]] for e in entries}            # also_in 은 폴더 이름으로 짝을 적는다
    stats = {'windows_ok': sum(len(v) for v in ok.values()), 'pair_skip_windows': 0, 'pair_skip_lines': 0, 'bad_lines': 0, 'lines_ok': 0}
    insts = []
    for label, named, fold, src in entries:
        for stem, r in sorted(ok[label].items()):
            lp = os.path.join(src, 'labels_reviewed', stem + '.txt')
            if not os.path.exists(lp):
                lp = os.path.join(src, 'labels', stem + '.txt')
            lines = open(lp, encoding='utf-8').read().splitlines() if os.path.exists(lp) else []
            n_lines = sum(1 for ln in lines if ln.strip())
            stats['lines_ok'] += n_lines
            skip = False
            for partner in filter(None, (r.get('also_in') or '').replace('|', ';').split(';')):
                pf, ps = partner.strip().split('/', 1)
                if pf in ok_by_fold and ps in ok_by_fold[pf] and stem[:2] != 'P_' and ps[:2] == 'P_':
                    skip = True
            if skip:
                stats['pair_skip_windows'] += 1
                stats['pair_skip_lines'] += n_lines
                continue
            W, H = int(r['width']), int(r['height'])
            for li, ln in enumerate(lines, 1):
                if not ln.strip():
                    continue
                p = maskops.parse_yolo_line(ln, 1.0, 1.0)
                if p is None or len(p[1]) < 3 or not 0 <= p[0] < len(names):
                    stats['bad_lines'] += 1
                    continue
                norm = p[1]
                oid = (r.get('object_id') or '').strip()
                win_pts = norm * np.array([W, H])
                insts.append({'src': label, 'folder': fold, 'dir': src, 'stem': stem, 'line': li, 'cls': p[0],
                              'set': label if named else stem[0], 'object_id': oid,
                              'object_key': f"{oid}|{(r.get('object_name') or '').strip()}" if oid else '',
                              'frame': r['frame'], 'x': int(r['x']), 'y': int(r['y']), 'w': int(r['w']), 'h': int(r['h']),
                              'W': W, 'H': H, 'scale': None, 'norm': norm, 'area': raster_stats(win_pts)[0]})
    return insts, stats


def raster_stats(pts):
    """폴리곤(px) 을 경계 포함으로 래스터 → (화소 수, 무게중심 x, y). maskops.polygon_to_mask 와 같은 규칙, 상자 안에서만."""
    ip = np.round(pts).astype(np.int32)
    x0, y0 = ip.min(0)
    x1, y1 = ip.max(0)
    m = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    cv2.fillPoly(m, [ip - [x0, y0]], 1)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        c = pts.mean(0)
        return 0, float(c[0]), float(c[1])
    return int(len(xs)), float(xs.mean() + x0), float(ys.mean() + y0)


# ---------------------------------------------------------------- 크롭·마스크
def crop_at(img, x0, y0, size):
    """원점 (x0, y0) 의 size×size, 그림 밖은 0. 반환 (크롭, 원점 x0, y0, 밖으로 나갔는지)."""
    h, w = img.shape[:2]
    out = np.zeros((size, size), img.dtype)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + size, w), min(y0 + size, h)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out, x0, y0, (x0 < 0 or y0 < 0 or x0 + size > w or y0 + size > h)


def scaled_size(n, s):
    """make_window_tiles.py --scale 규칙: max(32, round(n·S/32)·32)."""
    return max(ALIGN, int(round(n * s / ALIGN)) * ALIGN)


def load_image(inst, kind, raw):
    """인스턴스의 입력 그림: .onnx = 원본 프레임, .pt = 창 그림 (images/<stem>.png, --src-scale 이면 원본 프레임에서 배율 S 로 만든 창)."""
    if kind == 'onnx' or inst['scale'] is not None:
        p = os.path.join(raw, inst['frame'] + '.png')
    else:
        p = os.path.join(inst['dir'], 'images', inst['stem'] + '.png')
    img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f'그림 읽기 실패: {p}')
    if kind == 'pt' and inst['scale'] is not None:
        x, y, w, h = inst['x'], inst['y'], inst['w'], inst['h']
        crop = img[y:y + h, x:x + w]
        if crop.shape != (h, w):
            raise SystemExit(f"창이 프레임 밖으로 나감 {crop.shape} ≠ {(h, w)}: {p} {inst['stem']}")
        img = cv2.resize(crop, (inst['W'], inst['H']), interpolation=cv2.INTER_AREA)
    if kind == 'pt' and img.shape != (inst['H'], inst['W']):
        raise SystemExit(f"창 그림 크기 {img.shape} ≠ manifest {(inst['H'], inst['W'])}: {p}")
    return img


def make_input(inst, kind, crop, imgsz, img):
    """인스턴스 → (입력 흑백 imgsz², 입력 해상도 폴리곤, 0 채움이 있는지). img = 창 그림(.pt) 또는 원본 프레임(.onnx)."""
    if kind == 'pt':
        pts = inst['norm'] * np.array([inst['W'], inst['H']])
    else:
        pts = inst['norm'] * np.array([inst['w'], inst['h']]) + np.array([inst['x'], inst['y']])
    _, cx, cy = raster_stats(pts)
    h, w = img.shape[:2]
    if kind == 'pt':        # 학습 타일(make_window_tiles.py) 규칙: crop 이상인 축은 창 안으로 밀고, 작은 축만 0 에서 시작(오른쪽·아래 0)
        x0 = int(np.clip(int(round(cx)) - crop // 2, 0, w - crop)) if w >= crop else 0
        y0 = int(np.clip(int(round(cy)) - crop // 2, 0, h - crop)) if h >= crop else 0
    else:                   # 자국 가운데, 프레임 밖 0
        x0, y0 = int(round(cx)) - crop // 2, int(round(cy)) - crop // 2
    c, x0, y0, edge = crop_at(img, x0, y0, crop)
    r = imgsz / crop
    if crop != imgsz:
        c = cv2.resize(c, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    return c, (pts - [x0, y0]) * r, edge


def pool_features(fmaps, poly, imgsz):
    """특징맵 [(1,C,h,w)] 들을 폴리곤 가중 평균 → 스케일별 L2 정규화 후 이어 붙인 벡터, 그리고 대체 사용 여부."""
    m = maskops.polygon_to_mask(poly, imgsz, imgsz).astype(np.float32)
    vecs, fallback = [], False
    for f in fmaps:
        f = f[0]
        C, h, w = f.shape
        wt = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA) if (h, w) != m.shape else m
        s = float(wt.sum())
        if s > 1e-6:
            v = (f * wt[None]).reshape(C, -1).sum(1) / s
        else:                                   # 그려진 화소가 없음 → 무게중심 쌍선형
            fallback = True
            st = imgsz / w
            cx, cy = poly.mean(0)
            u, q = (cx + 0.5) / st - 0.5, (cy + 0.5) / st - 0.5
            u0, q0 = int(np.clip(np.floor(u), 0, w - 1)), int(np.clip(np.floor(q), 0, h - 1))
            u1, q1 = min(u0 + 1, w - 1), min(q0 + 1, h - 1)
            du, dq = float(np.clip(u - u0, 0, 1)), float(np.clip(q - q0, 0, 1))
            v = (f[:, q0, u0] * (1 - du) * (1 - dq) + f[:, q0, u1] * du * (1 - dq) + f[:, q1, u0] * (1 - du) * dq + f[:, q1, u1] * du * dq)
        vecs.append(v / (np.linalg.norm(v) + 1e-12))
    return np.concatenate(vecs).astype(np.float32), fallback


# ---------------------------------------------------------------- 모델
class PtFeat:
    def __init__(self, path, device):
        import torch
        from ultralytics import YOLO
        from defect_models import register_ultralytics
        register_ultralytics()
        self.torch = torch
        self.dev = torch.device(f'cuda:{device}' if device != 'cpu' else 'cpu')
        y = YOLO(path)
        net = y.model.fuse(verbose=False).to(self.dev).float().eval()
        self.net = net
        head = net.model[-1]
        self.idx = list(head.f)
        self.store = {}
        for i in self.idx:
            net.model[i].register_forward_hook(lambda mod, inp, out, i=i: self.store.__setitem__(i, out.detach()))
        pre = net.model[0]
        out = getattr(pre, 'zout', None) or getattr(pre, 'out', None)     # ZNormalize 는 실제 출력 종류를 zout 에 둔다
        self.info = {'names': y.names, 'head': f'{type(head).__name__} f={self.idx}', 'training': net.training,
                     'pre': f"{type(pre).__name__} out={out} scale={getattr(pre, 'scale', None)} "
                            f"rot_scale={getattr(pre, 'rot_scale', None)} rot_max={getattr(pre, 'rot_max', 448)} rotate={getattr(pre, 'rotate', None)}"}
        self.tensors = [f'model.{i}' for i in self.idx]

    def __call__(self, gray):
        t = self.torch.from_numpy(gray).float().div_(255.0)[None, None].expand(1, 3, -1, -1).contiguous().to(self.dev)
        with self.torch.no_grad():
            self.net(t)
        return [self.store[i].float().cpu().numpy() for i in self.idx]


def find_neck_tensors(model):
    """스케일별 헤드 출력(그래프 출력 중 rank 4·Concat 산출) 마다 Concat 입력 가지들의 가장 가까운 공통 조상 텐서. 반환 [(헤드 출력, neck 텐서, 근거)]."""
    g = model.graph
    prod = {o: n for n in g.node for o in n.output}
    cons = {}
    for n in g.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)
    inits = {t.name for t in g.initializer}

    def ancestors(t):
        dist, q = {t: 0}, [t]
        while q:
            cur = q.pop(0)
            n = prod.get(cur)
            if n is None:
                continue
            for i in n.input:
                if i and i not in inits and i not in dist:
                    dist[i] = dist[cur] + 1
                    q.append(i)
        return dist

    res = []
    for o in g.output:
        dims = o.type.tensor_type.shape.dim
        n = prod.get(o.name)
        if len(dims) != 4 or n is None or n.op_type != 'Concat' or len(n.input) < 2:
            continue
        anc = [ancestors(i) for i in n.input]
        common = set(anc[0]).intersection(*anc[1:])
        if not common:
            raise SystemExit(f'헤드 출력 {o.name} 의 Concat 가지들에 공통 조상이 없다')
        best = min(common, key=lambda t: max(a[t] for a in anc))
        why = (f"producer={prod[best].name if best in prod else '(graph input)'} ({prod[best].op_type if best in prod else ''}); "
               f"consumers={[c.name for c in cons.get(best, [])]}; branch depth={[a[best] for a in anc]}")
        res.append((o.name, best, why))
    return res


class OnnxFeat:
    def __init__(self, path, work, threads=4):
        import onnx
        import onnxruntime as ort
        m = onnx.load(path)
        found = find_neck_tensors(m)
        if len(found) != 3:
            raise SystemExit(f'스케일별 헤드 출력 3개를 찾지 못함: {[f[0] for f in found]}')
        for ho, t, why in found:
            print(f'  neck 텐서 {t}  ← 헤드 출력 {ho}\n      {why}', flush=True)
        names = [t for _, t, _ in found]
        for t in names:
            m.graph.output.append(onnx.helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None))
        os.makedirs(work, exist_ok=True)
        self.path2 = os.path.join(work, os.path.splitext(os.path.basename(path))[0] + '_neck.onnx')
        onnx.save(m, self.path2)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(self.path2, so, providers=['CPUExecutionProvider'])
        self.sess0 = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
        self.in_name = self.sess.get_inputs()[0].name
        self.out0 = [o.name for o in self.sess0.get_outputs()]
        self.tensors = names
        self.checked = False
        self.info = {'head': '; '.join(f'{t} <- {ho}' for ho, t, _ in found), 'modified': self.path2}

    def __call__(self, gray):
        x = np.broadcast_to((gray.astype(np.float32) / 255.0)[None, None], (1, 3) + gray.shape).astype(np.float32, copy=True)
        outs = self.sess.run(self.out0 + self.tensors, {self.in_name: x})
        if not self.checked:                    # 원래 출력이 그대로인지 (같은 입력, 원본 그래프)
            ref = self.sess0.run(self.out0, {self.in_name: x})
            d = max(float(np.abs(a - b).max()) for a, b in zip(ref, outs[:len(self.out0)]))
            print(f'  원래 출력 {self.out0} 최대 차 (원본 vs 사본) = {d:g}', flush=True)
            self.info['orig_output_maxdiff'] = d
            self.checked = True
        return outs[len(self.out0):]


# ---------------------------------------------------------------- extract
def save_overlays(out, insts, edges, kind, crop, imgsz, raw, mname, names, seed):
    """F 4 · 0 채움이 있는 것 4 · 나머지 무작위 → 12장, 입력 크롭(밝기 늘림) 위에 폴리곤."""
    rnd = random.Random(seed)
    pick = []
    for pool in ([j for j, i in enumerate(insts) if i['set'] == 'F'], [j for j, e in enumerate(edges) if e], list(range(len(insts)))):
        pool = [j for j in pool if j not in pick]
        pick += rnd.sample(pool, min(4 if len(pick) < 8 else 12 - len(pick), len(pool)))
    os.makedirs(out, exist_ok=True)
    for j in pick:
        i = insts[j]
        g, poly, edge = make_input(i, kind, crop, imgsz, load_image(i, kind, raw))
        vis = cv2.convertScaleAbs(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), alpha=min(4.0, 200.0 / max(1.0, float(np.percentile(g, 99)))))
        cv2.polylines(vis, [np.round(poly).astype(np.int32)], True, (0, 255, 255), 1)
        cv2.putText(vis, f"{i['src'][:12]} {i['stem']} L{i['line']} {names[i['cls']]}{' edge' if edge else ''}", (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(out, f"{mname}_{i['set']}_{i['stem']}_L{i['line']}.png"), vis)


def cmd_extract(a):
    names = a.names.split(',')
    mname, mpath = a.model.split('=', 1)
    kind = 'onnx' if mpath.endswith('.onnx') else 'pt'
    crop = a.crop or (896 if kind == 'onnx' else 640)
    imgsz = a.imgsz or (448 if kind == 'onnx' else 640)
    if kind == 'onnx' and not a.raw:
        raise SystemExit('.onnx 는 --raw (원본 프레임 폴더) 가 필요하다')
    scales = {}
    for s in a.src_scale:
        n, v = s.split('=', 1)
        scales[n] = float(v)
    if scales and (kind != 'pt' or not a.raw):
        raise SystemExit('--src-scale 은 .pt 모델과 --raw (원본 프레임 폴더) 가 필요하다')
    insts, st = collect([parse_named(s) for s in a.src], names, a.any_status)
    unknown = set(scales) - {i['src'] for i in insts}
    if unknown:
        raise SystemExit(f'--src-scale 이름이 --src 출처에 없다: {sorted(unknown)} (출처 = 이름=경로 의 이름 또는 폴더 이름)')
    n_all = len(insts)
    if a.limit:
        insts = insts[:a.limit]
    for i in insts:
        if i['src'] in scales:
            i['scale'] = scales[i['src']]
            i['W'], i['H'] = scaled_size(i['w'], i['scale']), scaled_size(i['h'], i['scale'])
    cnt = np.bincount([i['cls'] for i in insts], minlength=len(names))
    print(f"{'창 (판정 무관)' if a.any_status else 'ok 창'} {st['windows_ok']}, 라벨 줄 {st['lines_ok']}, "
          f"짝 중복으로 뺀 창 {st['pair_skip_windows']}(줄 {st['pair_skip_lines']}), 형식 이상 줄 {st['bad_lines']} → 인스턴스 {n_all}"
          + (f' → --limit {len(insts)}' if a.limit else '') + ': ' + ' · '.join(f'{n} {c}' for n, c in zip(names, cnt)), flush=True)
    if not insts:
        raise SystemExit('인스턴스가 없다')
    os.makedirs(a.out, exist_ok=True)
    feat = OnnxFeat(mpath, a.work or a.out) if kind == 'onnx' else PtFeat(mpath, a.device)
    cond = (f'frame {crop}px crop -> {imgsz} (INTER_LINEAR, /255, 3ch)' if kind == 'onnx'
            else f'window (x0.714) {crop}px tile crop (inside window, 0-pad right/bottom if smaller)'
                 + (f' -> {imgsz}' if crop != imgsz else '') + ' -> model pre-layer'
                 + ''.join(f'; {n}: raw frame window x{s:g}' for n, s in sorted(scales.items())))
    print(f'모델 {mname} ({kind}) 입력: {cond}', flush=True)
    for k, v in feat.info.items():
        print(f'  {k}: {v}', flush=True)

    order = sorted(range(len(insts)), key=lambda j: (insts[j]['frame'] if kind == 'onnx' else insts[j]['dir'] + insts[j]['stem']))
    feats, edges = [None] * len(insts), [False] * len(insts)
    shapes, n_fb, n_edge = None, 0, 0
    cache_key, cache_img = None, None
    t0 = time.time()
    for k, j in enumerate(order):
        i = insts[j]
        key = i['frame'] if kind == 'onnx' else (i['dir'], i['stem'])
        if key != cache_key:
            cache_img = load_image(i, kind, a.raw)
            cache_key = key
        g, poly, edge = make_input(i, kind, crop, imgsz, cache_img)
        n_edge += edge
        fm = feat(g)
        if shapes is None:
            shapes = [tuple(f.shape) for f in fm]
            print(f'  특징맵 모양 {shapes}', flush=True)
            want = [(imgsz // s, imgsz // s) for s in STRIDES]
            if [s[2:] for s in shapes] != want or any(s[0] != 1 for s in shapes):
                raise SystemExit(f'특징맵 모양이 기대({want})와 다르다: {shapes}')
        feats[j], fb = pool_features(fm, poly, imgsz)
        n_fb += fb
        edges[j] = edge
        if (k + 1) % 200 == 0:
            print(f'  {k + 1}/{len(insts)} {time.time() - t0:.0f}s', flush=True)
    print(f'특징 {len(insts)}개, 차원 {feats[0].size}, 마스크 없어 무게중심 보간 {n_fb}, 0 채움 있는 크롭 {n_edge}, {time.time() - t0:.0f}s', flush=True)
    if a.overlay:
        save_overlays(a.overlay, insts, edges, kind, crop, imgsz, a.raw, mname, names, a.seed)
    np.savez_compressed(
        os.path.join(a.out, 'features.npz'), feats=np.stack(feats), names=np.array(names), model=mname, model_path=mpath, cond=cond,
        tensors=np.array(feat.tensors), dims=np.array([s[1] for s in shapes]),
        src=np.array([i['src'] for i in insts]), stem=np.array([i['stem'] for i in insts]), line=np.array([i['line'] for i in insts]),
        cls=np.array([i['cls'] for i in insts]), set=np.array([i['set'] for i in insts]), area=np.array([i['area'] for i in insts]),
        folder=np.array([i['folder'] for i in insts]), frame=np.array([i['frame'] for i in insts]),
        object_id=np.array([i['object_id'] for i in insts]), object_key=np.array([i['object_key'] for i in insts]))
    a.run = a.out
    cmd_embed(a)


# ---------------------------------------------------------------- embed·metrics
def load_npz(run):
    """features.npz → (z, 열 dict). 옛 파일(folder·frame·object_id 없음)은 folder = src, 나머지 빈 값.
    object_key(같은 물체 판정 열쇠, object_id|object_name)가 없으면 object_id."""
    z = np.load(os.path.join(run, 'features.npz'))
    n = len(z['cls'])
    cols = {k: np.array([str(v) for v in z[k]]) for k in ('src', 'stem', 'set')}
    cols['folder'] = np.array([str(v) for v in z['folder']]) if 'folder' in z.files else cols['src']
    for k in ('frame', 'object_id'):
        cols[k] = np.array([str(v) for v in z[k]]) if k in z.files else np.array([''] * n)
    cols['object_key'] = np.array([str(v) for v in z['object_key']]) if 'object_key' in z.files else cols['object_id']
    return z, cols


def pca_space(X):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    Z = StandardScaler().fit_transform(X)
    return PCA(n_components=min(50, *Z.shape), random_state=0).fit_transform(Z)


def embed_2d(P, seed, perplexity):
    from sklearn.manifold import TSNE
    E = TSNE(n_components=2, perplexity=perplexity, init='pca', random_state=seed, learning_rate='auto').fit_transform(P)
    import umap
    U = umap.UMAP(n_components=2, n_neighbors=UMAP_NEIGHBORS, min_dist=UMAP_MIN_DIST, metric='euclidean', random_state=seed,
                  compatibility_layout=True, n_jobs=1).fit_transform(P)    # seed 를 주면 어차피 1 스레드 (n_jobs 경고 없앰)
    return E, U


def knn_same(S, y, k=10):
    """각 점의 k 최근접 이웃(자기 제외) 중 같은 클래스 비율. 점이 2개 미만이면 nan."""
    from sklearn.neighbors import NearestNeighbors
    n = len(y)
    if n < 2:
        return np.full(n, np.nan)
    idx = NearestNeighbors(n_neighbors=min(k + 1, n)).fit(S).kneighbors(S, return_distance=False)[:, 1:]
    return (y[idx] == y[:, None]).mean(1)


def knn_same_xobj(S, y, win, obj, k=10):
    """같은 창(win)·같은 물체(obj, 빈 값은 비교 안 함)의 인스턴스를 뺀 k 최근접 이웃 중 같은 클래스 비율. 이웃이 없으면 nan."""
    from sklearn.neighbors import NearestNeighbors
    n = len(y)
    if n < 2:
        return np.full(n, np.nan)
    mw = max(Counter(win).values())
    mo = max([c for v, c in Counter(obj).items() if v] or [0])
    m = min(n, k + mw + mo + 1)                   # 빼는 수의 상한을 더해 넉넉히 → 정확
    idx = NearestNeighbors(n_neighbors=m).fit(S).kneighbors(S, return_distance=False)
    excl = (win[idx] == win[:, None]) | ((obj[idx] == obj[:, None]) & (obj[:, None] != ''))
    keep = ~excl
    sel = keep & (np.cumsum(keep, 1) <= k)
    ns = sel.sum(1)
    same = ((y[idx] == y[:, None]) & sel).sum(1)
    out = np.full(n, np.nan)
    out[ns > 0] = same[ns > 0] / ns[ns > 0]
    return out


def metric_rows(P, E, U, y, names, win, obj, k=10):
    """클래스별 + all 줄: [이름, n, knn_same, knn_expected, knn_same_tsne, knn_same_umap, silhouette, knn_same_xobj]."""
    from sklearn.metrics import silhouette_samples
    kp, ke, ku = knn_same(P, y, k), knn_same(E, y, k), knn_same(U, y, k)
    kx = knn_same_xobj(P, y, win, obj, k)
    n_lab = len(set(y.tolist()))
    sil = silhouette_samples(P, y) if 2 <= n_lab <= len(y) - 1 else np.full(len(y), np.nan)

    def mean(v):
        v = v[~np.isnan(v)]
        return float(v.mean()) if len(v) else float('nan')
    rows = []
    for c, n in enumerate(names):
        s = y == c
        if s.any():
            rows.append([n, int(s.sum()), mean(kp[s]), s.mean(), mean(ke[s]), mean(ku[s]), mean(sil[s]), mean(kx[s])])
    rows.append(['all', len(y), mean(kp), float(sum((y == c).mean() ** 2 for c in range(len(names)))), mean(ke), mean(ku), mean(sil), mean(kx)])
    return rows


def write_metrics(path, rows, title):
    write_csv_atomic(path, ['cls', 'n', 'knn_same', 'knn_expected', 'knn_same_tsne', 'knn_same_umap', 'silhouette', 'knn_same_xobj'],
                     [[r[0], r[1]] + [f'{v:.3f}' for v in r[2:]] for r in rows])
    print(title)
    print('  cls          n   kNN10(PCA)  기대   kNN10(t-SNE)  kNN10(UMAP)  실루엣   kNN10(물체·창 뺌)')
    for r in rows:
        print(f'  {r[0]:<11}{r[1]:>5}   {r[2]:.3f}     {r[3]:.3f}  {r[4]:.3f}         {r[5]:.3f}        {r[6]:+.3f}   {r[7]:.3f}')


def read_embed(run):
    p = os.path.join(run, 'embed.csv')
    if not os.path.exists(p):
        return None, []
    with open(p, newline='', encoding='utf-8') as f:
        rd = csv.DictReader(f)
        return rd.fieldnames, list(rd)


def cmd_embed(a):
    z, cols = load_npz(a.run)
    names = [str(n) for n in z['names']]
    y = z['cls']
    if len(y) < 5:
        raise SystemExit(f'인스턴스가 {len(y)}개라 2차원 배치를 만들 수 없다 (5개 이상 필요; --limit 을 늘린다)')
    if a.perplexity >= len(y):                    # t-SNE 는 perplexity < 인스턴스 수 여야 한다 (--limit 이 작을 때)
        p = max(1.0, (len(y) - 1) / 3)
        print(f'  주의: 인스턴스 {len(y)}개 ≤ perplexity {a.perplexity:g} → perplexity {p:g} 로 낮춘다')
        a.perplexity = p
    P = pca_space(z['feats'])
    E, U = embed_2d(P, a.seed, a.perplexity)
    # annotate 로 붙인 열은 옮긴다 (같은 인스턴스 순서일 때만)
    hdr, old = read_embed(a.run)
    extra = [c for c in (hdr or []) if c not in BASE_COLS]
    if extra:
        same = len(old) == len(y) and all(r['src'] == s and r['stem'] == t and int(r['line']) == int(li)
                                          for r, s, t, li in zip(old, cols['src'], cols['stem'], z['line']))
        if not same:
            print(f'  주의: {a.run}/embed.csv 의 인스턴스 순서가 features.npz 와 달라 붙인 열 {extra} 을 옮기지 않는다')
            extra, old = [], []
    out = a.out
    os.makedirs(out, exist_ok=True)
    rows = []
    for j, r in enumerate(zip(cols['src'], cols['stem'], z['line'], y, cols['set'], z['area'], E, U)):
        rows.append([r[0], r[1], int(r[2]), names[int(r[3])], r[4], int(r[5])] + [f'{v:.4f}' for v in (*r[6], *r[7])]
                    + [cols['folder'][j], cols['frame'][j], cols['object_id'][j]] + [old[j][c] for c in extra])
    write_csv_atomic(os.path.join(out, 'embed.csv'), BASE_COLS + extra, rows)
    win = np.array([f'{f}/{s}' for f, s in zip(cols['folder'], cols['stem'])])
    mrows = metric_rows(P, E, U, y, names, win, cols['object_key'])
    write_metrics(os.path.join(out, 'metrics.csv'), mrows, f'{z["model"]} seed {a.seed} perplexity {a.perplexity}')
    color = a.color or 'set'
    emb = {c: [r[i] for r in rows] for i, c in enumerate(BASE_COLS + extra)}
    if color not in emb:
        raise SystemExit(f'--color 열 {color} 이 embed.csv 에 없다 ({", ".join(BASE_COLS + extra)})')
    for key, S in (('tsne', E), ('umap', U)):
        plot_png(os.path.join(out, f'cluster_{key}.png'), S, y, np.array(emb[color]), color, names, str(z['model']), str(z['cond']),
                 key, a.seed, a.perplexity)


def parse_subset(specs):
    """['열=값,값', …] → [(열, {값…})]."""
    out = []
    for s in specs or []:
        if '=' not in s:
            raise SystemExit(f'--subset 은 열=값 형식: {s}')
        c, v = s.split('=', 1)
        out.append((c, set(v.split(','))))
    return out


def cmd_metrics(a):
    z, cols = load_npz(a.run)
    names = [str(n) for n in z['names']]
    hdr, rows = read_embed(a.run)
    if hdr is None or len(rows) != len(z['cls']):
        raise SystemExit(f'{a.run}/embed.csv 가 없거나 features.npz 와 인스턴스 수가 다르다 (embed 먼저)')
    P = pca_space(z['feats'])
    E = np.array([[float(r['tsne_x']), float(r['tsne_y'])] for r in rows])
    U = np.array([[float(r['umap_x']), float(r['umap_y'])] for r in rows])
    win = np.array([f'{f}/{s}' for f, s in zip(cols['folder'], cols['stem'])])
    out = a.out or a.run
    os.makedirs(out, exist_ok=True)
    for col, vals in parse_subset(a.subset):
        if col not in hdr:
            raise SystemExit(f'열 {col} 이 embed.csv 에 없다 ({", ".join(hdr)})')
        m = np.array([r[col] in vals for r in rows])
        if m.sum() < 2:
            print(f'{col}={",".join(sorted(vals))}: 인스턴스 {int(m.sum())}개라 건너뜀')
            continue
        mrows = metric_rows(P[m], E[m], U[m], z['cls'][m], names, win[m], cols['object_key'][m])
        tag = re.sub(r'[^\w.+-]', '_', f'{col}_{"+".join(sorted(vals))}')
        write_metrics(os.path.join(out, f'metrics_{tag}.csv'), mrows, f'{z["model"]} 부분집합 {col}={",".join(sorted(vals))} → metrics_{tag}.csv')


# ---------------------------------------------------------------- 색
def cat_scheme(col, vals, names):
    """색 열 값 → 범례 항목 [(표시 이름, 색, 모양 번호 또는 None, 값 집합)] (범례 순서), 값 → 항목 번호 dict.
    class: 클래스 색·모양. set·split: 고정 색이 있는 값은 그 색. 그 밖은 개수 많은 순으로 PALETTE, 넘치면 '기타', 빈 값은 '(없음)'."""
    cnt = Counter(vals)
    if col in ('cls', 'class'):
        items = [(n, CLS_COLORS[c] if c < len(CLS_COLORS) else PALETTE[c % len(PALETTE)], c, {n}) for c, n in enumerate(names) if cnt[n]]
    else:
        fixed = SET_COLORS if col == 'set' else SPLIT_COLORS if col == 'split' else {}
        present = [v for v in cnt if v != '']
        order = sorted(present, key=lambda v: (-cnt[v], v))
        if col == 'split':
            order = [v for v in SPLIT_ORDER if v in cnt] + [v for v in order if v not in SPLIT_ORDER]
        free = [c for c in PALETTE if c not in fixed.values()]
        items, k, other = [], 0, set()
        n_free = sum(v not in fixed for v in order)
        for v in order:
            if v in fixed:
                items.append((SET_LABELS.get(v, v) if col == 'set' else v, fixed[v], None, {v}))
            elif n_free > len(free) and k >= len(free) - 1:
                other.add(v)
            else:
                items.append((v, free[k], None, {v}))
                k += 1
        if other:
            items.append((f'기타 ({len(other)}종)', OTHER_COLOR, None, other))
        if cnt.get(''):
            items.append(('(없음)', EMPTY_COLOR, None, {''}))
    return items, {v: i for i, it in enumerate(items) for v in it[3]}


def plot_png(path, E, y, cvals, color, names, model, cond, key, seed, perplexity):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': FONT, 'text.color': TEXT, 'axes.labelcolor': TEXT2,
                         'axes.edgecolor': '#383838', 'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE})
    fig, axs = plt.subplots(1, 2, figsize=(16, 8.4))
    cnt = np.bincount(y, minlength=len(names))
    # 많은 클래스부터 먼저, 작고 옅게 → 적은 클래스가 위에 보이게
    for c in sorted(range(len(names)), key=lambda c: -cnt[c]):
        s = y == c
        if not s.any():
            continue
        big = cnt[c] == cnt.max()
        axs[0].scatter(E[s, 0], E[s, 1], s=7 if big else 26, alpha=0.45 if big else 0.95,
                       c=CLS_COLORS[c] if c < len(CLS_COLORS) else PALETTE[c % len(PALETTE)],
                       marker=CLS_MARKERS[c] if c < len(CLS_MARKERS) else 'o',
                       edgecolors=SURFACE if not big else 'none', linewidths=0.5, label=f'{names[c]} ({cnt[c]})', zorder=2 if big else 3)
    items, vmap = cat_scheme(color, list(cvals), names)
    gi = np.array([vmap[v] for v in cvals])
    ic = np.bincount(gi, minlength=len(items))
    for g in sorted(range(len(items)), key=lambda g: -ic[g]):
        m = gi == g
        lab, col, mk, _ = items[g]
        axs[1].scatter(E[m, 0], E[m, 1], s=9, alpha=0.7, c=col, marker=CLS_MARKERS[mk] if mk is not None and mk < len(CLS_MARKERS) else 'o',
                       edgecolors='none', label=f'{lab} ({ic[g]})')
    titles = ['라벨 클래스', ('세트' if color == 'set' else color) + ' (같은 좌표)']
    axname, desc = method_label(key, seed, perplexity)
    for ax, t in zip(axs, titles):
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(f'{axname} 1'); ax.set_ylabel(f'{axname} 2')
        ax.set_title(t, color=TEXT, fontsize=12, loc='left')
        for sp in ax.spines.values():
            sp.set_color('#383838')
        lg = ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=10 if len(items) <= 12 else 8,
                       markerscale=1.6, handletextpad=0.3)
        for t_ in lg.get_texts():
            t_.set_color(TEXT)
        for h in lg.legend_handles:
            h.set_alpha(1)
    fig.suptitle(f'{model} — neck 특징 (P3/P4/P5 마스크 가중 평균) → PCA50 → {desc}\n'
                 f'입력: {cond}   ·   인스턴스 {len(y)}개', color=TEXT, fontsize=12, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def method_label(key, seed, perplexity):
    """(축 이름, 제목에 넣을 방식 설명)."""
    if key == 'tsne':
        return 't-SNE', f't-SNE (perplexity {perplexity:g}, seed {seed})'
    return 'UMAP', f'UMAP (n_neighbors {UMAP_NEIGHBORS}, min_dist {UMAP_MIN_DIST:g}, seed {seed})'


# ---------------------------------------------------------------- annotate
def norm_key(v):
    v = (v or '').strip()
    return str(int(float(v))) if re.fullmatch(r'-?\d+(\.0+)?', v) else v


def split_map(yaml_path):
    """학습 yaml → {창 stem: 'train'|'val'} (train 우선). 이미지 폴더 옆(상위) manifest.csv 의 window 열."""
    import yaml
    y = yaml.safe_load(open(yaml_path, encoding='utf-8'))
    base = y.get('path') or os.path.dirname(os.path.abspath(yaml_path))
    out, info = {}, []
    for sp in ('val', 'train'):                  # train 이 나중에 덮어써 우선
        ds = y.get(sp) or []
        for d in ([ds] if isinstance(ds, str) else ds):
            d = d if os.path.isabs(d) else os.path.join(base, d)
            m = os.path.join(os.path.dirname(os.path.normpath(d)), 'manifest.csv')
            if not os.path.exists(m):
                m = os.path.join(d, 'manifest.csv')
            if not os.path.exists(m):
                raise SystemExit(f'{yaml_path} {sp} 폴더의 manifest.csv 를 찾지 못함: {d}')
            wins = {r['window'] for r in read_manifest(m)}
            info.append(f'{sp} {m} 창 {len(wins)}')
            for w in wins:
                out[w] = sp
    return out, info


def cmd_annotate(a):
    hdr, rows = read_embed(a.run)
    if hdr is None:
        raise SystemExit(f'{a.run}/embed.csv 가 없다')
    new = {}                                      # 열 → 값 목록
    if a.meta and not a.cols:
        raise SystemExit('--meta 에는 붙일 열 --cols 열… 이 필요하다')
    if a.cols and not a.meta:
        raise SystemExit('--cols 는 --meta CSV 와 함께 준다')
    if a.meta:
        keys = [k.split('=', 1) if '=' in k else (k, k) for k in a.key]
        keys = [(c, e if e in hdr else ('src' if e == 'folder' else e)) for c, e in keys]   # 옛 embed.csv 는 folder 대신 src
        for _, e in keys:
            if e not in hdr:
                raise SystemExit(f'열쇠 {e} 가 embed.csv 에 없다')
        cols = [c.split('=', 1) if '=' in c else (c, c) for c in a.cols]
        bad = [n for _, n in cols if n in BASE_COLS]
        if bad:
            raise SystemExit(f'붙일 열 이름 {bad} 이 기본 열과 같다 — csv열=새이름 으로 준다')
        meta, dupk = {}, 0
        with open(a.meta, newline='', encoding='utf-8') as f:
            rd = csv.DictReader(f)
            miss = [c for c, _ in keys if c not in rd.fieldnames] + [c for c, _ in cols if c not in rd.fieldnames]
            if miss:
                raise SystemExit(f'{a.meta} 에 열 {miss} 이 없다')
            for r in rd:
                k = tuple(norm_key(r[c]) for c, _ in keys)
                if k in meta:
                    dupk += 1
                    continue
                meta[k] = r
        emb_keys = [tuple(norm_key(r[e]) for _, e in keys) for r in rows]
        hit = [meta.get(k) for k in emb_keys]
        for c, n in cols:
            new[n] = [m[c] if m is not None else '' for m in hit]
        n_hit = sum(m is not None for m in hit)
        first = {k[0] for k in emb_keys}
        unused = sum(1 for k in meta if k[0] in first) - len({k for k in emb_keys if k in meta})
        print(f'--meta {a.meta}: embed {len(rows)}줄 중 대응 {n_hit}, 대응 없음 {len(rows) - n_hit}; '
              f'CSV {len(meta)}키 (중복 키 {dupk}줄 건너뜀) 중 같은 {keys[0][1]} 인데 embed 에 없는 키 {unused}')
        by = Counter((r['src'], m is not None) for r, m in zip(rows, hit))
        for s in sorted({r['src'] for r in rows}):
            print(f'  {s}: 대응 {by[(s, True)]} · 없음 {by[(s, False)]}')
    if a.split_yaml:
        sm, info = split_map(a.split_yaml)
        for x in info:
            print(f'  {x}')
        new['split'] = [sm.get(r['stem'], 'unseen') for r in rows]
        tab = Counter((r['src'], r['set'], s) for r, s in zip(rows, new['split']))
        print(f'--split-yaml {a.split_yaml}: 출처 · 세트별 인스턴스')
        print('  출처            세트   train    val  unseen')
        for src, st in sorted({(k[0], k[1]) for k in tab}):
            print(f'  {src:<15} {st:<5} ' + ' '.join(f'{tab[(src, st, s)]:>6}' for s in SPLIT_ORDER))
        print('  합                    ' + ' '.join(f'{sum(v for k, v in tab.items() if k[2] == s):>6}' for s in SPLIT_ORDER))
    if not new:
        raise SystemExit('--meta 또는 --split-yaml 을 준다')
    hdr2 = hdr + [c for c in new if c not in hdr]
    out = []
    for j, r in enumerate(rows):
        r = dict(r)
        for c, v in new.items():
            r[c] = v[j]
        out.append([r.get(c, '') for c in hdr2])
    write_csv_atomic(os.path.join(a.run, 'embed.csv'), hdr2, out)
    print(f'저장: {os.path.join(a.run, "embed.csv")} (붙인 열 {list(new)})')


# ---------------------------------------------------------------- html
def cmd_html(a):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    color = 'cls' if a.color in ('class', 'cls') else a.color
    subset = parse_subset(a.subset)
    runs = []
    for spec in a.runs:
        title, r = run_title(spec)
        hdr, rows = read_embed(r)
        if hdr is None:
            raise SystemExit(f'{r}/embed.csv 가 없다')
        fz = os.path.join(r, 'features.npz')
        if os.path.exists(fz):
            z = np.load(fz)
            cond, rnames = str(z['cond']), [str(n) for n in z['names']]
        else:                                     # embed --out 다른 폴더: 특징 파일이 없다 → 클래스 순서는 기본 목록, 입력 조건은 모름
            rnames = NAMES.split(',')
            rnames += sorted({x['cls'] for x in rows} - set(rnames))
            cond = None                           # 부제의 입력 조건 집합에서 뺀다
            print(f'  {r}: features.npz 가 없어 클래스 순서는 기본 목록, 입력 조건은 비워 둔다')
        for c, _ in subset + [(color, None)]:
            if c not in hdr:
                raise SystemExit(f'{r}/embed.csv 에 열 {c} 이 없다 ({", ".join(hdr)})')
        n_all = len(rows)
        rows = [x for x in rows if all(x[c] in v for c, v in subset)]
        extra = [c for c in hdr if c not in BASE_COLS] + [c for c in ('frame', 'object_id') if c in hdr]
        runs.append((title, cond, rnames, rows, n_all, extra))
    names = runs[0][2]
    allv = [x[color] for run in runs for x in run[3]]
    items, vmap = cat_scheme(color, allv, names)
    ga = Counter(vmap[v] for v in allv)
    big_all = next((g for g, c in ga.items() if c * 2 >= len(allv) and len(ga) > 1), None)
    n = len(runs)
    C = max(1, min(a.cols or n, n))
    R = (n + C - 1) // C
    row_h = int(np.clip(1700 / C, 300, 640))
    gap = 56                                          # 줄 사이 (판 제목 자리) px
    plot_h = R * row_h + (R - 1) * gap
    fig = make_subplots(rows=R, cols=C, horizontal_spacing=min(0.04, 0.9 / max(C - 1, 1)),
                        vertical_spacing=gap / plot_h if R > 1 else 0.0,
                        subplot_titles=[f'{t}  (n={len(rows)}' + (f'/{na}' if na != len(rows) else '') + ')'
                                        for t, _, _, rows, na, _ in runs])
    methods = [('tsne', 't-SNE'), ('umap', 'UMAP')]
    trace_method = []                                   # 트레이스마다 방식 키 (버튼이 보이기를 바꿈)
    shown = set()
    for key, label in methods:
        for k, (_, _, _, rows, _, extra) in enumerate(runs):
            gi = [vmap[x[color]] for x in rows]
            ic = Counter(gi)
            # 크게 많은 범주는 작고 옅게: 클래스는 판마다 가장 많은 클래스(전과 같음), 그 밖의 열은 전체에서 절반 이상인 범주 하나
            big_g = (max(ic, key=lambda g: ic[g]) if ic else None) if color == 'cls' else big_all
            hov = ('%{customdata[0]}<br>%{customdata[1]} L%{customdata[2]}<br>class %{customdata[3]} · set %{customdata[4]}'
                   '<br>area %{customdata[5]} px² (window)'
                   + ''.join(f'<br>{c} %{{customdata[{6 + q}]}}' for q, c in enumerate(extra)) + '<extra></extra>')
            for g in sorted(ic, key=lambda g: -ic[g]):
                rs = [x for x, q in zip(rows, gi) if q == g]
                lab, col, mk, _ = items[g]
                big = g == big_g
                # 범례는 방식마다 범주별 첫 트레이스가 낸다 (안 보이는 방식의 트레이스는 visible=False 라 범례에 겹쳐 나오지 않는다)
                show = (key, g) not in shown
                if show:
                    shown.add((key, g))
                fig.add_trace(go.Scattergl(
                    x=[float(x[f'{key}_x']) for x in rs], y=[float(x[f'{key}_y']) for x in rs], mode='markers', name=lab,
                    legendgroup=lab, legendrank=g + 1, showlegend=show, visible=key == methods[0][0],
                    marker=dict(color=col, symbol=CLS_SYMBOLS[mk] if mk is not None and mk < len(CLS_SYMBOLS) else 'circle',
                                size=4 if big else 7, opacity=0.5 if big else 0.95, line=dict(width=0 if big else 0.5, color=SURFACE)),
                    customdata=[[x['src'], x['stem'], x['line'], x['cls'], x['set'], x['area']] + [x[c] for c in extra] for x in rs],
                    hovertemplate=hov), row=k // C + 1, col=k % C + 1)
                trace_method.append(key)
    axis_titles = R == 1 and n <= 4                    # 여러 줄이면 축 제목이 아래 판 제목과 겹친다 (방식은 버튼에 보임)
    for k in range(R * C):
        kw = dict(showticklabels=False, showgrid=False, zeroline=False, row=k // C + 1, col=k % C + 1, visible=k < n)
        fig.update_xaxes(title_text=f'{methods[0][1]} 1' if axis_titles else None, **kw)
        fig.update_yaxes(title_text=f'{methods[0][1]} 2' if axis_titles else None, **kw)
    buttons = []
    for key, label in methods:
        axes = {}
        for k in range(n):
            sfx = '' if k == 0 else str(k + 1)
            if axis_titles:
                axes[f'xaxis{sfx}.title.text'] = f'{label} 1'
                axes[f'yaxis{sfx}.title.text'] = f'{label} 2'
            axes[f'xaxis{sfx}.autorange'] = True
            axes[f'yaxis{sfx}.autorange'] = True
        buttons.append(dict(label=label, method='update', args=[{'visible': [t == key for t in trace_method]}, axes]))
    cname = {'cls': '라벨 클래스', 'set': '세트'}.get(color, color)
    conds = {c for _, c, _, _, _, _ in runs} - {None}     # features.npz 없는 run(None)은 세지 않는다
    title = a.title or f'neck 특징 2차원 배치 — 색: {cname}'
    sub = (['부분집합 ' + ' · '.join(c + '=' + ','.join(sorted(v)) for c, v in subset)] if subset else []) \
        + ([f'입력: {next(iter(conds))}'] if len(conds) == 1 else []) + ['범례를 누르면 그 값을 모든 판에서 같이 숨김']
    top, bottom = 120, 60 + 22 * ((len(items) + 5) // 6)
    yb = 1 + 57 / plot_h
    fig.update_layout(template='plotly_dark', paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, font=dict(color=TEXT),
                      title=dict(text=f'{title}<br><span style="font-size:12px;color:{TEXT2}">{"  ·  ".join(sub)}</span>', x=0.01),
                      # 버튼은 제목 줄 오른쪽 (위 툴바 아래). 눌린 버튼 바탕은 plotly 고정(거의 흰색)이라 글자를 어둡게, 안 눌린 버튼은 회색 바탕
                      updatemenus=[dict(type='buttons', direction='right', buttons=buttons, active=0, showactive=True,
                                        x=1.0, xanchor='right', y=yb, yanchor='middle', pad=dict(l=2, r=2, t=0, b=0),
                                        bgcolor='#9c9c9c', bordercolor='#555555', font=dict(color=SURFACE, size=13))],
                      annotations=list(fig.layout.annotations) + [dict(text='차원 축소 방식', x=1.0, xref='paper', xanchor='right', xshift=-134,
                                                                       y=yb, yref='paper', yanchor='middle', showarrow=False,
                                                                       font=dict(color=TEXT2, size=13))],
                      legend=dict(orientation='h', y=-30 / plot_h, yanchor='top', itemsizing='constant', title=dict(text=f'{cname} ')),
                      height=plot_h + top + bottom, margin=dict(l=30, r=20, t=top, b=bottom), hoverlabel=dict(bgcolor='#2a2a2a'))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.write_html(a.out, include_plotlyjs=True, full_html=True)
    print(f'저장: {a.out} (판 {n}, {R}×{C}, 색 {color} {len(items)}종)')


# ---------------------------------------------------------------- summary
def cmd_summary(a):
    runs = []
    for spec in a.runs:
        title, r = run_title(spec)
        ms = {}
        for p in sorted(glob.glob(os.path.join(r, 'metrics*.csv'))):
            kind = os.path.basename(p)[len('metrics'):-len('.csv')].lstrip('_')
            ms[kind] = {x['cls']: x for x in read_manifest(p)}
        if '' not in ms:
            raise SystemExit(f'{r}/metrics.csv 가 없다')
        runs.append((title, ms))
    if a.group_seeds:
        key = {t: re.sub(r'_s\d+(?=_|$)', '_s*', t) for t, _ in runs}
        order = list(dict.fromkeys(key[t] for t, _ in runs))
        runs = sorted(runs, key=lambda r: order.index(key[r[0]]))
    kinds = [''] + sorted({k for _, ms in runs for k in ms if k})
    L = [f'# 특징 군집도 수치 요약 ({len(runs)} run)', '',
         'knn_same = PCA 공간 k=10 최근접 이웃 중 같은 클래스 비율, knn_same_xobj = 같은 창·같은 물체 인스턴스를 이웃에서 뺀 값, '
         'silhouette = PCA 공간 실루엣. 부분집합 표는 그 인스턴스만으로 다시 센 값 (`metrics --subset`).', '']
    for kind in kinds:
        have = [(t, ms[kind]) for t, ms in runs if kind in ms]
        seen = list(dict.fromkeys(c for _, m in have for c in m if c != 'all'))
        cls = [c for c in NAMES.split(',') if c in seen] + [c for c in seen if c not in NAMES.split(',')] + ['all']   # 클래스 순서 고정
        L += [f'## {"전체" if not kind else "부분집합 " + kind}', '']
        seedkey = lambda t: re.sub(r'_s\d+(?=_|$)', '_s*', t)       # noqa: E731
        for met in ('n', 'knn_same', 'knn_same_xobj', 'silhouette'):
            ex = met == 'knn_same'                       # knn_same 표에는 기대값(all, 클래스 비율 제곱합) 열
            L += [f'### {met}', '', '| 모델 | ' + ' | '.join(cls) + (' | 기대(all)' if ex else '') + ' |',
                  '|---|' + '---:|' * (len(cls) + ex)]
            groups = {}
            for q_, (t, m) in enumerate(have):
                vals = [m[c].get(met, '') if c in m else '' for c in cls] + ([m.get('all', {}).get('knn_expected', '')] if ex else [])
                L.append(f'| {t} | ' + ' | '.join(v or '-' for v in vals) + ' |')
                if a.group_seeds:
                    g = seedkey(t)
                    groups.setdefault(g, []).append(vals)
                    nxt = have[q_ + 1][0] if q_ + 1 < len(have) else None
                    if len(groups[g]) > 1 and (nxt is None or seedkey(nxt) != g):
                        mean = []
                        for q in range(len(vals)):
                            v = [float(x[q]) for x in groups[g] if x[q] not in ('', 'nan')]
                            mean.append(('-' if not v else f'{np.mean(v):g}' if met == 'n' else f'{np.mean(v):.3f}'))
                        L.append(f'| **{g} 평균 ({len(groups[g])})** | ' + ' | '.join(f'**{v}**' for v in mean) + ' |')
            L.append('')
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    print(f'저장: {a.out} (run {len(runs)}, 표 묶음 {len(kinds)})')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    e = sp.add_parser('extract', help='특징 추출 + embed')
    e.add_argument('--src', nargs='+', required=True, help='검수 폴더들 ([이름=]경로; 이름을 주면 src·set = 이름)')
    e.add_argument('--any-status', action='store_true', help='판정(ok)과 관계없이 모든 창의 라벨 (검수 전 폴더)')
    e.add_argument('--limit', type=int, default=0, help='인스턴스를 앞에서 N 개만 (시험용; perplexity 이하면 perplexity 를 낮춘다, 5 이상)')
    e.add_argument('--raw', default='', help='원본 프레임 폴더 (<frame>.png; .onnx·--src-scale 에 필요)')
    e.add_argument('--src-scale', nargs='+', default=[], help='.pt: 이름=S — 그 출처의 창을 원본 프레임에서 배율 S 로 만든다')
    e.add_argument('--model', required=True, help='이름=경로 (.pt 또는 .onnx)')
    e.add_argument('--out', required=True)
    e.add_argument('--names', default=NAMES)
    e.add_argument('--crop', type=int, default=0, help='크롭 크기 (.pt: 창 px, 기본 640 / .onnx: 프레임 px, 기본 896)')
    e.add_argument('--imgsz', type=int, default=0, help='모델 입력 크기 (기본 .pt 640 / .onnx 448)')
    e.add_argument('--device', default='0', help='.pt 의 cuda 번호 (lim.sh -g N 안에서는 0) 또는 cpu')
    e.add_argument('--work', default='', help='.onnx 출력 추가 사본을 둘 폴더 (기본 --out)')
    e.add_argument('--overlay', default='', help='크롭·폴리곤 확인 그림 12장을 저장할 폴더')
    for p in (e, sp.add_parser('embed', help='features.npz 로 2차원·수치·그림만 다시')):
        if p is not e:
            p.add_argument('run', help='features.npz 가 있는 폴더')
            p.add_argument('--out', required=True)
        p.add_argument('--seed', type=int, default=0, help='t-SNE·UMAP random_state')
        p.add_argument('--perplexity', type=float, default=30.0)
        p.add_argument('--color', default='', help='PNG 오른쪽 판의 색 열 (기본 set)')
    n = sp.add_parser('annotate', help='embed.csv 에 열 붙이기 (--meta CSV, --split-yaml)')
    n.add_argument('run', help='embed.csv 가 있는 폴더 (제자리에 쓴다)')
    n.add_argument('--meta', default='', help='붙일 CSV (예: field_collect labels.csv)')
    n.add_argument('--key', nargs='+', default=['folder', 'stem', 'line'], help='열쇠 열 (csv열 또는 csv열=embed열)')
    n.add_argument('--cols', nargs='+', default=[], help='붙일 열 (csv열 또는 csv열=새이름)')
    n.add_argument('--split-yaml', default='', help='학습 yaml → split 열 (train/val/unseen)')
    m = sp.add_parser('metrics', help='부분집합 metrics_<열>_<값>.csv')
    m.add_argument('run')
    m.add_argument('--subset', nargs='+', required=True, help='열=값[,값…] (하나마다 파일 하나)')
    m.add_argument('--out', default='', help='기본 run 폴더')
    h = sp.add_parser('html', help='여러 run embed 를 한 화면 plotly html 로')
    h.add_argument('runs', nargs='+', help='extract 출력 폴더들 ([이름=]폴더)')
    h.add_argument('--out', required=True)
    h.add_argument('--cols', type=int, default=0, help='한 줄 판 수 (기본 run 수)')
    h.add_argument('--color', default='class', help='색 열 (기본 class; set·split·type 등 embed.csv 열)')
    h.add_argument('--subset', nargs='+', default=[], help='열=값[,값…] — 맞는 점만 그림 (여러 개면 모두 맞는 점)')
    h.add_argument('--title', default='', help='제목 문구')
    s = sp.add_parser('summary', help='여러 run metrics 를 한 md 표로')
    s.add_argument('runs', nargs='+', help='run 폴더들 ([이름=]폴더)')
    s.add_argument('--out', required=True)
    s.add_argument('--group-seeds', action='store_true', help='_s0_/_s1_ 만 다른 run 을 묶어 평균 줄')
    a = ap.parse_args()
    {'extract': cmd_extract, 'embed': cmd_embed, 'annotate': cmd_annotate, 'metrics': cmd_metrics,
     'html': cmd_html, 'summary': cmd_summary}[a.cmd](a)


if __name__ == '__main__':
    main()
