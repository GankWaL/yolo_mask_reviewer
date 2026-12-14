#!/usr/bin/env python3
"""원본 프레임의 패턴 창을 결함 모델(.pt, 640 타일 학습)로 자동 라벨링한다 — 학습 타일과 화소 단위로 같은 입력 (2026-12-12).

모델은 "패턴 창 → 배율 축소 → 640 타일(stride 320)" 로 학습·평가했다 (make_window_tiles.py, eval_defects.py). 여기서도 같은 식으로
타일을 만들어 eval_defects.PtDetector 로 추론하고(conf 0.001, retina_masks, max_det 50, 마스크 > 0.5 — 평가와 같음),
타일 검출을 창 좌표 → 프레임 좌표로 되돌려 겹친 타일·창의 중복을 합친다.

  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" ~/jhw/claude-harness/bin/lim.sh -m 8 -- \\
  python scripts/autolabel_defect_windows.py --windows FC/windows.csv --frames FC_raw/images \\
      --model fmix=RUNS/cls5_…/weights/last.pt --robot-scale 0.714 --fixed-scale 0.714 --out OUT \\
      [--all-instances --masking-robot ROBOT.onnx --masking-fixed FIXED.onnx --fixed-inst-min 0.5 \\
       [--fixed-poses POSES.csv --fixed-tracking tracking.yaml]] \\
      [--src-root DIR] [--conf-keep 0.05 --conf-label 0.3] [--device cpu] [--limit N]

입력
  --windows  창 표 (field_collect 의 windows.csv 형식). 쓰는 열: folder, stem, frame_key, x, y, w, h (원본 px), kind (robot|fixed),
             있으면 frame_path·width·height·scale. 창 그림·처음 라벨은 SRC_ROOT/<folder>/{images,labels}/<stem> (SRC_ROOT 기본 = windows 표 폴더).
  --frames   원본 프레임 폴더 (<frame_key>.png, 8비트 1채널). 안 주면 frame_path 열.
  --model    이름=가중치.pt (5클래스·4클래스 모두. 클래스 이름은 체크포인트에서 읽고, 검수 폴더 클래스 번호에는 이름으로 맞춘다).
  --robot-scale / --fixed-scale  추론 창 배율. **모델이 그 장비를 학습한 배율과 맞춘다** (fmix 계열 고정식 0.714, fmix10 계열 1.0).
  --all-instances  프레임마다 마스킹 ONNX(make_defect_patches.Masker, rov 재현)를 다시 돌려 표에 없는 패턴 인스턴스 창을 더한다
             (원본 프레임 전체 라벨링). 창 = make_review_windows.full_window(상자 ±30, 32 배수). 고정식은 점수 ≥ --fixed-inst-min 인스턴스만,
             로봇은 전부 (field_collect 와 같은 규칙). 기존 창과 좌표가 같은 창은 다시 만들지 않는다. 새 창: stem = new_<frame_key>_<x>_<y>
             (그 프레임에 같은 stem 이 이미 있으면 new_<frame_key>_<x>_<y>_<w>_<h>),
             folder = extra_windows, win_src = pattern_new.
  --fixed-poses CSV --fixed-tracking tracking.yaml  (--all-instances 와 함께. 2026-12-14)
             고정식 새 창을 만들기 전에 rov 추적 단계(TrackingBlock)의 마스크↔task 매칭을 한다: task 포즈(베이스 mm)를 왜곡 포함 투영 →
             인스턴스 실루엣까지 거리(안이면 0, 밖이면 외곽 윤곽까지 최단 px)가 가장 짧은 task 를 고르고, 거리 ≤ max_match_distance_mm × 그
             task 깊이의 px/mm 이면 짝. 후보(is_candidate) task 도 넣는다. 짝 없는 인스턴스는 창을 만들지 않는다 (배경 판·레일 등).
             포즈 표(1줄 = 프레임 × task): frame_key, x_sweep_mm, task_id, x_mm·y_mm·z_mm, 카메라 cam_x_mm·cam_y_mm·cam_z_mm·cam_qw·qx·qy·qz.
             rov 와 다른 점: ① 카메라 외부 파라미터는 tracking.yaml 이 아니라 그 프레임 촬영 때 값(포즈 표)을 쓴다 (내부 파라미터·허용은 yaml).
             ② x_sweep_mm > 0 프레임(저장 포즈로 현장 판정이 재현되지 않는 터널 시기, 후보 포즈가 없는 DB 묶음)은 task 를 벨트 방향 ±x_sweep_mm (10 mm 간격)
             옮긴 점까지 보고, 허용 안에 드는 점이 하나라도 있으면 짝. 카메라 = device 열의 숫자(rov ParseCameraId).
             포즈 표에 없는 프레임은 지금처럼 창을 만들고 windows_used.csv task_match = nopose. 로봇 프레임·기존 창은 건드리지 않는다.
  --limit N  프레임 N 장만 (전체에서 고르게 건너뛰며 고른다 — 폴더·장비가 섞이게. 시험용).

처리 규칙
  창 그림   frame[y:y+h, x:x+w] → 각 변 max(32, round(변·S/32)·32) 로 INTER_AREA 축소 (make_window_tiles.job 과 같은 식).
  타일      640 보다 작은 변은 오른쪽·아래 0 채움, 시작점 make_window_tiles.starts (stride 320, 끝 맞춤).
            로봇은 타일 패턴 비율(원본 crop 의 pattern_weight w ≥ 0.5 를 창 크기로 줄인 것의 평균) < --min-pattern-robot(0.1) 이면 추론하지 않는다.
            학습 타일은 "라벨이 있으면 패턴 비율이 낮아도 남김" 이었지만 추론에는 라벨이 없으므로 해당 없다. 고정식은 --min-pattern-fixed(0) 이라 전부.
  합치기    타일 검출(conf ≥ --conf-keep)을 창 좌표로 옮겨 같은 자국을 합친다:
            - conf 내림차순. 남은 검출 중 가장 높은 것이 대표, 대표와만 견준다 (합집합이 연쇄로 커지지 않게).
            - 같은 자국 = 마스크 IoU ≥ 0.1 또는 교집합 ÷ 작은 쪽 넓이 ≥ 0.5 (타일 경계에 잘린 조각이 온전한 마스크에 든 경우).
            - 클래스 = 대표 클래스, conf = 대표 conf, 마스크 = 대표 클래스 검출들의 합집합. 클래스가 갈린 묶음은 cls_votes 에 남는다.
            - tile_edge = 묶음의 검출이 모두 타일 경계(창 끝 제외) 2 px 안에 닿음 (잘린 조각일 수 있음).
            - 두 번째 통과(1회만): 위 묶음끼리 같은 규칙을 한 번 더, **클래스가 같은 묶음끼리만** 견준다. 대표가 타일에 잘린 조각이면
              반대쪽 조각이 대표에는 안 닿고 묶음 합집합에만 닿아 따로 남기 때문이다. 이 결과가 labels_auto·dets.csv 의 poly·mask 가 된다.
              라벨 파일에는 마스크의 떨어진 조각마다 한 줄로 쓴다 (다리 폴리곤은 검수 툴 저장 때 안쪽이 채워진다). dets.csv poly 는 검출 1줄 그대로.
            프레임 좌표(X = x + u·w/W)로 옮긴 뒤, 창이 둘 이상인 프레임만 **서로 다른 창의 검출끼리** 같은 규칙으로 한 번 더 합친다
            (같은 창 검출은 다시 묶지 않는다). 창 둘이 묶인 줄(n_windows ≥ 2)의 mask 는 프레임 합집합, poly 는 대표 창 부분이다.

출력 OUT/
  tile_dets.csv    합치기 전 타일 검출 (conf ≥ conf-keep): frame_key, stem, tx, ty, cls_id, cls_name, conf, 타일 px 상자 bx·by·bw·bh, area(타일 px), tile_edge, pattern
  dets.csv         프레임에서 합친 검출 (열 설명은 docs/manual.md). 마스크 = 프레임 px 상자 크기 packbits base64 (make_field_review_windows.mb_decode(s, w, h))
  frames.csv       프레임 1줄. n_tiles·max_conf·max_conf_<클래스>·n_det_03·max_conf_nd·n_nd_03 은 eval_defects.py --dump-frames 와 같은 열·같은 뜻
                   (합치기 전 타일 검출 conf ≥ 0.001 전부, not_defect 는 max_conf 에서 빼고 _nd 열로). 끝에 n_windows, n_new_windows, n_det, n_label.
  windows_used.csv 쓴 창 전부 (기존 + 새 창). 입력 표의 열 + infer_w, infer_h, n_tiles, n_tiles_skip, n_det, n_label_auto(모델 라벨 줄 수 —
                   입력 표의 n_label(처음 라벨 수)은 그대로 둔다), score, diff, reproduced.
                   --fixed-poses 때만 task_match 열: 고정식 새 창 matched(rov 규칙) · matched_sweep(x_sweep 프레임) · nopose(포즈 없음), 그 밖은 빈 값.
  skipped_instances.csv  (--fixed-poses 때) 짝이 없어 창을 만들지 않은 인스턴스: frame_key, device, date, 인스턴스 상자 bx·by·bw·bh, 만들었을 창
                   win_x·win_y·win_w·win_h, score(마스킹 점수), dist_px(실루엣까지 거리), limit_px(허용), near_task, x_sweep_mm, n_tasks.
                   같은 창을 짝 있는 인스턴스가 만들거나 기존 창과 같은 좌표인 인스턴스는 넣지 않는다.
  review/<folder>/ 검수 툴(yolo_mask_reviewer)로 여는 폴더. images = 원래 창 그림 하드링크, labels = 처음 라벨 복사, labels_auto = 모델 라벨
                   (conf ≥ conf-label, 창 정규화 YOLO seg, 떨어진 조각마다 한 줄), manifest.csv·dataset.yaml(path 만 고침)·review_state.json(auto 메타: source, score, diff).
  review/extra_windows/  새 창 (--all-instances). images = 새로 만든 창 그림(검수 배율 0.714), labels = 모델 라벨.
  라벨은 정규화 좌표라 고정식을 1.0 배로 추론해도 0.714 배 창 그림에 그대로 맞는다.

이어 하기: 결과는 프레임 단위(그 프레임의 창 전부 — 프레임 합치기에 창이 다 필요하다)로 흘려 쓰고 frames.csv 한 줄을 마지막에 쓴다.
다시 돌리면 frames.csv 에 있는 프레임은 건너뛰고, 다른 표에 남은 끝나지 않은 프레임의 줄은 지운다. 옵션이 다르면 멈춘다 (OUT/run.yaml).
GPU 를 쓰려면 --device 0 (CUDA_DEVICE_ORDER=PCI_BUS_ID). 기존 데이터 폴더는 읽기만 하고, 새 파일은 임시 파일 → os.replace 로 쓴다.
"""
import argparse
import base64
import collections
import csv
import json
import os
import sys
import time

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from eval_defects import PtDetector, nd_ids  # noqa: E402
from make_review_windows import full_window  # noqa: E402
from make_window_tiles import starts  # noqa: E402
from mask_reviewer import maskops  # noqa: E402
from mask_reviewer.dataset import load_names  # noqa: E402
from preprocess_dataset import pattern_weight  # noqa: E402

ALIGN = 32            # 창 크기 배수 (make_field_review_windows.py --align)
MARGIN = 30           # 패턴 상자 여유 (rov mask_margin)
EDGE_PX = 2           # tile_edge 판정 거리 (run_c4_p23.py WEDGE_PX)
MERGE_IOU = 0.1       # 같은 자국: 마스크 IoU
MERGE_CONTAIN = 0.5   #          또는 교집합 ÷ 작은 쪽
REVIEW_SCALE = 0.714  # 검수 창 그림 배율 (field_collect 창 그림과 같음)
EXTRA = 'extra_windows'
TILE_FIELDS = ['frame_key', 'stem', 'tx', 'ty', 'cls_id', 'cls_name', 'conf', 'bx', 'by', 'bw', 'bh', 'area', 'tile_edge', 'pattern']
DET_FIELDS = ['frame_key', 'kind', 'folder', 'stem', 'det_id', 'cls_id', 'cls_name', 'conf', 'x', 'y', 'w', 'h', 'area',
              'n_merged', 'n_windows', 'cls_votes', 'tile_edge', 'label', 'poly', 'mask']
WIN_EXTRA = ['infer_w', 'infer_h', 'n_tiles', 'n_tiles_skip', 'n_det', 'n_label_auto', 'score', 'diff', 'reproduced']
RUN_KEYS = ['windows', 'frames', 'src_root', 'model', 'robot_scale', 'fixed_scale', 'tile', 'stride', 'min_pattern_robot',
            'min_pattern_fixed', 'conf_keep', 'conf_label', 'all_instances', 'masking_robot', 'masking_fixed', 'fixed_inst_min',
            'fixed_poses', 'fixed_tracking']
OPT_KEYS = ['fixed_poses', 'fixed_tracking']   # 안 주면 run.yaml 에 쓰지 않는다 (예전 출력과 같게)
SKIP_FIELDS = ['frame_key', 'device', 'date', 'bx', 'by', 'bw', 'bh', 'win_x', 'win_y', 'win_w', 'win_h', 'score', 'dist_px', 'limit_px',
               'near_task', 'x_sweep_mm', 'n_tasks']
csv.field_size_limit(2 ** 31 - 1)   # dets.csv mask 는 큰 not_defect 면 수십만 글자 (기본 상한 131072). 읽는 쪽도 같은 줄이 필요하다


# ---------------------------------------------------------------- 창·타일 (make_window_tiles.py 와 같은 식)
def win_size(n, s):
    return max(ALIGN, int(round(n * s / ALIGN)) * ALIGN)


def window_image(frame, x, y, w, h, s):
    """원본 프레임 → (원본 crop, s 배 창 그림 uint8)."""
    crop = frame[y:y + h, x:x + w]
    return crop, cv2.resize(crop, (win_size(w, s), win_size(h, s)), interpolation=cv2.INTER_AREA)


def tile_plan(crop, win, tile, stride, min_pattern):
    """창 그림 → (0 채운 창, [(tx, ty, 패턴 비율 또는 None)], 버린 타일 수). min_pattern ≤ 0 이면 패턴 비율을 재지 않는다."""
    H, W = win.shape
    Wp, Hp = max(W, tile), max(H, tile)
    pw = None
    if min_pattern > 0:
        pw = cv2.resize(pattern_weight(crop)[3], (W, H), interpolation=cv2.INTER_AREA) >= 0.5
    if (Wp, Hp) != (W, H):
        win = cv2.copyMakeBorder(win, 0, Hp - H, 0, Wp - W, cv2.BORDER_CONSTANT, value=0)
        if pw is not None:
            pw = np.pad(pw, ((0, Hp - H), (0, Wp - W)))
    out, skip = [], 0
    for ty in starts(Hp, tile, stride):
        for tx in starts(Wp, tile, stride):
            pf = None if pw is None else float(pw[ty:ty + tile, tx:tx + tile].mean())
            if pf is not None and pf < min_pattern:
                skip += 1
                continue
            out.append((tx, ty, pf))
    return win, out, skip


# ---------------------------------------------------------------- 검출 합치기
def overlap(a, b):
    """(마스크 IoU, 교집합 ÷ 작은 쪽 넓이). 검출은 상자 x0,y0,x1,y1(끝 제외) + 상자 로컬 마스크 m."""
    ix0, iy0 = max(a['x0'], b['x0']), max(a['y0'], b['y0'])
    ix1, iy1 = min(a['x1'], b['x1']), min(a['y1'], b['y1'])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0, 0.0
    inter = int(np.count_nonzero(a['m'][iy0 - a['y0']:iy1 - a['y0'], ix0 - a['x0']:ix1 - a['x0']]
                                 & b['m'][iy0 - b['y0']:iy1 - b['y0'], ix0 - b['x0']:ix1 - b['x0']]))
    if not inter:
        return 0.0, 0.0
    return inter / (a['area'] + b['area'] - inter), inter / min(a['area'], b['area'])


def combine(rep, mem):
    same = [d for d in mem if d['cls'] == rep['cls']]
    x0, y0 = min(d['x0'] for d in same), min(d['y0'] for d in same)
    x1, y1 = max(d['x1'] for d in same), max(d['y1'] for d in same)
    m = np.zeros((y1 - y0, x1 - x0), bool)
    for d in same:
        m[d['y0'] - y0:d['y1'] - y0, d['x0'] - x0:d['x1'] - x0] |= d['m']
    out = dict(rep)
    votes = collections.Counter()
    for d in mem:
        votes.update(d['votes'])
    out.update(x0=x0, y0=y0, x1=x1, y1=y1, m=m, area=int(m.sum()), votes=votes, n=sum(d['n'] for d in mem),
               edge=int(all(d['edge'] for d in mem)), srcs=set().union(*(d['srcs'] for d in mem)))
    return out


def merge(dets, same_cls=False, cross_src=False, iou_min=MERGE_IOU, contain_min=MERGE_CONTAIN):
    """같은 자국 묶기 (위 docstring 규칙). dets 의 srcs = 출처 집합(창 단계는 타일, 프레임 단계는 창 — n_windows 에 쓴다).
    same_cls: 대표와 클래스가 같은 것만 견준다 (창 단계 두 번째 통과). cross_src: 대표와 출처가 겹치지 않는 것만 견준다 (프레임 단계 = 다른 창끼리)."""
    order = sorted(range(len(dets)), key=lambda i: -dets[i]['conf'])
    used = [False] * len(dets)
    out = []
    for k, i in enumerate(order):
        if used[i]:
            continue
        used[i] = True
        rep = dets[i]
        mem = [rep]
        for j in order[k + 1:]:
            if used[j]:
                continue
            o = dets[j]
            if (same_cls and o['cls'] != rep['cls']) or (cross_src and rep['srcs'] & o['srcs']):
                continue
            iou, cont = overlap(rep, o)
            if iou >= iou_min or cont >= contain_min:
                used[j] = True
                mem.append(o)
        out.append(combine(rep, mem))
    return out


# ---------------------------------------------------------------- 라벨 줄·마스크 인코딩
def enc(m):
    return base64.b64encode(np.packbits(m.astype(np.uint8).ravel()).tobytes()).decode()


def mask_line(cls, m, x0, y0, W, H, RW, RH):
    """상자 로컬 마스크 m(창 px 상자 원점 x0,y0) → 창 정규화 YOLO seg 줄. 검수 그림(RW×RH)에서 툴 저장 왕복에 살아남지 못하면 None."""
    pad = np.pad(m, 1).astype(np.uint8)
    poly = maskops.mask_to_polygon(pad.astype(bool), 0.7, 0.0)
    if poly is not None:
        poly = poly - 1 + [x0, y0]
        norm = poly / [W, H]
        if maskops.mask_to_yolo_line(cls, maskops.polygon_to_mask(norm * [RW, RH], RH, RW), RW, RH, 0.7, 0.0):
            return maskops.yolo_line(cls, norm, 1.0, 1.0)
    return None


def whole_line(cls, d, W, H, RW, RH):
    """창 검출 전체 → 한 줄 (조각이 여럿이면 다리 폴리곤). dets.csv 의 poly 열에만 쓴다 (예전 출력과 같게).
    검수 그림(RW×RH)에서 툴 저장 왕복에 사라질 만큼 작으면 검수 그림 px 에서 팽창 → 상자."""
    return mask_line(cls, d['m'], d['x0'], d['y0'], W, H, RW, RH) or small_line(cls, d, W, H, RW, RH)


def det_line(cls, d, W, H, RW, RH):
    """창 검출 → 라벨 줄 목록: 마스크의 8-연결 조각마다 한 줄 (면적 내림차순). 다리 폴리곤은 검수 툴이 1px 선으로 칠하고
    저장 때 바깥 윤곽 하나로 다시 써 안쪽이 채워지므로 쓰지 않는다. 툴 저장 왕복에 살아남는 조각만 쓰고, 하나도 없으면
    검출 전체에 작은 검출 대체 경로(small_line)를 한 번 적용한다. 조각이 하나면 whole_line 과 같다."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(d['m'].astype(np.uint8), connectivity=8)
    if n <= 2:
        return [whole_line(cls, d, W, H, RW, RH)]
    out = []
    for i in sorted(range(1, n), key=lambda i: -st[i, cv2.CC_STAT_AREA]):
        x, y, w, h = (int(st[i, q]) for q in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        ln = mask_line(cls, lab[y:y + h, x:x + w] == i, d['x0'] + x, d['y0'] + y, W, H, RW, RH)
        if ln:
            out.append(ln)
    return out or [small_line(cls, d, W, H, RW, RH)]


def small_line(cls, d, W, H, RW, RH):
    """툴 저장 왕복에 사라질 만큼 작은 검출 → 검수 그림 px 에서 팽창한 마스크의 줄, 그래도 안 되면 상자."""
    sx, sy = RW / W, RH / H
    rx0, ry0 = int(d['x0'] * sx), int(d['y0'] * sy)
    rx1, ry1 = max(rx0 + 1, int(np.ceil(d['x1'] * sx))), max(ry0 + 1, int(np.ceil(d['y1'] * sy)))
    rx1, ry1 = min(rx1, RW), min(ry1, RH)
    mr = np.zeros((RH, RW), np.uint8)
    mr[ry0:ry1, rx0:rx1] = cv2.resize(d['m'].astype(np.uint8), (rx1 - rx0, ry1 - ry0), interpolation=cv2.INTER_NEAREST)
    if not mr.any():
        mr[(ry0 + ry1) // 2, (rx0 + rx1) // 2] = 1
    k = np.ones((3, 3), np.uint8)
    for _ in range(3):
        mr = cv2.dilate(mr, k)
        ln = maskops.mask_to_yolo_line(cls, mr.astype(bool), RW, RH, 0.7, 0.0)
        if ln:
            return ln
    cx, cy, half = (rx0 + rx1) / 2, (ry0 + ry1) / 2, max((rx1 - rx0) / 2, (ry1 - ry0) / 2, 3.0)
    box = np.clip(np.array([[cx - half, cy - half], [cx + half, cy - half], [cx + half, cy + half], [cx - half, cy + half]]), 0, [RW, RH])
    return maskops.yolo_line(cls, box, RW, RH)


def lines_union(lines, RW, RH):
    m = np.zeros((RH, RW), bool)
    for ln in lines:
        p = maskops.parse_yolo_line(ln, RW, RH)
        if p:
            m |= maskops.polygon_to_mask(p[1], RH, RW)
    return m


# ---------------------------------------------------------------- 파일 쓰기
def atomic_write(path, data, mode='w'):
    tmp = path + '.tmp'
    with open(tmp, mode, **({} if 'b' in mode else {'encoding': 'utf-8'})) as f:
        f.write(data)
    os.replace(tmp, path)


def write_png(path, img):
    tmp = path + '.tmp.png'
    cv2.imwrite(tmp, img)
    os.replace(tmp, path)


def read_rows(path):
    if not os.path.exists(path):
        return None, []
    with open(path, newline='', encoding='utf-8') as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)


def write_rows(path, fields, rows):
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        wr.writeheader()
        wr.writerows(rows)
    os.replace(tmp, path)


class Appender:
    """CSV 를 이어 쓴다 (헤더는 처음 한 번). 이어 하기 때 끝나지 않은 프레임의 줄은 먼저 지운다."""

    def __init__(self, path, fields, done, key='frame_key'):
        old_fields, rows = read_rows(path)
        if old_fields is not None:
            if old_fields != fields:
                sys.exit(f'열이 다름 (다른 버전의 출력?): {path}')
            keep = [r for r in rows if r[key] in done]
            if len(keep) != len(rows):
                write_rows(path, fields, keep)
        self.f = open(path, 'a', newline='', encoding='utf-8')
        self.w = csv.DictWriter(self.f, fieldnames=fields, extrasaction='ignore')
        if old_fields is None:
            self.w.writeheader()

    def write(self, rows):
        self.w.writerows(rows)

    def flush(self):
        self.f.flush()
        os.fsync(self.f.fileno())


# ---------------------------------------------------------------- rov 추적 단계 매칭 (--fixed-poses, --fixed-tracking)
# rov src/libs/vision/app/src/block/tracking_block.cpp 의 ProjectPoint · PointToSilhouetteDistancePx · 마스크↔task 매칭과 같은 식.
SWEEP_STEP_MM = 10.0  # x_sweep_mm 를 쓰는 프레임에서 벨트 방향으로 옮기는 간격


def quat_to_R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class RigCamera:
    """tracking.yaml 카메라 1대. center 는 생성자처럼 z 만 belt_center_z_mm 만큼 옮긴다 (top_up 초점 원점 → 베이스 좌표계)."""

    def __init__(self, e, belt_center_z_mm):
        self.name = e['name']
        self.K = np.array(e['cam_intrinsic'], float).reshape(3, 3)
        self.dist = [float(v) for v in e['cam_dist_coeffs']]
        self.R_wc = np.array(e['cam_rotation'], float).reshape(3, 3)
        self.R_cw = self.R_wc.T
        self.center = np.array(e['cam_center'], float)
        self.center[2] -= belt_center_z_mm

    def with_pose(self, center_mm, q_wxyz):
        """외부 파라미터만 그 프레임 촬영 때 값(베이스 mm, 카메라 → 베이스 사원수 wxyz)으로 바꾼 사본. 내부 파라미터는 tracking.yaml 그대로."""
        c = object.__new__(RigCamera)
        c.__dict__.update(self.__dict__)
        c.R_wc = quat_to_R(*q_wxyz)
        c.R_cw = c.R_wc.T
        c.center = np.asarray(center_mm, float)
        return c

    def project(self, p_mm):
        """베이스 좌표 mm → (픽셀 (u, v), px/mm). 카메라 뒤면 None. Brown-Conrady 왜곡 포함."""
        pc = self.R_cw @ (np.asarray(p_mm, float) - self.center)
        if pc[2] <= 0:
            return None
        x, y = pc[0] / pc[2], pc[1] / pc[2]
        k1, k2, p1, p2, k3 = self.dist
        r2 = x * x + y * y
        rad = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        K = self.K
        return (K[0, 0] * xd + K[0, 1] * yd + K[0, 2], K[1, 1] * yd + K[1, 2]), 0.5 * (K[0, 0] + K[1, 1]) / pc[2]


def parse_camera_id(s):
    """rov ParseCameraId: 'side_cam_4', 'cam4', '4' → 4 (처음 나오는 숫자열). 없으면 -1."""
    d = ''.join(c if c.isdigit() else ' ' for c in str(s)).split()
    return int(d[0]) if d else -1


def load_tracking(path):
    y = yaml.safe_load(open(path, encoding='utf-8'))
    cams = {int(e['camera_id']): RigCamera(e, float(y['belt_center_z_mm'])) for e in y['cameras']}
    return cams, float(y['max_match_distance_mm'])


def load_task_poses(path):
    """포즈 표 → {frame_key: dict(sweep, cam=(중심 mm, 사원수 wxyz), tasks=[(task_id, 베이스 mm)])}.
    후보(is_candidate) task 도 매칭에 넣는다 (rov 와 같음: 후보와 짝지어진 마스크도 제품 위다)."""
    out = {}
    for r in read_rows(path)[1]:
        f = out.setdefault(r['frame_key'], dict(
            sweep=float(r['x_sweep_mm'] or 0),
            cam=((float(r['cam_x_mm']), float(r['cam_y_mm']), float(r['cam_z_mm'])),
                 tuple(float(r[k]) for k in ('cam_qw', 'cam_qx', 'cam_qy', 'cam_qz'))),
            tasks=[]))
        f['tasks'].append((r['task_id'], (float(r['x_mm']), float(r['y_mm']), float(r['z_mm']))))
    return out


def task_points(cam, tasks, sweep):
    """task → 이미지 투영점 [(task_id, (u, v), px/mm)]. rov 처럼 월드 X 내림차순(같은 거리면 앞선 task). 카메라 뒤는 뺀다.
    sweep > 0 이면 task 마다 x 를 ±sweep mm (SWEEP_STEP_MM 간격) 옮긴 점을 모두 넣는다."""
    out = []
    for tid, p in sorted(tasks, key=lambda t: -t[1][0]):
        dxs = np.arange(-sweep, sweep + SWEEP_STEP_MM / 2, SWEEP_STEP_MM) if sweep > 0 else [0.0]
        for dx in dxs:
            pr = cam.project((p[0] + dx, p[1], p[2]))
            if pr:
                out.append((tid, pr[0], pr[1]))
    return out


def silhouette_distance(pt, bbox, mask, contours):
    """rov PointToSilhouetteDistancePx: 반올림한 점이 실루엣 픽셀이면 0, 아니면 외곽 윤곽까지 최단 거리(px). 윤곽이 없으면 inf."""
    bx, by, bw, bh = bbox
    px, py = int(np.floor(pt[0] + 0.5)), int(np.floor(pt[1] + 0.5))     # std::lround (양수 범위)
    if bx <= px < bx + bw and by <= py < by + bh and mask[py - by, px - bx]:
        return 0.0
    best = float('inf')
    for c in contours:
        sd = cv2.pointPolygonTest(c, (float(pt[0] - bx), float(pt[1] - by)), True)
        if sd >= 0:
            return 0.0
        best = min(best, -sd)
    return best


def match_instance(bbox, mask, pts, max_mm, any_point=False):
    """마스크 하나 ↔ task. pts = task_points() 결과. 반환 (짝 여부, 거리 px, 허용 px, task_id).
    rov(any_point=False): 실루엣까지 거리가 가장 짧은 투영점 하나를 고르고, 거리 ≤ max_mm × 그 점 깊이의 px/mm 이면 짝.
    any_point=True (x_sweep 프레임): 허용 안에 드는 점이 하나라도 있으면 짝. 보고값은 거리/허용 비가 가장 작은 점."""
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, key = None, None
    for t, uv, ppm in pts:
        d = silhouette_distance(uv, bbox, mask, contours)
        limit = max_mm * ppm if max_mm > 0 and ppm > 0 else float('inf')
        k = d / limit if any_point else d
        if best is None or k < key:
            best, key = (d, limit, t), k
    if best is None:
        return False, float('inf'), 0.0, ''
    return best[0] <= best[1], best[0], best[1], best[2]


# ---------------------------------------------------------------- 본체
class Labeler:
    def __init__(self, a, review_names):
        self.a = a
        name, path = a.model.split('=', 1)
        self.model_name = name
        self.det = PtDetector(os.path.expanduser(path), a.tile, 0.001, a.device)
        self.names = {int(k): str(v) for k, v in self.det.names.items()}
        self.nd = nd_ids(self.names)
        self.dnames = [self.names[c] for c in sorted(self.names) if c not in self.nd]   # 결함 클래스 (dump 열 순서)
        inv = {n: i for i, n in review_names.items()}
        miss = [n for n in self.names.values() if n not in inv]
        if miss:
            sys.exit(f'검수 폴더 클래스 이름에 없는 모델 클래스: {miss} (검수 이름 {review_names})')
        self.to_review = {c: inv[n] for c, n in self.names.items()}
        self.maskers = {}
        self.stats = collections.Counter()

    def masker(self, kind):
        if kind not in self.maskers:
            import make_defect_patches as mp
            self.maskers[kind] = mp.Masker(self.a.masking_robot if kind == 'robot' else self.a.masking_fixed)
        return self.maskers[kind]

    def infer_window(self, frame, r, fr_stat):
        """창 하나 → (창 합친 검출, 타일 검출 행, 창 정보)."""
        a = self.a
        kind = r['kind']
        s = a.robot_scale if kind == 'robot' else a.fixed_scale
        minp = a.min_pattern_robot if kind == 'robot' else a.min_pattern_fixed
        x, y, w, h = (int(r[k]) for k in ('x', 'y', 'w', 'h'))
        crop, win = window_image(frame, x, y, w, h, s)
        H, W = win.shape
        winp, tiles, skip = tile_plan(crop, win, a.tile, a.stride, minp)
        T = a.tile
        dets, trows = [], []
        for tx, ty, pf in tiles:
            preds = self.det(np.ascontiguousarray(winp[ty:ty + T, tx:tx + T]))
            fr_stat['n_tiles'] += 1
            for c, sc, m in preds:                    # frames.csv: eval_defects.dump_rows 와 같은 셈 (conf ≥ 0.001 전부)
                if c in self.nd:
                    fr_stat['max_conf_nd'] = max(fr_stat['max_conf_nd'], sc)
                    fr_stat['n_nd_03'] += int(sc >= 0.3)
                else:
                    fr_stat['max_conf'] = max(fr_stat['max_conf'], sc)
                    k = f'max_conf_{self.names[c]}'
                    fr_stat[k] = max(fr_stat[k], sc)
                    fr_stat['n_det_03'] += int(sc >= 0.3)
                if sc < a.conf_keep:
                    continue
                sub = m[:max(0, min(T, H - ty)), :max(0, min(T, W - tx))]   # 0 채움 밖은 자른다
                ys, xs = np.nonzero(sub)
                if ys.size == 0:
                    continue
                bx0, by0, bx1, by1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
                edge = int((tx > 0 and bx0 <= EDGE_PX) or (ty > 0 and by0 <= EDGE_PX)
                           or (tx + T < W and T - bx1 <= EDGE_PX) or (ty + T < H and T - by1 <= EDGE_PX))
                lm = sub[by0:by1, bx0:bx1].copy()
                dets.append(dict(cls=c, conf=sc, x0=tx + bx0, y0=ty + by0, x1=tx + bx1, y1=ty + by1, m=lm, area=int(lm.sum()),
                                 votes=collections.Counter({self.names[c]: 1}), n=1, edge=edge, srcs={(tx, ty)}))
                trows.append(dict(frame_key=r['frame_key'], stem=r['stem'], tx=tx, ty=ty, cls_id=c, cls_name=self.names[c], conf=sc,
                                  bx=bx0, by=by0, bw=bx1 - bx0, bh=by1 - by0, area=int(lm.sum()), tile_edge=edge,
                                  pattern='' if pf is None else round(pf, 3)))
        self.stats['tile_dets'] += len(dets)
        merged = merge(merge(dets), same_cls=True)   # 두 번째 통과: 대표에 안 닿고 묶음 합집합에만 닿은 같은 클래스 조각 (1회만)
        info = dict(W=W, H=H, n_tiles=len(tiles), skip=skip, win=win, s=s)
        return merged, trows, info

    def new_windows(self, frame, kind):
        """마스킹 ONNX 로 찾은 패턴 인스턴스 → [(창 좌표, bbox, bbox 로컬 마스크, 점수)] (고정식은 점수 ≥ fixed_inst_min 만)."""
        hh, ww = frame.shape
        out = []
        for bbox, m, sc in self.masker(kind)(frame):
            if kind == 'fixed' and sc < self.a.fixed_inst_min:
                continue
            out.append((full_window(bbox, ww, hh, MARGIN, ALIGN), bbox, m, sc))
        return out


def pick_frames(order, limit):
    if not limit or limit >= len(order):
        return order
    step = len(order) / limit
    return [order[int(i * step)] for i in range(limit)]


def new_stem(fk, x, y, w, h, used):
    """새 창 stem. 기본 new_<fk>_<x>_<y>, 그 프레임 rows 에 이미 있으면 (x,y 같고 w,h 만 다른 창) new_<fk>_<x>_<y>_<w>_<h>."""
    stem = f'new_{fk}_{x}_{y}'
    return f'{stem}_{w}_{h}' if stem in used else stem


def frame_det(d, r, info, line):
    """창 검출 → 프레임 px 검출 (상자·마스크를 w/W 배로)."""
    x, y, w, h = (int(r[k]) for k in ('x', 'y', 'w', 'h'))
    sx, sy = w / info['W'], h / info['H']
    X0, Y0 = x + int(round(d['x0'] * sx)), y + int(round(d['y0'] * sy))
    X1, Y1 = max(X0 + 1, x + int(round(d['x1'] * sx))), max(Y0 + 1, y + int(round(d['y1'] * sy)))
    m = cv2.resize(d['m'].astype(np.uint8), (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_NEAREST).astype(bool)
    if not m.any():
        m[m.shape[0] // 2, m.shape[1] // 2] = True
    return dict(d, x0=X0, y0=Y0, x1=X1, y1=Y1, m=m, area=int(m.sum()), srcs={r['stem']},
                stem=r['stem'], folder=r['folder'], kind=r['kind'], poly=line.split(' ', 1)[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--windows', required=True, help='창 표 (field_collect windows.csv 형식)')
    ap.add_argument('--frames', default=None, help='원본 프레임 폴더 (<frame_key>.png). 안 주면 frame_path 열')
    ap.add_argument('--src-root', default=None, help='창 그림·처음 라벨 폴더의 뿌리 (기본: windows 표가 있는 폴더)')
    ap.add_argument('--model', required=True, help='이름=가중치.pt')
    ap.add_argument('--robot-scale', type=float, default=0.714)
    ap.add_argument('--fixed-scale', type=float, default=0.714, help='모델이 고정식을 학습한 배율 (fmix 0.714, fmix10 1.0)')
    ap.add_argument('--tile', type=int, default=640)
    ap.add_argument('--stride', type=int, default=320)
    ap.add_argument('--min-pattern-robot', type=float, default=0.1)
    ap.add_argument('--min-pattern-fixed', type=float, default=0.0)
    ap.add_argument('--conf-keep', type=float, default=0.05, help='표(tile_dets·dets)에 남기고 합치는 하한')
    ap.add_argument('--conf-label', type=float, default=0.3, help='라벨 파일에 쓰는 하한')
    ap.add_argument('--all-instances', action='store_true', help='마스킹 ONNX 로 표에 없는 패턴 창을 더한다')
    ap.add_argument('--masking-robot', default=None)
    ap.add_argument('--masking-fixed', default=None)
    ap.add_argument('--fixed-inst-min', type=float, default=0.5, help='새 고정식 창의 패턴 인스턴스 점수 하한')
    ap.add_argument('--fixed-poses', default=None, help='고정식 task 포즈 표 (프레임별). 주면 task 와 짝 없는 인스턴스는 새 창을 만들지 않는다')
    ap.add_argument('--fixed-tracking', default=None, help='rov 고정식 tracking.yaml (내부 파라미터, max_match_distance_mm)')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--limit', type=int, default=0, help='프레임 수 (고르게 골라서, 시험용)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    for k in ('windows', 'frames', 'src_root', 'masking_robot', 'masking_fixed', 'fixed_poses', 'fixed_tracking', 'out'):
        if getattr(a, k):
            setattr(a, k, os.path.abspath(os.path.expanduser(getattr(a, k))))
    a.src_root = a.src_root or os.path.dirname(a.windows)
    if a.all_instances and not (a.masking_robot and a.masking_fixed):
        sys.exit('--all-instances 에는 --masking-robot, --masking-fixed 가 필요하다')

    os.makedirs(a.out, exist_ok=True)
    if bool(a.fixed_poses) != bool(a.fixed_tracking) or (a.fixed_poses and not a.all_instances):
        sys.exit('--fixed-poses 와 --fixed-tracking 은 함께, --all-instances 와 같이 쓴다')
    run = {k: getattr(a, k) for k in RUN_KEYS if not (k in OPT_KEYS and getattr(a, k) is None)}
    run_path = os.path.join(a.out, 'run.yaml')
    if os.path.exists(run_path):
        old = yaml.safe_load(open(run_path, encoding='utf-8'))
        diff = {k: (old.get(k), v) for k, v in run.items() if old.get(k) != v}
        if diff:
            sys.exit(f'OUT 의 이전 실행과 옵션이 다름 → 다른 --out 을 쓴다: {diff}')
    else:
        atomic_write(run_path, yaml.safe_dump(run, allow_unicode=True, sort_keys=False))

    in_fields, wrows = read_rows(a.windows)
    by_frame = collections.OrderedDict()
    for r in wrows:
        by_frame.setdefault(r['frame_key'], []).append(r)
    frames = pick_frames(list(by_frame), a.limit)
    folders = sorted({r['folder'] for r in wrows})
    review_names = load_names(os.path.join(a.src_root, folders[0])) if folders else {}

    lab = Labeler(a, review_names or {})
    if not review_names:
        review_names = dict(lab.names)
    print(f'모델 {lab.model_name}: 클래스 {lab.names} (not_defect id {sorted(lab.nd)}), 검수 이름 {review_names}', flush=True)

    fr_path = os.path.join(a.out, 'frames.csv')
    fr_fields = ['model', 'frame', 'kind', 'n_tiles', 'max_conf'] + [f'max_conf_{n}' for n in lab.dnames] + \
                ['n_det_03', 'max_conf_nd', 'n_nd_03', 'n_windows', 'n_new_windows', 'n_det', 'n_label']
    _, done_rows = read_rows(fr_path)
    done = {r['frame'] for r in done_rows}
    win_fields = list(in_fields) + [k for k in WIN_EXTRA if k not in in_fields]
    poses, cams, max_match_mm, skip_out = None, {}, 0.0, None
    if a.fixed_poses:
        poses = load_task_poses(a.fixed_poses)
        cams, max_match_mm = load_tracking(a.fixed_tracking)
        win_fields.append('task_match')
        skip_out = Appender(os.path.join(a.out, 'skipped_instances.csv'), SKIP_FIELDS, done)
        print(f'task 매칭: 포즈 표 프레임 {len(poses)}, 카메라 {sorted(cams)}, 허용 {max_match_mm} mm', flush=True)
    tile_out = Appender(os.path.join(a.out, 'tile_dets.csv'), TILE_FIELDS, done)
    det_out = Appender(os.path.join(a.out, 'dets.csv'), DET_FIELDS, done)
    win_out = Appender(os.path.join(a.out, 'windows_used.csv'), win_fields, done)
    fr_out = Appender(fr_path, fr_fields, done, key='frame')
    rv = os.path.join(a.out, 'review')

    todo = [f for f in frames if f not in done]
    print(f'창 {len(wrows)} · 프레임 {len(by_frame)} → 이번 대상 {len(frames)} (끝난 것 {len(frames) - len(todo)})', flush=True)
    t0 = time.time()
    for k, fk in enumerate(todo):
        rows = [dict(r) for r in by_frame[fk]]
        fpath = os.path.join(a.frames, fk + '.png') if a.frames else rows[0]['frame_path']
        frame = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
        if frame is None:
            sys.exit(f'프레임을 못 읽음: {fpath}')
        kind = rows[0]['kind']
        n_new = 0
        skip_rows = []
        if a.all_instances:
            inst = lab.new_windows(frame, kind)
            found = []
            for c, *_ in inst:
                if c not in found:
                    found.append(c)
            have = {(int(r['x']), int(r['y']), int(r['w']), int(r['h'])) for r in rows}
            for r in rows:
                r['reproduced'] = int((int(r['x']), int(r['y']), int(r['w']), int(r['h'])) in have & set(found))
            tm = ''
            if poses is not None and kind == 'fixed':
                fp = poses.get(fk)
                if fp is None:
                    tm = 'nopose'
                    lab.stats[('nopose', rows[0].get('device', ''))] += 1
                else:   # rov 추적 단계: task 와 짝 없는 인스턴스는 새 창을 만들지 않는다 (창은 짝 있는 인스턴스가 하나라도 만들면 남는다)
                    cid = parse_camera_id(rows[0].get('device', ''))
                    if cid not in cams:
                        sys.exit(f'tracking.yaml 에 카메라 {cid} 가 없음 (frame {fk}, device {rows[0].get("device")})')
                    cam = cams[cid].with_pose(*fp['cam'])
                    pts = task_points(cam, fp['tasks'], fp['sweep'])
                    tm = 'matched_sweep' if fp['sweep'] > 0 else 'matched'
                    keep, miss = [], []
                    for c, bbox, m, sc in inst:
                        ok, dist, limit, tid = match_instance(bbox, m, pts, max_match_mm, any_point=fp['sweep'] > 0)
                        (keep if ok else miss).append((c, bbox, sc, dist, limit, tid))
                    found = []
                    for c, *_ in keep:
                        if c not in found:
                            found.append(c)
                    for c, bbox, sc, dist, limit, tid in miss:
                        if c in found or c in have:   # 같은 창을 짝 있는 인스턴스가 만들거나 기존 창이면 건너뛴 것이 아니다
                            continue
                        skip_rows.append(dict(frame_key=fk, device=rows[0].get('device', ''), date=rows[0].get('date', ''),
                                              bx=bbox[0], by=bbox[1], bw=bbox[2], bh=bbox[3], win_x=c[0], win_y=c[1], win_w=c[2], win_h=c[3],
                                              score=round(float(sc), 4), dist_px=round(dist, 1), limit_px=round(limit, 1), near_task=tid,
                                              x_sweep_mm=fp['sweep'], n_tasks=len(fp['tasks'])))
                        lab.stats[('skip', rows[0].get('device', ''))] += 1
            base = rows[0]
            for (x, y, w, h) in found:
                if (x, y, w, h) in have:
                    continue
                nr = {f: '' for f in in_fields}
                nr.update({kk: base.get(kk, '') for kk in ('frame_key', 'frame_path', 'origin', 'kind', 'device', 'tasker', 'era', 'period',
                                                           'date', 'prod_key', 'object_id', 'object_name', 'major', 'mm_per_px', 'px_robot_eq')
                           if kk in nr})
                rs = float(base.get('scale') or REVIEW_SCALE)
                nr.update(folder=EXTRA, stem=new_stem(fk, x, y, w, h, {r['stem'] for r in rows}), x=x, y=y, w=w, h=h, width=win_size(w, rs), height=win_size(h, rs),
                          scale=rs, win_src='pattern_new', kind=kind, frame_key=fk, reproduced='')
                if poses is not None:
                    nr['task_match'] = tm
                rows.append(nr)
                n_new += 1
        fs = collections.defaultdict(float)
        fs.update({'n_tiles': 0, 'max_conf': 0.0, 'max_conf_nd': 0.0, 'n_det_03': 0, 'n_nd_03': 0})
        for n in lab.dnames:
            fs[f'max_conf_{n}'] = 0.0
        tile_rows, fdets, win_rows = [], [], []
        for r in rows:
            wd, trows, info = lab.infer_window(frame, r, fs)
            tile_rows += trows
            RW, RH = int(r['width']), int(r['height'])
            lines, labeled = [], []
            for d in wd:
                rc = lab.to_review[d['cls']]
                fdets.append(frame_det(d, r, info, whole_line(rc, d, info['W'], info['H'], RW, RH)))
                if d['conf'] >= a.conf_label:
                    lines += det_line(rc, d, info['W'], info['H'], RW, RH)   # 떨어진 조각마다 한 줄
                    labeled.append(d['conf'])   # score 는 검출 단위
            # 검수 폴더
            folder = r['folder']
            d_img, d_lab = os.path.join(rv, folder, 'images'), os.path.join(rv, folder, 'labels')
            os.makedirs(d_img, exist_ok=True)
            os.makedirs(d_lab, exist_ok=True)
            dst = os.path.join(d_img, r['stem'] + '.png')
            text = ''.join(ln + '\n' for ln in lines)
            src_img = os.path.join(a.src_root, folder, 'images', r['stem'] + '.png')
            if not os.path.exists(dst):
                if folder != EXTRA and os.path.exists(src_img):
                    os.link(src_img, dst)
                else:
                    img = info['win'] if (info['W'], info['H']) == (RW, RH) else window_image(frame, *(int(r[q]) for q in ('x', 'y', 'w', 'h')), REVIEW_SCALE)[1]
                    write_png(dst, img)
            if folder == EXTRA:
                atomic_write(os.path.join(d_lab, r['stem'] + '.txt'), text)
                diff = ''
            else:
                src_lab = os.path.join(a.src_root, folder, 'labels', r['stem'] + '.txt')
                orig = open(src_lab, encoding='utf-8').read() if os.path.exists(src_lab) else ''
                atomic_write(os.path.join(d_lab, r['stem'] + '.txt'), orig)
                d_auto = os.path.join(rv, folder, 'labels_auto')
                os.makedirs(d_auto, exist_ok=True)
                atomic_write(os.path.join(d_auto, r['stem'] + '.txt'), text)
                ol = [ln for ln in orig.splitlines() if len(ln.split()) >= 7]
                diff = round(1.0 - maskops.iou(lines_union(lines, RW, RH), lines_union(ol, RW, RH)), 4)
            r.update(infer_w=info['W'], infer_h=info['H'], n_tiles=info['n_tiles'], n_tiles_skip=info['skip'], n_det=len(wd),
                     n_label_auto=len(lines), score=round(float(np.mean(labeled)), 4) if labeled else '', diff=diff)
            r.setdefault('reproduced', '')
            win_rows.append(r)
        merged = merge(fdets, cross_src=True) if len(rows) > 1 else fdets   # 같은 창 검출은 창 단계에서 끝났다
        merged.sort(key=lambda d: -d['conf'])
        det_rows = []
        for i, d in enumerate(merged):
            det_rows.append(dict(frame_key=fk, kind=d['kind'], folder=d['folder'], stem=d['stem'], det_id=i, cls_id=d['cls'],
                                 cls_name=lab.names[d['cls']], conf=d['conf'], x=d['x0'], y=d['y0'], w=d['x1'] - d['x0'], h=d['y1'] - d['y0'],
                                 area=d['area'], n_merged=d['n'], n_windows=len(d['srcs']),
                                 cls_votes=';'.join(f'{n}:{c}' for n, c in d['votes'].most_common()), tile_edge=d['edge'],
                                 label=int(d['conf'] >= a.conf_label), poly=d['poly'], mask=enc(d['m'])))
        tile_out.write(tile_rows); det_out.write(det_rows); win_out.write(win_rows)
        if skip_out is not None:
            skip_out.write(skip_rows); skip_out.flush()
        for o in (tile_out, det_out, win_out):
            o.flush()
        fr = dict(model=lab.model_name, frame=fk, kind=kind, n_windows=len(rows), n_new_windows=n_new,
                  n_det=len(merged), n_label=sum(1 for d in merged if d['conf'] >= a.conf_label), **fs)
        for q in ('n_tiles', 'n_det_03', 'n_nd_03'):
            fr[q] = int(fr[q])
        fr_out.write([fr]); fr_out.flush()
        lab.stats['frames'] += 1
        lab.stats['tiles'] += int(fs['n_tiles'])
        lab.stats['win_dets'] += len(fdets)
        lab.stats['frame_dets'] += len(merged)
        if (k + 1) % 10 == 0 or k + 1 == len(todo):
            el = time.time() - t0
            print(f'  {k + 1}/{len(todo)} 프레임  타일 {lab.stats["tiles"]}  {el:.0f}s  (프레임당 {el / (k + 1):.2f}s, '
                  f'남은 {el / (k + 1) * (len(todo) - k - 1) / 60:.1f}분)', flush=True)
    s = lab.stats
    print(f'타일 검출(conf ≥ {a.conf_keep}) {s["tile_dets"]} → 창 합침 {s["win_dets"]} → 프레임 합침 {s["frame_dets"]}', flush=True)
    if poses is not None:
        devs = sorted({k[1] for k in s if isinstance(k, tuple)})
        print('task 와 짝 없어 건너뛴 고정식 인스턴스 (이번 실행, 카메라별): '
              + ', '.join(f'{d} {s[("skip", d)]}' for d in devs) + f' | 포즈 없는 프레임: {sum(v for k, v in s.items() if isinstance(k, tuple) and k[0] == "nopose")}'
              + f' → {os.path.join(a.out, "skipped_instances.csv")}', flush=True)
    finalize(a, rv, win_fields, review_names, lab.model_name)


def finalize(a, rv, win_fields, review_names, model_name):
    """검수 폴더의 manifest.csv · dataset.yaml · review_state.json 을 windows_used.csv 에서 다시 만든다 (몇 번 돌려도 같다)."""
    _, used = read_rows(os.path.join(a.out, 'windows_used.csv'))
    by_folder = collections.defaultdict(list)
    for r in used:
        by_folder[r['folder']].append(r)
    for folder, rows in sorted(by_folder.items()):
        d = os.path.join(rv, folder)
        stems = {r['stem'] for r in rows}
        sp = os.path.join(a.src_root, folder)
        if folder != EXTRA and os.path.exists(os.path.join(sp, 'manifest.csv')):
            mf, mrows = read_rows(os.path.join(sp, 'manifest.csv'))
            write_rows(os.path.join(d, 'manifest.csv'), mf, [m for m in mrows if m['stem'] in stems])
        else:
            mf = ['stem', 'source', 'code', 'n_inst', 'classes', 'width', 'height', 'frame', 'x', 'y', 'w', 'h', 'scale', 'n_mask', 'part',
                  'kind', 'win_src', 'object_name', 'device', 'date']
            out = []
            for r in rows:
                out.append(dict(stem=r['stem'], source=f"새 패턴 창 {r['kind']} {r.get('device', '')} {r.get('object_name', '')} {r.get('date', '')} | 모델 {model_name} 라벨 {r['n_label_auto']}",
                                code=f"pattern_new_{r['kind']}", n_inst=r['n_label_auto'], classes='', width=r['width'], height=r['height'],
                                frame=r['frame_key'], x=r['x'], y=r['y'], w=r['w'], h=r['h'], scale=r['scale'], n_mask='', part=folder,
                                kind=r['kind'], win_src=r['win_src'], object_name=r.get('object_name', ''), device=r.get('device', ''), date=r.get('date', '')))
            write_rows(os.path.join(d, 'manifest.csv'), mf, out)
        yp = os.path.join(sp, 'dataset.yaml')
        if folder != EXTRA and os.path.exists(yp):
            y = yaml.safe_load(open(yp, encoding='utf-8'))
            y['path'] = d
        else:
            y = dict(path=d, train='images', val='images', names=dict(review_names),
                     images=f'--all-instances 로 더한 패턴 창(bbox±{MARGIN}, align {ALIGN})을 {REVIEW_SCALE} 배로 줄인 원본 흑백',
                     labels=f'모델 {model_name} 자동 라벨 (conf ≥ {a.conf_label})')
        atomic_write(os.path.join(d, 'dataset.yaml'), yaml.safe_dump(y, allow_unicode=True, sort_keys=False))
        stp = os.path.join(d, 'review_state.json')
        st = json.load(open(stp, encoding='utf-8')) if os.path.exists(stp) else {}
        if folder != EXTRA:
            now = time.strftime('%Y-%m-%d %H:%M:%S')
            for r in rows:
                e = st.setdefault(r['stem'], {})
                meta = {'source': f'yolo:{model_name}', 'at': e.get('auto', {}).get('at', now), 'n': int(r['n_label_auto']), 'diff': float(r['diff'])}
                if r['score'] != '':
                    meta['score'] = float(r['score'])
                e['auto'] = meta
                e.setdefault('updated', now)
        atomic_write(stp, json.dumps(st, ensure_ascii=False, indent=1, sort_keys=True))
    print(f'검수 폴더: {rv} ({", ".join(f"{f} {len(r)}" for f, r in sorted(by_folder.items()))})', flush=True)


if __name__ == '__main__':
    main()
