#!/usr/bin/env python3
"""결함 인스턴스(검수 확정 라벨)마다 모델의 neck 특징을 뽑아 클래스별 2차원 군집도(t-SNE·UMAP)를 그린다 (2026-12-10).

하위 명령
  extract  검수 폴더들의 ok 창 인스턴스 → 모델 입력 크롭 → 헤드 직전 neck 특징(P3/P4/P5) → OUT/features.npz, 이어서 embed 까지.
  embed    features.npz → 표준화 → PCA(최대 50) → t-SNE·UMAP → OUT/{embed.csv, metrics.csv, cluster_tsne.png, cluster_umap.png}
           (seed·perplexity 만 바꿔 다시 그릴 때).
  html     여러 모델의 embed.csv → 한 화면 비교 cluster.html (모델 나란히, 버튼으로 t-SNE/UMAP 전환; plotly, plotly.js 를 파일 안에 넣어 인터넷 없이 열림).

입력 (--src, 여러 개): yolo_mask_reviewer 검수 폴더 (images/<stem>.png = 원본 프레임 창을 width×height 로 줄인 흑백, manifest.csv 의
frame·x·y·w·h·width·height·also_in, labels_reviewed/<stem>.txt 있으면 그것 아니면 labels/<stem>.txt 가 확정 라벨, YOLO seg 창 기준 정규화).
  - 판정: manifest 에 status 열이 있으면 그것, 없으면 review_state.json 의 status. ok 창만 쓴다.
  - also_in 으로 짝지은 같은 창(O·P)은 한쪽만: P 쪽이 ok 면 P, 아니면 O. (짝 폴더가 --src 에 없으면 그대로 둔다)
  - 세트 = stem 접두 (O_/F_/P_).

모델 (--model 이름=경로) 과 입력 조건 — 인스턴스마다 자국(폴리곤 래스터) 무게중심을 가운데로 한 크롭을 모델 입력으로 만든다.
  .pt   (p23 방식): 창 그림에서 --crop(기본 640) 창 px 크롭, 학습 타일(make_window_tiles.py) 규칙 — 창이 crop 이상인 축은
        자국을 가운데로 하되 창 안으로 밀고, crop 보다 작은 축만 0 에서 시작해 오른쪽·아래를 0 으로 채운다.
        --imgsz(기본 640)와 다르면 INTER_LINEAR 로 맞춘다.
        0~1 로 나눠 3채널로 넣고 모델 안 전처리 층(FringeNormalizeLayer, 체크포인트 설정 그대로)을 거친다. ultralytics predict 처럼 fuse, eval, FP32.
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
  embed.csv 좌표 열 tsne_x·tsne_y·umap_x·umap_y.
  metrics.csv: 클래스별 n, PCA 공간 k=10 최근접 이웃 같은 클래스 비율 평균(knn_same) 과 기대값(클래스 비율, knn_expected),
  t-SNE·UMAP 평면의 같은 비율(knn_same_tsne, knn_same_umap; seed 비교용), PCA 공간 실루엣 평균(silhouette). 마지막 줄 all = 전체 평균.
그림: cluster_tsne.png·cluster_umap.png (형식 같음) 왼쪽 = 클래스 색·모양, 오른쪽 = 같은 좌표의 세트 색 (어두운 배경).

예)
  lim.sh -m 8 -g 1 -- python scripts/defect_feature_cluster.py extract --src F/1_* F/2_* ... --raw F_raw/images \\
      --model p23=RUNS/cat4_y26s_640_fn_dice_p23_20261108/weights/best.pt --device 0 --out OUT/p23 [--overlay SCRATCH/overlay_p23]
  lim.sh -m 8 -- python scripts/defect_feature_cluster.py extract --src ... --raw ... --model rov13=segment_model.onnx --work SCRATCH --out OUT/rov13
  python scripts/defect_feature_cluster.py embed OUT/p23 --seed 1 --out SCRATCH/p23_seed1
  python scripts/defect_feature_cluster.py html OUT/rov13 OUT/p23 --out OUT/cluster.html
--overlay DIR: 입력 크롭 위에 폴리곤을 겹친 확인 그림 12장 (F 4·0 채움이 있는 것 4·나머지 4, 무작위).
"""
import argparse
import csv
import json
import os
import random
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from mask_reviewer import maskops  # noqa: E402

NAMES = 'spot,waterstain,scratch,streak,not_defect'
STRIDES = (8, 16, 32)
UMAP_NEIGHBORS, UMAP_MIN_DIST = 30, 0.1
# 어두운 면(#191919) 용 범주색 — dataviz 기본 팔레트 dark 단계 1~5 (고정 순서). 5색은 산점도 전 쌍 구분 한도(3)를 넘으므로 모양을 함께 쓴다.
SURFACE, TEXT, TEXT2 = '#191919', '#efefef', '#9c9c9c'
CLS_COLORS = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b']
CLS_MARKERS = ['o', 's', '^', 'D', 'X']
# 세트 판은 클래스 색과 겹치지 않게 — 같은 팔레트 dark 7(보라)·6(초록) + 밝은 회색. 세 색 전 쌍 정상 ΔE ≥ 25, 색각 이상 ΔE ≥ 10.8.
SET_COLORS = {'O': '#9887ef', 'F': '#0aac23', 'P': '#d9d9d9'}
SET_LABELS = {'O': 'O 로봇 (구형 모델 검출)', 'F': 'F 고정식', 'P': 'P 로봇 (p23 검출)'}
FONT = ['Noto Sans CJK JP', 'DejaVu Sans']     # 한글 글리프는 Noto Sans CJK


# ---------------------------------------------------------------- 인스턴스 목록
def read_manifest(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def ok_windows(src):
    """폴더 → {stem: manifest 행} (ok 창만)."""
    rows = read_manifest(os.path.join(src, 'manifest.csv'))
    if rows and 'status' in rows[0]:
        status = {r['stem']: r['status'] for r in rows}
    else:
        p = os.path.join(src, 'review_state.json')
        st = json.load(open(p, encoding='utf-8')) if os.path.exists(p) else {}
        status = {k: (v or {}).get('status', '') for k, v in st.items()}
    return {r['stem']: r for r in rows if status.get(r['stem']) == 'ok'}


def collect(srcs, names):
    """ok 창의 확정 라벨 → 인스턴스 목록. also_in 짝은 P 쪽 우선. 반환 (인스턴스들, 통계)."""
    by_name = {os.path.basename(os.path.normpath(s)): s for s in srcs}
    ok = {os.path.basename(os.path.normpath(s)): ok_windows(s) for s in srcs}
    stats = {'windows_ok': sum(len(v) for v in ok.values()), 'pair_skip_windows': 0, 'pair_skip_lines': 0, 'bad_lines': 0, 'lines_ok': 0}
    insts = []
    for fold, wins in ok.items():
        src = by_name[fold]
        for stem, r in sorted(wins.items()):
            lp = os.path.join(src, 'labels_reviewed', stem + '.txt')
            if not os.path.exists(lp):
                lp = os.path.join(src, 'labels', stem + '.txt')
            lines = open(lp, encoding='utf-8').read().splitlines() if os.path.exists(lp) else []
            n_lines = sum(1 for ln in lines if ln.strip())
            stats['lines_ok'] += n_lines
            skip = False
            for partner in filter(None, (r.get('also_in') or '').replace('|', ';').split(';')):
                pf, ps = partner.strip().split('/', 1)
                if pf in ok and ps in ok[pf] and stem[:2] != 'P_' and ps[:2] == 'P_':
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
                win_pts = norm * np.array([W, H])
                insts.append({'src': fold, 'dir': src, 'stem': stem, 'line': li, 'cls': p[0], 'set': stem[0],
                              'frame': r['frame'], 'x': int(r['x']), 'y': int(r['y']), 'w': int(r['w']), 'h': int(r['h']),
                              'W': W, 'H': H, 'norm': norm, 'area': raster_stats(win_pts)[0]})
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
        self.info = {'names': y.names, 'head': f'{type(head).__name__} f={self.idx}', 'training': net.training,
                     'pre': f"{type(pre).__name__} out={getattr(pre, 'out', None)} scale={getattr(pre, 'scale', None)} "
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
        p = os.path.join(raw, i['frame'] + '.png') if kind == 'onnx' else os.path.join(i['dir'], 'images', i['stem'] + '.png')
        g, poly, edge = make_input(i, kind, crop, imgsz, cv2.imread(p, cv2.IMREAD_GRAYSCALE))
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
    insts, st = collect(a.src, names)
    cnt = np.bincount([i['cls'] for i in insts], minlength=len(names))
    print(f"ok 창 {st['windows_ok']}, 라벨 줄 {st['lines_ok']}, 짝 중복으로 뺀 창 {st['pair_skip_windows']}(줄 {st['pair_skip_lines']}), "
          f"형식 이상 줄 {st['bad_lines']} → 인스턴스 {len(insts)}: " + ' · '.join(f'{n} {c}' for n, c in zip(names, cnt)), flush=True)
    os.makedirs(a.out, exist_ok=True)
    feat = OnnxFeat(mpath, a.work or a.out) if kind == 'onnx' else PtFeat(mpath, a.device)
    cond = (f'frame {crop}px crop -> {imgsz} (INTER_LINEAR, /255, 3ch)' if kind == 'onnx'
            else f'window (x0.714) {crop}px tile crop (inside window, 0-pad right/bottom if smaller)'
                 + (f' -> {imgsz}' if crop != imgsz else '') + ' -> model pre-layer')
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
            p = (os.path.join(a.raw, i['frame'] + '.png') if kind == 'onnx' else os.path.join(i['dir'], 'images', i['stem'] + '.png'))
            cache_img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if cache_img is None:
                raise SystemExit(f'그림 읽기 실패: {p}')
            if kind == 'pt' and cache_img.shape != (i['H'], i['W']):
                raise SystemExit(f"창 그림 크기 {cache_img.shape} ≠ manifest {(i['H'], i['W'])}: {p}")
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
        cls=np.array([i['cls'] for i in insts]), set=np.array([i['set'] for i in insts]), area=np.array([i['area'] for i in insts]))
    a.run = a.out
    cmd_embed(a)


# ---------------------------------------------------------------- embed
def embed_and_metrics(X, y, seed, perplexity, k=10):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_samples
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler
    Z = StandardScaler().fit_transform(X)
    P = PCA(n_components=min(50, *Z.shape), random_state=0).fit_transform(Z)
    E = TSNE(n_components=2, perplexity=perplexity, init='pca', random_state=seed, learning_rate='auto').fit_transform(P)
    import umap
    U = umap.UMAP(n_components=2, n_neighbors=UMAP_NEIGHBORS, min_dist=UMAP_MIN_DIST, metric='euclidean', random_state=seed,
                  compatibility_layout=True, n_jobs=1).fit_transform(P)    # seed 를 주면 어차피 1 스레드 (n_jobs 경고 없앰)

    def knn_same(S):
        idx = NearestNeighbors(n_neighbors=k + 1).fit(S).kneighbors(S, return_distance=False)[:, 1:]
        return (y[idx] == y[:, None]).mean(1)
    return P, E, U, knn_same(P), knn_same(E), knn_same(U), silhouette_samples(P, y)


def cmd_embed(a):
    z = np.load(os.path.join(a.run, 'features.npz'))
    names = [str(n) for n in z['names']]
    y = z['cls']
    _, E, U, kp, ke, ku, sil = embed_and_metrics(z['feats'], y, a.seed, a.perplexity)
    out = a.out
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'embed.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['src', 'stem', 'line', 'cls', 'set', 'area', 'tsne_x', 'tsne_y', 'umap_x', 'umap_y'])
        for r in zip(z['src'], z['stem'], z['line'], y, z['set'], z['area'], E, U):
            w.writerow([r[0], r[1], int(r[2]), names[int(r[3])], r[4], int(r[5])] + [f'{v:.4f}' for v in (*r[6], *r[7])])
    rows = []
    for c, n in enumerate(names):
        s = y == c
        if s.any():
            rows.append([n, int(s.sum()), kp[s].mean(), s.mean(), ke[s].mean(), ku[s].mean(), sil[s].mean()])
    rows.append(['all', len(y), kp.mean(), float(sum((y == c).mean() ** 2 for c in range(len(names)))), ke.mean(), ku.mean(), sil.mean()])
    with open(os.path.join(out, 'metrics.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['cls', 'n', 'knn_same', 'knn_expected', 'knn_same_tsne', 'knn_same_umap', 'silhouette'])
        for r in rows:
            w.writerow([r[0], r[1]] + [f'{v:.3f}' for v in r[2:]])
    print(f'{z["model"]} seed {a.seed} perplexity {a.perplexity}')
    print('  cls          n   kNN10(PCA)  기대   kNN10(t-SNE)  kNN10(UMAP)  실루엣')
    for r in rows:
        print(f'  {r[0]:<11}{r[1]:>5}   {r[2]:.3f}     {r[3]:.3f}  {r[4]:.3f}         {r[5]:.3f}        {r[6]:+.3f}')
    for key, S in (('tsne', E), ('umap', U)):
        plot_png(os.path.join(out, f'cluster_{key}.png'), S, y, z['set'], names, str(z['model']), str(z['cond']), key, a.seed, a.perplexity)


def method_label(key, seed, perplexity):
    """(축 이름, 제목에 넣을 방식 설명)."""
    if key == 'tsne':
        return 't-SNE', f't-SNE (perplexity {perplexity:g}, seed {seed})'
    return 'UMAP', f'UMAP (n_neighbors {UMAP_NEIGHBORS}, min_dist {UMAP_MIN_DIST:g}, seed {seed})'


def plot_png(path, E, y, sets, names, model, cond, key, seed, perplexity):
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
        axs[0].scatter(E[s, 0], E[s, 1], s=7 if big else 26, alpha=0.45 if big else 0.95, c=CLS_COLORS[c], marker=CLS_MARKERS[c],
                       edgecolors=SURFACE if not big else 'none', linewidths=0.5, label=f'{names[c]} ({cnt[c]})', zorder=2 if big else 3)
    sc = {s: int((sets == s).sum()) for s in SET_COLORS}
    for s in sorted(SET_COLORS, key=lambda s: -sc[s]):
        m = sets == s
        if not m.any():
            continue
        axs[1].scatter(E[m, 0], E[m, 1], s=9, alpha=0.7, c=SET_COLORS[s], edgecolors='none', label=f'{SET_LABELS[s]} ({sc[s]})')
    titles = ['라벨 클래스', '세트 (같은 좌표)']
    axname, desc = method_label(key, seed, perplexity)
    for ax, t in zip(axs, titles):
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(f'{axname} 1'); ax.set_ylabel(f'{axname} 2')
        ax.set_title(t, color=TEXT, fontsize=12, loc='left')
        for sp in ax.spines.values():
            sp.set_color('#383838')
        lg = ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=10, markerscale=1.6, handletextpad=0.3)
        for t_ in lg.get_texts():
            t_.set_color(TEXT)
        for h in lg.legend_handles:
            h.set_alpha(1)
    fig.suptitle(f'{model} — neck 특징 (P3/P4/P5 마스크 가중 평균) → PCA50 → {desc}\n'
                 f'입력: {cond}   ·   인스턴스 {len(y)}개', color=TEXT, fontsize=12, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- html
def cmd_html(a):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    runs = []
    for r in a.runs:
        z = np.load(os.path.join(r, 'features.npz'))
        rows = read_manifest(os.path.join(r, 'embed.csv'))
        runs.append((str(z['model']), str(z['cond']), [str(n) for n in z['names']], rows))
    fig = make_subplots(rows=1, cols=len(runs), subplot_titles=[f'{m} — {c} — n={len(rows)}' for m, c, _, rows in runs],
                        horizontal_spacing=0.04)
    sym = ['circle', 'square', 'triangle-up', 'diamond', 'x']
    methods = [('tsne', 't-SNE'), ('umap', 'UMAP')]
    trace_method = []                                   # 트레이스마다 방식 키 (버튼이 보이기를 바꿈)
    for key, label in methods:
        for k, (m, _, names, rows) in enumerate(runs):
            cnt = {n: sum(r['cls'] == n for r in rows) for n in names}
            for c in sorted(range(len(names)), key=lambda c: -cnt[names[c]]):
                rs = [r for r in rows if r['cls'] == names[c]]
                if not rs:
                    continue
                big = cnt[names[c]] == max(cnt.values())
                fig.add_trace(go.Scattergl(
                    x=[float(r[f'{key}_x']) for r in rs], y=[float(r[f'{key}_y']) for r in rs], mode='markers', name=f'{names[c]}',
                    legendgroup=names[c], showlegend=k == 0, visible=key == methods[0][0],
                    marker=dict(color=CLS_COLORS[c], symbol=sym[c], size=4 if big else 7, opacity=0.5 if big else 0.95,
                                line=dict(width=0 if big else 0.5, color=SURFACE)),
                    customdata=[[r['src'], r['stem'], r['line'], r['cls'], r['set'], r['area']] for r in rs],
                    hovertemplate='%{customdata[0]}<br>%{customdata[1]} L%{customdata[2]}<br>class %{customdata[3]} · set %{customdata[4]}'
                                  '<br>area %{customdata[5]} px² (window)<extra></extra>'), row=1, col=k + 1)
                trace_method.append(key)
    for k in range(len(runs)):
        fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, title_text=f'{methods[0][1]} 1', row=1, col=k + 1)
        fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, title_text=f'{methods[0][1]} 2', row=1, col=k + 1)
    buttons = []
    for key, label in methods:
        axes = {}
        for k in range(len(runs)):
            sfx = '' if k == 0 else str(k + 1)
            axes[f'xaxis{sfx}.title.text'] = f'{label} 1'
            axes[f'yaxis{sfx}.title.text'] = f'{label} 2'
            axes[f'xaxis{sfx}.autorange'] = True
            axes[f'yaxis{sfx}.autorange'] = True
        buttons.append(dict(label=label, method='update', args=[{'visible': [t == key for t in trace_method]}, axes]))
    fig.update_layout(template='plotly_dark', paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, font=dict(color=TEXT),
                      title=dict(text='현장 ND 검수 — 라벨 클래스별 neck 특징 2차원 배치 (범례를 누르면 그 클래스를 두 판에서 같이 숨김)', x=0.01),
                      # 버튼은 제목 줄 오른쪽 (위 툴바 아래). 눌린 버튼 바탕은 plotly 고정(거의 흰색)이라 글자를 어둡게, 안 눌린 버튼은 회색 바탕
                      updatemenus=[dict(type='buttons', direction='right', buttons=buttons, active=0, showactive=True,
                                        x=1.0, xanchor='right', y=1.095, yanchor='middle', pad=dict(l=2, r=2, t=0, b=0),
                                        bgcolor='#9c9c9c', bordercolor='#555555', font=dict(color=SURFACE, size=13))],
                      annotations=list(fig.layout.annotations) + [dict(text='차원 축소 방식', x=1.0, xref='paper', xanchor='right', xshift=-134,
                                                                       y=1.095, yref='paper', yanchor='middle', showarrow=False,
                                                                       font=dict(color=TEXT2, size=13))],
                      legend=dict(orientation='h', y=-0.06, itemsizing='constant', title=dict(text='라벨 클래스 ')),
                      height=780, margin=dict(l=30, r=20, t=120, b=60), hoverlabel=dict(bgcolor='#2a2a2a'))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.write_html(a.out, include_plotlyjs=True, full_html=True)
    print(f'저장: {a.out}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    e = sp.add_parser('extract', help='특징 추출 + embed')
    e.add_argument('--src', nargs='+', required=True, help='검수 폴더들')
    e.add_argument('--raw', default='', help='원본 프레임 폴더 (<frame>.png; .onnx 에 필요)')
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
    h = sp.add_parser('html', help='여러 모델 embed 를 한 화면 plotly html 로')
    h.add_argument('runs', nargs='+', help='extract 출력 폴더들')
    h.add_argument('--out', required=True)
    a = ap.parse_args()
    {'extract': cmd_extract, 'embed': cmd_embed, 'html': cmd_html}[a.cmd](a)


if __name__ == '__main__':
    main()
