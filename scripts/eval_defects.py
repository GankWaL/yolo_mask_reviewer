#!/usr/bin/env python3
"""결함 패치 고정 검수셋으로 모델들을 같은 잣대로 평가한다 — ultralytics .pt 와 현장 rov 의 ONNX(detection_block 후처리 재현) 모두 (2026-10-19).

  CUDA_DEVICE_ORDER=PCI_BUS_ID python scripts/eval_defects.py TEST_DS  field=segment_model.onnx  y26s=RUNS/defects_y26s/weights/best.pt  qt=qtseg:RUNS/qtseg_896/best.pt ...
      [--imgsz 448] [--conf 0.3] [--device 0] [--csv OUT.csv] [--limit N]

TEST_DS: make_defect_patches.py 로 만든 패치 데이터셋 (images/ labels/ dataset.yaml). 패치(896)를 imgsz(448)로 축소해 넣는다 — rov 와 같음.
모델 인자는 `이름=경로`. .onnx 는 onnxruntime(CPU)으로 돌리고 rov detection_block 의 후처리(letterbox 축소·sigmoid 마스크·bbox 안 마스크·
NMS)를 그대로 따른다. .pt 는 ultralytics predict (yolo26 은 NMS 없는 end-to-end). `qtseg:PATH` 는 QTSeg 분할 결과를 클래스별 연결성분으로
인스턴스화한다 (score = 성분 평균 확률, 30px 미만 버림) — AP 는 그 score 로 계산.

지표 (클래스별·전체, 마스크 IoU 기준):
  AP50 / AP50-95   conf 0.001 이상 전부로 계산한 COCO 식 AP (101점 보간). 모델에 없는 클래스는 0.
  P / R / F1       conf ≥ --conf(기본 0.3 = rov confidence_threshold) 검출을 IoU 0.5 로 매칭한 정밀도·재현율.
  patch_acc        패치 단위 '결함 있음/없음' 판정 정확도 (conf ≥ --conf 검출이 하나라도 있으면 있음).
  --rates OUT.csv  미검율·과검율 (2026-10-26). 단위는 패치(patch, 현장 검출기 입력)와 프레임(frame, 제품 양·불 판정; manifest.csv 의 frame 열,
                   없으면 stem 의 `_x####_y####` 을 떼서 묶음). 클래스별·ALL, conf 0.05…0.95 스윕 + 운영 임계.
                     miss = 결함 있는 단위인데 그 클래스 검출 0건 ÷ 결함 있는 단위 (ALL 은 클래스 무관)
                     over = 결함이 전혀 없는 단위인데 (그 클래스) 검출 ≥ 1건 ÷ 결함 없는 단위,  fp_per_neg = 결함 없는 단위당 검출 건수
                     confuse = 다른 클래스 결함만 있는 단위인데 그 클래스 검출 ≥ 1건 ÷ 그런 단위 (클래스 혼동, 과검에 넣지 않음; 2026-10-27)
                   인스턴스 단위 미검/과검(1−R, 1−P)은 본 CSV 의 R·P 그대로.
  --rates-anyclass 클래스별 행에서 검출 클래스를 묻지 않음 (1클래스 모델을 4범주 GT 로 나눠 보거나, 4범주 모델의 클래스 혼동을 미검에서 뺄 때).
현장 ONNX 의 클래스 id 는 데이터셋 id 와 같은 순서(0 dirt … 4)로 본다 (클래스 수가 적으면 나머지는 없음으로).

not_defect (2026-12-10): 이름이 'not_defect' 인 클래스(모델이 결함이 아니라고 배우는 과검 형상)는 결함이 아니므로 평가 전에 정답(test
dataset.yaml 의 names)과 검출(모델 names; 이름이 없는 .onnx 는 --nd-id N)에서 빼고, 클래스 목록·표·CSV 에서도 뺀다. --agnostic 에서도
defect 로 합치지 않는다. 그래서 5클래스 모델·test 도 4범주 기준 수치가 나온다. 뺀 수는 모델마다 로그 한 줄. --keep-not-defect 면 일반 클래스로 평가.

프레임·인스턴스 덤프 (임계값을 사후에 바꿔 다시 세고, 프레임 짝 부트스트랩을 하기 위한 것; scripts/defect_exp_summary.py 가 읽는다):
  --dump-frames OUT.csv  프레임(manifest frame 열)마다 한 줄 (모델이 여럿이면 model 열로 구분). 검출은 conf ≥ 0.001 전부, not_defect 제외.
      model, frame, n_tiles, has_defect(not_defect 를 뺀 정답이 있으면 1), n_gt_<클래스>…, n_gt_nd(정답 not_defect 수),
      max_conf(모든 결함 검출의 최고 conf, 없으면 0), max_conf_<클래스>…, n_det_03(conf ≥ 0.3 결함 검출 수),
      max_conf_nd·n_nd_03(not_defect 검출의 최고 conf·conf ≥ 0.3 수; not_defect 를 안 빼면 0).
      conf t 의 프레임 미검 = has_defect=1 이고 max_conf < t, 과검 = has_defect=0 이고 max_conf ≥ t. 같은 실행 --rates 의
      level=frame·class=ALL 행(그리고 --agnostic·--rates-anyclass 실행의 같은 행)과 모든 conf 에서 건수가 같다.
  --dump-insts OUT.csv   정답 인스턴스(not_defect 제외)마다 한 줄: model, frame, stem, cls, area_px(타일 픽셀),
      matched_conf     같은 클래스 검출과의 평가 매칭(conf 내림차순 탐욕, 마스크 IoU ≥ 0.5)에서 짝이 된 검출의 conf, 없으면 0.
                       conf t 에서 이 인스턴스가 tp ⇔ matched_conf ≥ t (--csv 의 클래스별 tp 와 같다).
      matched_conf_any 클래스 무관 매칭(--agnostic 과 같은 규칙)에서 짝이 된 검출의 conf (--agnostic 실행의 tp 와 같다).
      nd_conf          이 인스턴스와 IoU ≥ 0.5 인 not_defect 검출의 최고 conf (실결함을 not_defect 로 낸 것), 없으면 0.
  1클래스 test(정답 클래스가 defect 하나, 예: 옛 고정식 사람 라벨)를 여러 클래스 모델로 --agnostic 없이 돌리면 클래스 일치 값
  (max_conf_defect, matched_conf, --csv 의 클래스·ALL 행)은 모델 0번 클래스 검출만 본 값이라 뜻이 없다. max_conf·has_defect(프레임 미검·과검)와
  matched_conf_any 만 쓴다 (defect_exp_summary.py 는 이런 test 를 자동으로 종류 무관 값만 낸다).
"""
import argparse
import csv
import math
import os
import re
import sys
import time

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from mask_reviewer import dataset as dsmod  # noqa: E402
from mask_reviewer import maskops  # noqa: E402


# ---------------------------------------------------------------- 현장 ONNX (rov detection_block 재현)
class OnnxDetector:
    def __init__(self, path, imgsz, conf, nms=0.5, seg_thr=0.5, min_area=30, threads=4):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
        self.in_name = self.sess.get_inputs()[0].name
        outs = {o.name: o.shape for o in self.sess.get_outputs()}
        self.det_name = next(n for n, s in outs.items() if len(s) == 3 and s[2] > s[1])
        self.proto_name = next(n for n, s in outs.items() if len(s) == 4 and s[1] == 32)
        self.imgsz, self.conf, self.nms, self.seg_thr, self.min_area = imgsz, conf, nms, seg_thr, min_area
        self.nc = outs[self.det_name][1] - 32 - 4

    def __call__(self, gray):
        """gray 패치 → [(cls, score, mask bool (H,W))] — 패치가 정사각이면 letterbox 는 그냥 축소."""
        h, w = gray.shape[:2]
        m = self.imgsz
        r = min(m / w, m / h)
        uw, uh = max(1, int(r * w)), max(1, int(r * h))
        canvas = np.zeros((m, m), np.float32)
        canvas[:uh, :uw] = cv2.resize(gray, (uw, uh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = np.broadcast_to(canvas[None, None], (1, 3, m, m)).astype(np.float32, copy=True)
        det, proto = self.sess.run([self.det_name, self.proto_name], {self.in_name: x})
        det, proto = det[0], proto[0]
        channels, anchors = det.shape
        nseg = proto.shape[0]
        ncls = channels - nseg - 4
        sx, sy = uw / w, uh / h
        scores_all = det[4:4 + ncls]
        cls_ids, scores = scores_all.argmax(0), scores_all.max(0)
        keep = np.nonzero(scores > self.conf)[0]
        if keep.size == 0:
            return []
        boxes, sc, lb, aid = [], [], [], []
        for a in keep:
            cx, cy, bw, bh = det[0, a], det[1, a], det[2, a], det[3, a]
            x0 = min(max(int(math.floor((cx - bw * 0.5) / sx)), 0), w)
            y0 = min(max(int(math.floor((cy - bh * 0.5) / sy)), 0), h)
            x1 = min(max(int(math.ceil((cx + bw * 0.5) / sx)), 0), w)
            y1 = min(max(int(math.ceil((cy + bh * 0.5) / sy)), 0), h)
            if x1 <= x0 or y1 <= y0:
                continue
            boxes.append([x0, y0, x1 - x0, y1 - y0]); sc.append(float(scores[a])); lb.append(int(cls_ids[a])); aid.append(int(a))
        if not boxes:
            return []
        sel = cv2.dnn.NMSBoxesBatched(boxes, sc, lb, self.conf, self.nms)
        sel = [int(i) for i in np.array(sel).reshape(-1)]
        ph, pw = proto.shape[1:]
        valid_w = min(max(int(round(pw * uw / m)), 1), pw)
        valid_h = min(max(int(round(ph * uh / m)), 1), ph)
        psx, psy = valid_w / w, valid_h / h
        proto2 = proto.reshape(nseg, -1)
        out = []
        for j in sel:
            a = aid[j]
            logit = (det[4 + ncls:4 + ncls + nseg, a] @ proto2).reshape(ph, pw)
            sig = 1.0 / (1.0 + np.exp(-logit))
            bx, by, bw, bh = boxes[j]
            px0 = min(max(int(math.floor(bx * psx)), 0), valid_w - 1)
            py0 = min(max(int(math.floor(by * psy)), 0), valid_h - 1)
            px1 = min(max(int(math.ceil((bx + bw) * psx)), px0 + 1), valid_w)
            py1 = min(max(int(math.ceil((by + bh) * psy)), py0 + 1), valid_h)
            prob = cv2.resize(sig[py0:py1, px0:px1], (bw, bh), interpolation=cv2.INTER_LINEAR)
            roi = prob > self.seg_thr
            if roi.sum() < self.min_area:
                continue
            full = np.zeros((h, w), bool)
            full[by:by + bh, bx:bx + bw] = roi
            out.append((lb[j], sc[j], full))
        return out


# ---------------------------------------------------------------- ultralytics .pt
class PtDetector:
    def __init__(self, path, imgsz, conf, device):
        from ultralytics import YOLO
        try:                                   # 전처리 층(FringeNormalizeLayer)이 든 .pt (scripts/defect_models.py)
            from defect_models import register_ultralytics
            register_ultralytics()
        except Exception:
            pass
        self.model = YOLO(path)
        self.imgsz, self.conf, self.device = imgsz, conf, device
        self.names = self.model.names
        self.nc = len(self.names)

    def __call__(self, gray):
        h, w = gray.shape[:2]
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        r = self.model.predict(bgr, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False, retina_masks=True, max_det=50)[0]
        out = []
        if r.masks is None or len(r.boxes) == 0:
            return out
        masks = r.masks.data.cpu().numpy() > 0.5
        for k in range(len(r.boxes)):
            m = masks[k]
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            if not m.any():
                continue
            out.append((int(r.boxes.cls[k]), float(r.boxes.conf[k]), m))
        return out


# ---------------------------------------------------------------- QTSeg (semantic → 연결성분 인스턴스)
class UnetDetector:
    """scripts/train_unet_defects.py 의 best.pt (DefectUNet: FringeNormalize → ConvNeXt-T UNet). 입력 0~255 1채널을 img 크기로 축소, softmax 확률 → 클래스별 8-연결 성분. 스펙 `이름=unet:PATH`."""
    def __init__(self, path, device, min_area=30):
        import torch
        from defect_models import DefectUNet
        from qtseg.common import probs_to_instances
        ck = torch.load(path, map_location='cpu', weights_only=False)
        self.names = ck['names']; self.img = int(ck.get('img', 448)); self.device = torch.device(f'cuda:{device}' if device != 'cpu' else 'cpu')
        self.model = DefectUNet(nc=len(self.names), pre_out=ck.get('pre_out', 'bgr'), pretrained=False).to(self.device).eval()
        self.model.load_state_dict(ck['model']); self._inst = probs_to_instances; self.min_area = min_area; self.nc = len(self.names)

    def __call__(self, gray):
        import torch
        h, w = gray.shape[:2]
        g = cv2.resize(gray, (self.img, self.img), interpolation=cv2.INTER_AREA) if (h, w) != (self.img, self.img) else gray
        x = torch.from_numpy(g).float()[None, None].to(self.device)
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            logits = self.model(x)
        probs = torch.softmax(logits.float(), 1)[0]
        probs = torch.nn.functional.interpolate(probs[None], size=(h, w), mode='bilinear', align_corners=False)[0].cpu().numpy()
        return self._inst(probs, self.min_area)


class QtsegDetector:
    """qtseg/train_qtseg.py 체크포인트. 클래스 맵의 8-연결 성분이 인스턴스, score = 성분 안 평균 확률. 모델 스펙 `이름=qtseg:PATH`."""

    def __init__(self, path, device, min_area=30):
        from qtseg.common import load_model, predict_probs, probs_to_instances
        self.device = f'cuda:{device}' if device != 'cpu' else 'cpu'
        self.model, self.names = load_model(path, self.device)
        self.img_size = self.model.qt_cfg['img_size']
        self.nc = len(self.names)
        self.min_area = min_area
        self._predict, self._inst = predict_probs, probs_to_instances

    def __call__(self, gray):
        return self._inst(self._predict(self.model, gray, self.img_size, self.device), self.min_area)


# ---------------------------------------------------------------- 평가
def load_gt(lbl_path, w, h):
    gt = []
    if os.path.exists(lbl_path):
        with open(lbl_path, encoding='utf-8') as f:
            for line in f:
                p = maskops.parse_yolo_line(line, w, h)
                if p:
                    gt.append((p[0], maskops.polygon_to_mask(p[1], h, w)))
    return gt


def iou_matrix(preds, gts):
    """preds/gts: 마스크 bool 목록 → (P, G) IoU."""
    M = np.zeros((len(preds), len(gts)), np.float32)
    for i, a in enumerate(preds):
        ya, xa = np.nonzero(a)
        if ya.size == 0:
            continue
        box_a = (xa.min(), ya.min(), xa.max(), ya.max())
        for j, b in enumerate(gts):
            yb, xb = np.nonzero(b)
            if yb.size == 0 or box_a[0] > xb.max() or xb.min() > box_a[2] or box_a[1] > yb.max() or yb.min() > box_a[3]:
                continue
            inter = np.logical_and(a, b).sum()
            if inter:
                M[i, j] = inter / np.logical_or(a, b).sum()
    return M


def ap_from_matches(scores, tps, n_gt):
    """COCO 101점 보간 AP. scores/tps: 전체 검출(내림차순 정렬 전), n_gt: 정답 수."""
    if n_gt == 0:
        return float('nan')
    if not scores:
        return 0.0
    order = np.argsort(-np.array(scores))
    tp = np.array(tps, dtype=np.float32)[order]
    fp = 1 - tp
    tpc, fpc = np.cumsum(tp), np.cumsum(fp)
    rec = tpc / n_gt
    prec = tpc / np.maximum(tpc + fpc, 1e-9)
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    rs = np.linspace(0, 1, 101)
    return float(np.mean([prec[np.searchsorted(rec, r, side='left')] if np.searchsorted(rec, r, side='left') < len(prec) else 0.0 for r in rs]))


IOUS = np.round(np.arange(0.5, 0.96, 0.05), 2)
ND = 'not_defect'


def nd_ids(names):
    """클래스 이름(dict id→이름 또는 리스트)에서 not_defect 의 id 집합."""
    items = names.items() if isinstance(names, dict) else enumerate(names)
    return {int(i) for i, n in items if str(n) == ND}


def greedy_match(preds, gts):
    """평가와 같은 매칭: preds [(cls, conf, mask)] 를 conf 내림차순(안정 정렬)으로 돌며 아직 안 쓴 정답 중 IoU 최대(≥ 0.5)와 짝.
    반환: 정답마다 짝이 된 검출의 conf (없으면 0.0)."""
    out = [0.0] * len(gts)
    if not preds or not gts:
        return out
    ps = sorted(preds, key=lambda p: -p[1])
    M = iou_matrix([p[2] for p in ps], gts)
    used = set()
    for i, p in enumerate(ps):
        cand = [(M[i, j], j) for j in range(len(gts)) if j not in used and M[i, j] >= 0.5]
        if cand:
            j = max(cand)[1]
            used.add(j); out[j] = p[1]
    return out


def evaluate(name, det, stems, img_dir, lbl_dir, names, conf_op, agnostic=False, collect=None, drop=None, dump=None):
    """collect 에 리스트를 주면 패치마다 {'stem', 'gt': 클래스 집합, 'preds': [(cls, conf)]} 를 담는다 (compute_rates 용).
    drop=(정답 id 집합, 검출 id 집합) 이면 그 클래스(not_defect)를 평가 전에 뺀다 (agnostic 변환·collect 보다 먼저).
    dump 에 리스트를 주면 패치마다 덤프용 정보(정답 인스턴스의 매칭 conf, 검출 conf, not_defect)를 담는다 (dump_rows 용)."""
    cls = list(names)
    # AP 용: 클래스·IoU 임계마다 (score, tp) 누적
    recs = {c: {t: ([], []) for t in IOUS} for c in cls}
    n_gt = {c: 0 for c in cls}
    # P/R 용 (conf ≥ conf_op, IoU 0.5)
    tp_op, fp_op, fn_op = {c: 0 for c in cls}, {c: 0 for c in cls}, {c: 0 for c in cls}
    patch_ok, t_inf = 0, 0.0
    n_drop = [0, 0, 0]                         # 뺀 정답, 뺀 검출(conf ≥ 0.001 전체), 그중 conf ≥ conf_op
    for k, s in enumerate(stems):
        gray = cv2.imread(os.path.join(img_dir, s + '.png'), cv2.IMREAD_GRAYSCALE)
        h, w = gray.shape[:2]
        gt = load_gt(os.path.join(lbl_dir, s + '.txt'), w, h)
        t0 = time.time()
        preds = det(gray)
        t_inf += time.time() - t0
        if dump is not None:
            nd_gt_n = sum(1 for g in gt if drop and g[0] in drop[0])
            nd_preds = [p for p in preds if drop and p[0] in drop[1]]
        if drop:
            n_drop[0] += sum(1 for g in gt if g[0] in drop[0])
            n_drop[1] += sum(1 for p in preds if p[0] in drop[1])
            n_drop[2] += sum(1 for p in preds if p[0] in drop[1] and p[1] >= conf_op)
            gt = [g for g in gt if g[0] not in drop[0]]
            preds = [p for p in preds if p[0] not in drop[1]]
        if agnostic:
            gt = [(0, m) for _, m in gt]
            preds = [(0, sc, m) for _, sc, m in preds]
        for c, _ in gt:
            n_gt[c] += 1
        has_gt = bool(gt)
        has_pred = any(p[1] >= conf_op for p in preds)
        patch_ok += int(has_gt == has_pred)
        if collect is not None:
            collect.append({'stem': s, 'gt': {c for c, _ in gt}, 'preds': [(p[0], p[1]) for p in preds]})
        if dump is not None:
            mc = [0.0] * len(gt)
            for c in cls:
                gi = [i for i, g in enumerate(gt) if g[0] == c]
                for i, v in zip(gi, greedy_match([p for p in preds if p[0] == c], [gt[i][1] for i in gi])):
                    mc[i] = v
            ndc = [0.0] * len(gt)
            if nd_preds and gt:
                Mn = iou_matrix([p[2] for p in nd_preds], [g[1] for g in gt])
                for j in range(len(gt)):
                    ndc[j] = max([nd_preds[i][1] for i in range(len(nd_preds)) if Mn[i, j] >= 0.5], default=0.0)
            dump.append({'stem': s, 'gt': [(g[0], int(g[1].sum())) for g in gt], 'mc': mc,
                         'mc_any': greedy_match(preds, [g[1] for g in gt]), 'nd_conf': ndc,
                         'preds': [(p[0], p[1]) for p in preds], 'nd_preds': [p[1] for p in nd_preds], 'n_gt_nd': nd_gt_n})
        for c in cls:
            pc = sorted([p for p in preds if p[0] == c], key=lambda p: -p[1])
            gc = [g[1] for g in gt if g[0] == c]
            M = iou_matrix([p[2] for p in pc], gc) if pc and gc else np.zeros((len(pc), len(gc)), np.float32)
            for t in IOUS:
                used = set()
                for i, p in enumerate(pc):
                    j = -1
                    if gc:
                        cand = [(M[i, jj], jj) for jj in range(len(gc)) if jj not in used and M[i, jj] >= t]
                        if cand:
                            j = max(cand)[1]
                    recs[c][t][0].append(p[1]); recs[c][t][1].append(1 if j >= 0 else 0)
                    if j >= 0:
                        used.add(j)
            # 운영 임계 P/R (IoU 0.5)
            used = set()
            for i, p in enumerate(pc):
                if p[1] < conf_op:
                    continue
                cand = [(M[i, jj], jj) for jj in range(len(gc)) if jj not in used and M[i, jj] >= 0.5] if gc else []
                if cand:
                    used.add(max(cand)[1]); tp_op[c] += 1
                else:
                    fp_op[c] += 1
            fn_op[c] += len(gc) - len(used)
        if (k + 1) % 1000 == 0:
            print(f'  [{name}] {k + 1}/{len(stems)}', flush=True)
    if drop:
        print(f'  [{name}] {ND} 제외: 정답 {n_drop[0]}개 (id {sorted(drop[0])}) · 검출 {n_drop[1]}개 (id {sorted(drop[1])}, conf ≥ {conf_op} 는 {n_drop[2]}개)')
    rows = []
    for c in cls:
        ap50 = ap_from_matches(*recs[c][0.5], n_gt[c])
        aps = [ap_from_matches(*recs[c][t], n_gt[c]) for t in IOUS]
        ap = float(np.nanmean(aps)) if n_gt[c] else float('nan')
        P = tp_op[c] / max(1, tp_op[c] + fp_op[c])
        R = tp_op[c] / max(1, tp_op[c] + fn_op[c])
        F = 2 * P * R / max(1e-9, P + R)
        rows.append({'model': name, 'class': names[c], 'n_gt': n_gt[c], 'AP50': ap50, 'AP50-95': ap,
                     'P': P, 'R': R, 'F1': F, 'tp': tp_op[c], 'fp': fp_op[c], 'fn': fn_op[c]})
    valid = [r for r in rows if r['n_gt']]
    tp, fp, fn = sum(r['tp'] for r in valid), sum(r['fp'] for r in rows), sum(r['fn'] for r in valid)
    P = tp / max(1, tp + fp); R = tp / max(1, tp + fn)
    rows.append({'model': name, 'class': 'ALL', 'n_gt': sum(n_gt.values()),
                 'AP50': float(np.mean([r['AP50'] for r in valid])), 'AP50-95': float(np.mean([r['AP50-95'] for r in valid])),
                 'P': P, 'R': R, 'F1': 2 * P * R / max(1e-9, P + R), 'tp': tp, 'fp': fp, 'fn': fn,
                 'patch_acc': patch_ok / len(stems), 'ms_per_patch': 1000 * t_inf / len(stems)})
    return rows


# ---------------------------------------------------------------- 미검율·과검율 (패치·프레임 단위)
def load_frame_map(root, stems):
    """stem → 프레임 이름. manifest.csv(frame 열)가 있으면 그것, 없으면 stem 의 `_x####_y####` 접미를 뗀 것."""
    fm = {}
    mp = os.path.join(root, 'manifest.csv')
    if os.path.exists(mp):
        with open(mp, newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if r.get('frame'):
                    fm[r['stem']] = r['frame']
    for s in stems:
        fm.setdefault(s, re.sub(r'_x\d+_y\d+$', '', s))
    return fm


RATE_CONFS = [round(0.05 * k, 2) for k in range(1, 20)]


def compute_rates(name, records, frame_of, names, conf_op, confs=None, any_class=False):
    """패치·프레임 단위 미검율·과검율. 반환 행: model, level, class, conf, n_pos, n_neg, n_miss, miss, n_over, over, fp_per_neg, n_other, n_confuse, confuse.
    클래스별 행의 과검(over)은 **결함이 전혀 없는 단위**에 그 클래스 검출이 나온 비율이고, 다른 클래스 결함만 있는 단위(n_other)에
    그 클래스 검출이 나온 비율은 클래스 혼동(confuse)으로 따로 센다 (과검에 넣지 않음). ALL 행은 혼동이 없다.
    any_class=True 면 클래스별 행에서도 검출 클래스를 묻지 않는다 (그 클래스 결함이 있는 단위에 어떤 검출이든 있으면 잡은 것) —
    1클래스 모델을 4범주 GT 로 나눠 볼 때, 또는 4범주 모델의 미검에서 클래스 혼동을 뺄 때."""
    confs = sorted(set(confs or RATE_CONFS) | {conf_op})
    units = {'patch': [(r['gt'], r['preds']) for r in records]}
    fr = {}
    for r in records:
        g, p = fr.setdefault(frame_of.get(r['stem'], r['stem']), (set(), []))
        g |= r['gt']; p.extend(r['preds'])
    units['frame'] = list(fr.values())
    rows = []
    for level, us in units.items():
        for c in list(names) + ['ALL']:
            pos = [(g, p) for g, p in us if (bool(g) if c == 'ALL' else c in g)]
            neg = [(g, p) for g, p in us if not g]                                   # 결함이 전혀 없는 단위
            other = [] if c == 'ALL' else [(g, p) for g, p in us if g and c not in g]  # 다른 클래스 결함만 있는 단위
            for t in confs:
                hit = lambda p: [q for q in p if q[1] >= t and (c == 'ALL' or any_class or q[0] == c)]  # noqa: E731
                n_miss = sum(1 for _, p in pos if not hit(p))
                n_over = sum(1 for _, p in neg if hit(p))
                n_fp = sum(len(hit(p)) for _, p in neg)
                n_conf = sum(1 for _, p in other if hit(p))
                rows.append({'model': name, 'level': level, 'class': names[c] if c != 'ALL' else 'ALL', 'conf': t,
                             'n_pos': len(pos), 'n_neg': len(neg), 'n_miss': n_miss, 'miss': n_miss / max(1, len(pos)),
                             'n_over': n_over, 'over': n_over / max(1, len(neg)), 'fp_per_neg': n_fp / max(1, len(neg)),
                             'n_other': len(other), 'n_confuse': n_conf, 'confuse': n_conf / max(1, len(other))})
    return rows


RATE_FIELDS = ['model', 'level', 'class', 'conf', 'n_pos', 'n_neg', 'n_miss', 'miss', 'n_over', 'over', 'fp_per_neg', 'n_other', 'n_confuse', 'confuse']


def print_rates(rows, conf_op):
    for r in rows:
        if abs(r['conf'] - conf_op) < 1e-9:
            conf_s = f"  혼동 {r['confuse']:.3f} ({r['n_confuse']}/{r['n_other']})" if r['n_other'] else ''
            print(f"  [{r['level']:5s}] {r['class']:>11s}  pos {r['n_pos']:5d} neg {r['n_neg']:5d}  미검 {r['miss']:.3f} ({r['n_miss']})  과검 {r['over']:.3f} ({r['n_over']})  neg당 FP {r['fp_per_neg']:.2f}{conf_s}")


def write_rates(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=RATE_FIELDS)
        wr.writeheader(); wr.writerows(rows)
    print('rates csv:', path)


def dump_rows(name, recs, frame_of, names):
    """evaluate(dump=…) 결과 → (프레임 행, 인스턴스 행). conf 는 float 그대로 (CSV 에 repr 로 써서 다시 읽어도 같은 값)."""
    cn = [names[c] for c in names]
    fr, inst = {}, []
    for r in recs:
        f = frame_of.get(r['stem'], r['stem'])
        d = fr.setdefault(f, {'model': name, 'frame': f, 'n_tiles': 0, 'has_defect': 0,
                              **{f'n_gt_{n}': 0 for n in cn}, 'n_gt_nd': 0, 'max_conf': 0.0,
                              **{f'max_conf_{n}': 0.0 for n in cn}, 'n_det_03': 0, 'max_conf_nd': 0.0, 'n_nd_03': 0})
        d['n_tiles'] += 1
        d['n_gt_nd'] += r['n_gt_nd']
        for (c, area), m, ma, nd in zip(r['gt'], r['mc'], r['mc_any'], r['nd_conf']):
            d['has_defect'] = 1
            if c in names:
                d[f'n_gt_{names[c]}'] += 1
            inst.append({'model': name, 'frame': f, 'stem': r['stem'], 'cls': names.get(c, c), 'area_px': area,
                         'matched_conf': m, 'matched_conf_any': ma, 'nd_conf': nd})
        for c, sc in r['preds']:
            d['max_conf'] = max(d['max_conf'], sc)
            if c in names:
                k = f'max_conf_{names[c]}'
                d[k] = max(d[k], sc)
            d['n_det_03'] += int(sc >= 0.3)
        for sc in r['nd_preds']:
            d['max_conf_nd'] = max(d['max_conf_nd'], sc)
            d['n_nd_03'] += int(sc >= 0.3)
    return [fr[k] for k in sorted(fr)], inst


def write_dump(path, rows, fields):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader(); wr.writerows(rows)
    print('dump csv:', path, len(rows))


INST_FIELDS = ['model', 'frame', 'stem', 'cls', 'area_px', 'matched_conf', 'matched_conf_any', 'nd_conf']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('test')
    ap.add_argument('models', nargs='+', help='이름=경로 (.pt 또는 .onnx)')
    ap.add_argument('--imgsz', type=int, default=448)
    ap.add_argument('--conf', type=float, default=0.3, help='운영 임계 (P/R/patch_acc)')
    ap.add_argument('--device', default='0')
    ap.add_argument('--csv', default=None)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--agnostic', action='store_true', help='클래스를 무시하고 전부 defect 하나로 평가 (1클래스 모델 비교용)')
    ap.add_argument('--rates', default=None, help='패치·프레임 단위 미검율·과검율 CSV (conf 스윕 포함)')
    ap.add_argument('--rates-anyclass', action='store_true', help='--rates 의 클래스별 행에서 검출 클래스를 묻지 않음 (1클래스 모델을 4범주 GT 로 볼 때)')
    ap.add_argument('--keep-not-defect', action='store_true', help='not_defect 를 빼지 않고 일반 클래스로 평가 (not_defect 자체의 AP 를 볼 때)')
    ap.add_argument('--nd-id', type=int, default=None, help='이름이 없는 모델(.onnx)의 not_defect 클래스 id (없으면 not_defect 없음으로 봄)')
    ap.add_argument('--dump-frames', default=None, help='프레임마다 정답 수·최고 conf CSV (위 설명)')
    ap.add_argument('--dump-insts', default=None, help='정답 인스턴스마다 매칭된 검출 conf CSV (위 설명)')
    a = ap.parse_args()
    dumping = bool(a.dump_frames or a.dump_insts)

    root = os.path.abspath(os.path.expanduser(a.test))
    names = dsmod.load_names(root)
    gt_nd = set() if a.keep_not_defect else nd_ids(names)
    names = {c: n for c, n in names.items() if c not in gt_nd}
    if a.agnostic:
        names = {0: 'defect'}
    img_dir, lbl_dir = os.path.join(root, 'images'), os.path.join(root, 'labels')
    stems = sorted(os.path.splitext(f)[0] for f in os.listdir(img_dir) if f.endswith('.png'))
    if a.limit:
        stems = stems[:a.limit]
    print(f'{root}: {len(stems)} 패치, 클래스 {names}')

    all_rows, rate_rows = [], []
    frame_of = load_frame_map(root, stems) if a.rates or dumping else {}
    dump_fr, dump_in = [], []
    if a.rates:
        print(f'프레임 {len(set(frame_of[s] for s in stems))}')
    for spec in a.models:
        name, path = spec.split('=', 1)
        path = os.path.expanduser(path)
        if path.startswith('unet:'):
            det = UnetDetector(path[5:], a.device)
        elif path.startswith('qtseg:'):
            det = QtsegDetector(os.path.expanduser(path[6:]), a.device)
        elif path.endswith('.onnx'):
            det = OnnxDetector(path, a.imgsz, 0.001)
        else:
            det = PtDetector(path, a.imgsz, 0.001, a.device)
        print(f'== {name}: {path} (클래스 {det.nc})', flush=True)
        recs = [] if a.rates else None
        mnames = getattr(det, 'names', None)
        pred_nd = set() if a.keep_not_defect else nd_ids(mnames) if mnames else {a.nd_id} if a.nd_id is not None else set()
        drop = (gt_nd, pred_nd) if gt_nd or pred_nd else None
        drecs = [] if dumping else None
        rows = evaluate(name, det, stems, img_dir, lbl_dir, names, a.conf, a.agnostic, collect=recs, drop=drop, dump=drecs)
        if dumping:
            fr_rows, in_rows = dump_rows(name, drecs, frame_of, names)
            dump_fr.extend(fr_rows); dump_in.extend(in_rows)
        all_rows.extend(rows)
        for r in rows:
            extra = f"  patch_acc {r['patch_acc']:.3f}  {r['ms_per_patch']:.1f} ms" if 'patch_acc' in r else ''
            print(f"  {r['class']:>11s} n={r['n_gt']:5d}  AP50 {r['AP50']:.3f}  AP50-95 {r['AP50-95']:.3f}  P {r['P']:.3f} R {r['R']:.3f} F1 {r['F1']:.3f}{extra}")
        if a.rates:
            rr = compute_rates(name, recs, frame_of, names, a.conf, any_class=a.rates_anyclass)
            rate_rows.extend(rr); print_rates(rr, a.conf)
    if a.csv:
        fields = ['model', 'class', 'n_gt', 'AP50', 'AP50-95', 'P', 'R', 'F1', 'tp', 'fp', 'fn', 'patch_acc', 'ms_per_patch']
        with open(a.csv, 'w', newline='', encoding='utf-8') as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            wr.writerows(all_rows)
        print('csv:', a.csv)
    if a.rates:
        write_rates(a.rates, rate_rows)
    if a.dump_frames:
        cn = list(names.values())
        write_dump(a.dump_frames, dump_fr, ['model', 'frame', 'n_tiles', 'has_defect'] + [f'n_gt_{n}' for n in cn] + ['n_gt_nd', 'max_conf']
                   + [f'max_conf_{n}' for n in cn] + ['n_det_03', 'max_conf_nd', 'n_nd_03'])
    if a.dump_insts:
        write_dump(a.dump_insts, dump_in, INST_FIELDS)


if __name__ == '__main__':
    main()
