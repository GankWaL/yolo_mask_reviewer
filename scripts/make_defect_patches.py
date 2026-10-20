#!/usr/bin/env python3
"""결함 검수 데이터셋(전체 프레임) → rov 결함 검출기가 실제로 받는 패치 단위 데이터셋.

현장 rov 의 robot_tasker defect_detector 파이프라인(preprocess → masking → crop → detection)을 그대로 따라 자른다:
  1. masking: 전체 프레임을 544×544 letterbox(우/하단 0 패딩, 1/255)로 마스킹 모델(ONNX, 현장 배포본과 같은 파일)에 넣어
     제품 패턴 인스턴스 마스크(bbox + bbox 로컬 마스크)를 얻는다. conf 0.25, NMS 0.7, 마스크 임계 0.2 (masking.yaml).
  2. crop: 인스턴스마다 bbox ± mask_margin(30px) 스캔 영역을 window(896×896)로 stride(448) 간격 타일링하고, 윈도우 안 마스크 비율이
     window_tolerance_threshold(0.1) 이상인 위치만 남긴다 (crop_block.cpp FindCropPositions). 스캔 영역이 윈도우보다 작으면 윈도우
     크기로 늘린다. 같은 프레임에서 겹치는 위치는 한 번만 자른다.
  3. detection 은 이 896 패치를 448×448 로 축소해 추론한다 → 학습 imgsz 448 에 해당.
결함 라벨(YOLO-seg 폴리곤)은 패치 창으로 잘라 패치 좌표로 다시 쓴다. 마스킹 모델이 아무것도 못 찾은 프레임은 라벨 마스크의 합집합을
인스턴스로 써서 자른다 (manifest mask_src=labels; `--no-fallback` 으로 끔). 라벨도 없으면 패치가 나오지 않는다.

패치 이름: <프레임 stem>_x<좌상단 x>_y<좌상단 y>.png (896×896, 원본과 같은 1채널 PNG, 새 파일 — 하드링크 아님).
manifest.csv: stem, source, code(클래스 묶음: code_by_class.py 와 같은 규칙), labeler, n_inst, classes, width, height,
              frame, x, y, mask_src(model|labels), mask_cov(윈도우 안 마스크 비율), n_mask(프레임의 마스킹 인스턴스 수)
frames.csv:   프레임별 n_mask, mask_src, n_patches, n_label, n_label_kept(패치에 한 번이라도 들어간 라벨 인스턴스), lost(한 패치에도
              안 들어간 라벨 인스턴스 — 패턴 마스크 밖 결함)

python scripts/make_defect_patches.py ~/jhw/data/SL_defects/relabeling_20251219_20260106 \\
    --out ~/jhw/data/SL_defects/relabeling_20251219_20260106_patch896 [--dry-run]
"""
import argparse
import collections
import csv
import hashlib
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mask_reviewer import dataset as dsmod  # noqa: E402
from mask_reviewer import maskops  # noqa: E402
from code_by_class import code_of_classes  # noqa: E402

# 현장 배포본과 md5 가 같은 마스킹 모델 (robot0 ~/rov-deploy/config/tasker/robot_tasker/defect_detector/model/masking_model.onnx, 2026-10-19 확인)
MASKING_ONNX = os.path.expanduser(
    '~/Workspace/Modules/rov/src/modules/vision/app/test/defect_detector/resource/model/masking_model.onnx')


# ---------------------------------------------------------------- rov masking_block 재현
class Masker:
    """rov preprocess_block + masking_block: 프레임 → [(bbox(x,y,w,h), bbox 로컬 마스크 u8)]."""

    def __init__(self, onnx_path, imgsz=544, conf=0.25, nms=0.7, mask_thr=0.2, seg_hw=136, threads=2):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(onnx_path, so, providers=['CPUExecutionProvider'])
        self.in_name = self.sess.get_inputs()[0].name
        outs = {o.name: o.shape for o in self.sess.get_outputs()}
        self.det_name = 'outputs'
        self.proto_name = next(n for n, s in outs.items() if len(s) == 4 and s[2] == seg_hw and s[3] == seg_hw)
        self.imgsz, self.conf, self.nms, self.mask_thr, self.seg_hw = imgsz, conf, nms, mask_thr, seg_hw

    def __call__(self, gray):
        h, w = gray.shape[:2]
        m = self.imgsz
        # PackNchwSlot: 비율 보존 resize + 우/하단 0 패딩, 1/255, 1채널은 3채널 복제
        r = min(m / w, m / h)
        uw, uh = max(1, int(r * w)), max(1, int(r * h))
        resized = cv2.resize(gray, (uw, uh), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((m, m), np.float32)
        canvas[:uh, :uw] = resized.astype(np.float32) * (1.0 / 255.0)
        x = np.broadcast_to(canvas[None, None], (1, 3, m, m)).astype(np.float32, copy=True)
        det, proto = self.sess.run([self.det_name, self.proto_name], {self.in_name: x})
        det, proto = det[0], proto[0]            # [C, A], [S, PH, PW]
        channels, anchors = det.shape
        nseg = proto.shape[0]
        ncls = channels - nseg - 4
        sx, sy = uw / w, uh / h

        scores_all = det[4:4 + ncls]
        cls_ids = scores_all.argmax(0)
        scores = scores_all.max(0)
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
        if not sel:
            return []
        ph = pw = self.seg_hw
        valid_w = min(max(int(round(pw * uw / m)), 1), pw)
        valid_h = min(max(int(round(ph * uh / m)), 1), ph)
        psx, psy = valid_w / w, valid_h / h
        proto2 = proto.reshape(nseg, -1)
        out = []
        for j in sel:
            a = aid[j]
            coef = det[4 + ncls:4 + ncls + nseg, a]
            logit = (coef @ proto2).reshape(ph, pw)
            sig = 1.0 / (1.0 + np.exp(-logit))
            bx, by, bw, bh = boxes[j]
            px0 = min(max(int(math.floor(bx * psx)), 0), valid_w - 1)
            py0 = min(max(int(math.floor(by * psy)), 0), valid_h - 1)
            px1 = min(max(int(math.ceil((bx + bw) * psx)), px0 + 1), valid_w)
            py1 = min(max(int(math.ceil((by + bh) * psy)), py0 + 1), valid_h)
            prob = cv2.resize(sig[py0:py1, px0:px1], (bw, bh), interpolation=cv2.INTER_LINEAR)
            mask = (prob > self.mask_thr).astype(np.uint8) * 255
            out.append(((bx, by, bw, bh), mask, sc[j]))
        return out


# ---------------------------------------------------------------- rov crop_block 재현
def _fill(lo, hi, s):
    if hi <= lo:
        return [lo]
    v = list(range(lo, hi + 1, s))
    if v[-1] != hi:
        v.append(hi)
    return v


def find_crop_positions(mask, bbox, img_w, img_h, win, stride, tol, margin):
    """crop_block.cpp FindCropPositions. mask 는 bbox 로컬 u8, bbox=(x,y,w,h) 전역. 반환 [(x, y, 커버리지)]."""
    bx, by, bw, bh = bbox
    mh, mw = mask.shape[:2]
    integ = cv2.integral((mask > 0).astype(np.uint8))      # (mh+1, mw+1)
    if integ[mh, mw] == 0:
        return []
    x1, y1 = max(0, bx - margin), max(0, by - margin)
    x2, y2 = min(img_w, bx + bw + margin), min(img_h, by + bh + margin)
    if x2 - x1 < win:
        if x1 + win <= img_w:
            x2 = x1 + win
        else:
            x1 = x2 - win
    if y2 - y1 < win:
        if y1 + win <= img_h:
            y2 = y1 + win
        else:
            y1 = y2 - win
    x_max, y_max = max(x1, x2 - win), max(y1, y2 - win)
    inv = 1.0 / (win * win)
    out = []
    for y in _fill(y1, y_max, stride):
        ly0, ly1 = min(max(y - by, 0), mh), min(max(y + win - by, 0), mh)
        for x in _fill(x1, x_max, stride):
            lx0, lx1 = min(max(x - bx, 0), mw), min(max(x + win - bx, 0), mw)
            s = int(integ[ly1, lx1] - integ[ly0, lx1] - integ[ly1, lx0] + integ[ly0, lx0])
            cov = s * inv
            if cov >= tol:
                out.append((x, y, cov))
    return out


# ---------------------------------------------------------------- 프레임 처리
def load_labels(path, w, h):
    inst = []
    if not os.path.exists(path):
        return inst
    with open(path, encoding='utf-8') as f:
        for line in f:
            p = maskops.parse_yolo_line(line, w, h)
            if p:
                inst.append(p)
    return inst


def labels_as_instance(inst, w, h):
    """라벨 폴리곤 합집합을 (bbox, bbox 로컬 마스크) 인스턴스로 (마스킹 폴백)."""
    full = np.zeros((h, w), np.uint8)
    for _, pts in inst:
        cv2.fillPoly(full, [np.round(pts).astype(np.int32)], 255)
    ys, xs = np.nonzero(full)
    if xs.size == 0:
        return None
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    return ((x0, y0, x1 - x0, y1 - y0), full[y0:y1, x0:x1], 0.0)


def process_frame(job):
    stem, img_path, lbl_path, row, out_img_dir, out_lbl_dir, a, masker = job
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return stem, None, f'이미지 읽기 실패: {img_path}'
    h, w = gray.shape[:2]
    inst = load_labels(lbl_path, w, h)

    masks = masker(gray)
    mask_src = 'model'
    if not masks and inst and not a.no_fallback:
        fb = labels_as_instance(inst, w, h)
        masks, mask_src = ([fb] if fb else []), 'labels'

    positions = {}
    for bbox, mask, _ in masks:
        for x, y, cov in find_crop_positions(mask, bbox, w, h, a.window, a.stride, a.tolerance, a.mask_margin):
            if (x, y) not in positions or cov > positions[(x, y)]:
                positions[(x, y)] = cov

    kept = set()
    patches = []
    for (x, y) in sorted(positions):
        lines, classes = [], set()
        for k, (cls, pts) in enumerate(inst):
            if pts[:, 0].max() < x or pts[:, 0].min() > x + a.window or pts[:, 1].max() < y or pts[:, 1].min() > y + a.window:
                continue
            m = np.zeros((a.window, a.window), np.uint8)
            cv2.fillPoly(m, [np.round(pts - np.array([x, y])).astype(np.int32)], 1)
            if not m.any():
                continue
            line = maskops.mask_to_yolo_line(cls, m.astype(bool), a.window, a.window, eps=a.eps, min_area=a.min_area)
            if line:
                lines.append(line); classes.add(cls); kept.add(k)
        pstem = f'{stem}_x{x:04d}_y{y:04d}'
        if not a.dry_run:
            crop = gray[y:y + a.window, x:x + a.window]
            dst = os.path.join(out_img_dir, pstem + '.png')
            if not os.path.exists(dst):
                tmp = dst + '.tmp.png'
                cv2.imwrite(tmp, crop)
                os.replace(tmp, dst)
            with open(os.path.join(out_lbl_dir, pstem + '.txt'), 'w', encoding='utf-8') as f:
                f.write('\n'.join(lines) + ('\n' if lines else ''))
        patches.append({'stem': pstem, 'source': row.get('source', ''), 'code': '', 'labeler': row.get('labeler', ''),
                        'n_inst': len(lines), 'classes': sorted(classes), 'width': a.window, 'height': a.window,
                        'frame': stem, 'x': x, 'y': y, 'mask_src': mask_src, 'mask_cov': f'{positions[(x, y)]:.3f}',
                        'n_mask': len(masks) if mask_src == 'model' else 0})
    frame = {'stem': stem, 'n_mask': len(masks) if mask_src == 'model' else 0, 'mask_src': mask_src if masks else '',
             'n_patches': len(patches), 'n_label': len(inst), 'n_label_kept': len(kept), 'lost': len(inst) - len(kept),
             'lost_classes': ';'.join(sorted({str(inst[k][0]) for k in range(len(inst)) if k not in kept}))}
    return stem, (patches, frame), None


def md5(path):
    hsh = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            hsh.update(chunk)
    return hsh.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset', help='검수 데이터셋 (images/ labels/ manifest.csv dataset.yaml)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--masking-onnx', default=MASKING_ONNX)
    ap.add_argument('--window', type=int, default=896, help='crop.yaml window_width/height')
    ap.add_argument('--stride', type=int, default=448, help='crop.yaml stride')
    ap.add_argument('--tolerance', type=float, default=0.1, help='crop.yaml window_tolerance_threshold')
    ap.add_argument('--mask-margin', type=int, default=30, help='crop.yaml mask_margin')
    ap.add_argument('--masking-imgsz', type=int, default=544, help='preprocess.yaml target_width/height')
    ap.add_argument('--masking-conf', type=float, default=0.25)
    ap.add_argument('--masking-nms', type=float, default=0.7)
    ap.add_argument('--mask-thr', type=float, default=0.2)
    ap.add_argument('--no-fallback', action='store_true', help='마스킹 실패 프레임을 라벨 합집합으로 자르지 않음')
    ap.add_argument('--min-area', type=float, default=16.0, help='패치 안 라벨 조각 최소 면적(px²)')
    ap.add_argument('--eps', type=float, default=0.7)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0, help='앞에서 N 장만 (시험용)')
    ap.add_argument('--dry-run', action='store_true', help='패치 파일은 쓰지 않고 집계만')
    a = ap.parse_args()

    root = os.path.abspath(os.path.expanduser(a.dataset))
    out = os.path.abspath(os.path.expanduser(a.out))
    names = dsmod.load_names(root)
    manifest = dsmod.load_manifest(root)
    img_dir, lbl_dir = os.path.join(root, 'images'), os.path.join(root, 'labels')
    stems = sorted(os.path.splitext(f)[0] for f in os.listdir(img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')))
    if a.limit:
        stems = stems[:a.limit]
    exts = {os.path.splitext(f)[0]: f for f in os.listdir(img_dir)}
    out_img, out_lbl = os.path.join(out, 'images'), os.path.join(out, 'labels')
    if not a.dry_run:
        os.makedirs(out_img, exist_ok=True)
        os.makedirs(out_lbl, exist_ok=True)

    masker = Masker(a.masking_onnx, a.masking_imgsz, a.masking_conf, a.masking_nms, a.mask_thr)
    jobs = [(s, os.path.join(img_dir, exts[s]), os.path.join(lbl_dir, s + '.txt'), manifest.get(s, {}),
             out_img, out_lbl, a, masker) for s in stems]

    rows, frames, errors = [], [], []
    t0, done = time.time(), 0
    with ThreadPoolExecutor(a.workers) as ex:
        for stem, res, err in ex.map(process_frame, jobs):
            done += 1
            if err:
                errors.append(err)
                continue
            patches, frame = res
            for p in patches:
                p['code'] = code_of_classes(set(p['classes']), names)
                p['classes'] = ';'.join(names.get(c, str(c)) for c in p['classes'])
            rows.extend(patches)
            frames.append(frame)
            if done % 200 == 0 or done == len(jobs):
                print(f'  {done}/{len(jobs)}  패치 {len(rows)}  {time.time() - t0:.0f}s', flush=True)

    # 집계
    per_code = collections.Counter(r['code'] for r in rows)
    per_cls = collections.Counter()
    for r in rows:
        for c in filter(None, r['classes'].split(';')):
            per_cls[c] += 1
    n_model = sum(1 for f in frames if f['mask_src'] == 'model')
    n_fb = sum(1 for f in frames if f['mask_src'] == 'labels')
    n_none = sum(1 for f in frames if not f['mask_src'])
    lost = sum(f['lost'] for f in frames)
    n_label = sum(f['n_label'] for f in frames)
    print(f'프레임 {len(frames)}: 마스킹 성공 {n_model}, 라벨 폴백 {n_fb}, 패치 없음 {n_none} (오류 {len(errors)})')
    print(f'패치 {len(rows)} (프레임당 평균 {len(rows) / max(1, len(frames)):.1f}), 라벨 있는 패치 {sum(1 for r in rows if r["n_inst"])}, '
          f'패치 인스턴스 {sum(r["n_inst"] for r in rows)}')
    print(f'라벨 인스턴스 {n_label} 중 패치에 못 들어간 것 {lost}')
    print('클래스별 패치 수:', dict(sorted(per_cls.items())))
    print('code 별 패치 수:', dict(sorted(per_code.items(), key=lambda t: -t[1])))
    for e in errors:
        print('[error]', e)
    if a.dry_run:
        return

    fields = ['stem', 'source', 'code', 'labeler', 'n_inst', 'classes', 'width', 'height', 'frame', 'x', 'y', 'mask_src', 'mask_cov', 'n_mask']
    with open(os.path.join(out, 'manifest.csv'), 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)
    ffields = ['stem', 'n_mask', 'mask_src', 'n_patches', 'n_label', 'n_label_kept', 'lost', 'lost_classes']
    with open(os.path.join(out, 'frames.csv'), 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=ffields)
        wr.writeheader()
        wr.writerows(frames)
    y = {'path': out, 'train': 'images', 'val': 'images', 'names': {i: names[i] for i in sorted(names)}, 'keep_holes': False,
         'source_dataset': root,
         'patch': {'window': a.window, 'stride': a.stride, 'window_tolerance_threshold': a.tolerance, 'mask_margin': a.mask_margin,
                   'model_input': a.window // 2, 'masking_onnx': a.masking_onnx, 'masking_onnx_md5': md5(a.masking_onnx),
                   'masking_imgsz': a.masking_imgsz, 'masking_conf': a.masking_conf, 'masking_nms': a.masking_nms,
                   'mask_threshold': a.mask_thr, 'fallback_labels': not a.no_fallback,
                   'note': 'rov robot_tasker defect_detector (preprocess→masking→crop) 재현. 검출 모델은 패치를 448×448 로 축소해 받는다.'}}
    with open(os.path.join(out, 'dataset.yaml'), 'w', encoding='utf-8') as f:
        yaml.safe_dump(y, f, allow_unicode=True, sort_keys=False)
    print(f'완료: {out}')


if __name__ == '__main__':
    main()
