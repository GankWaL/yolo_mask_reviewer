#!/usr/bin/env python3
"""패턴 영역 한 번에 추론(full-pass) 의 파이썬 참조 구현 + 타일(896/448) 방식과의 정확도·시간 비교 (2026-10-22).

rov crop_block 의 full 모드와 같은 규칙으로 프레임의 패턴 인스턴스(마스킹 ONNX, make_defect_patches.py 재현)마다 bbox±margin 을 align 배수로
넓힌 창 1장을 잘라 모델을 축소 없이 한 번 돌리고, 결과를 프레임 좌표로 되돌린다. 평가는 패치 데이터셋(val)의 각 패치 창으로 잘라
eval_defects.evaluate 와 같은 지표(AP50·F1·patch_acc)로 — 타일 방식(eval_defects 의 PtDetector, 패치마다 추론)과 같은 잣대.

  CUDA_DEVICE_ORDER=PCI_BUS_ID python scripts/fullpass_defects.py VAL_PATCH_DS FRAMES_DIR --pt RUNS/.../best.pt [--imgsz 896] [--align 32] [--max-window 1792] [--limit-frames 200] [--csv OUT.csv]
      [--scale 0.714]   창을 이 배율로 줄여 한 번에 추론 (640 모델 = 896 패치 기준 0.714). 마스크는 원 크기로 되돌린다. 시간은 축소된 창 면적에 비례. (2026-10-23)

VAL_PATCH_DS: 패치 데이터셋(images/labels/manifest.csv, manifest 에 frame·x·y). FRAMES_DIR: 원본 프레임 images/ 가 있는 데이터셋 루트.
출력: 모델별 표(타일 vs full) + 프레임당 창 수·창 크기·추론 시간. .pt 는 FringeNormalize 층 포함 ultralytics 모델도 된다(register_ultralytics).
"""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
import eval_defects as ev  # noqa: E402
import make_defect_patches as mp  # noqa: E402


def split_window(win, max_area, align=32, overlap=128):
    """rov CropBlock::SplitWindow: 면적 상한을 넘는 창을 긴 축으로 겹치게 나눈다."""
    x, y, w, h = win
    if max_area <= 0 or w * h <= max_area:
        return [win]
    along_w = w >= h; L = w if along_w else h; other = h if along_w else w
    n = -(-(w * h) // max_area); piece = -(-(L + (n - 1) * overlap) // n); piece = min(((piece + align - 1) // align) * align, L); step = max(1, piece - overlap)
    out = []
    for i in range(n):
        s0 = min(i * step, L - piece) if i < n - 1 else L - piece
        out.append((x + s0, y, piece, other) if along_w else (x, y + s0, other, piece))
    return out


def full_windows(masks, w, h, margin, align, max_window, max_window_h=None):
    """rov CropBlock::FullWindow 와 동일: 인스턴스 bbox±margin → align 배수 창. 폭 > max_window 또는 높이 > max_window_h 면 None(타일 폴백).
    패턴 창은 가로로 긴 직사각(폭 p50 1984·p90 2464, 높이 p50 1168·p90 1482; 2026-10-22 val 150프레임)이라 폭·높이 제한을 따로 둔다."""
    max_window_h = max_window_h or max_window
    out = []
    for bbox, _mask, _ in masks:
        bx, by, bw, bh = bbox
        x1, y1 = max(0, bx - margin), max(0, by - margin)
        x2, y2 = min(w, bx + bw + margin), min(h, by + bh + margin)
        ww = ((max(1, x2 - x1) + align - 1) // align) * align
        hh = ((max(1, y2 - y1) + align - 1) // align) * align
        if ww > max_window or hh > max_window_h:
            out.append(None); continue
        ww, hh = min(ww, w), min(hh, h)
        if x1 + ww > w: x1 = w - ww
        if y1 + hh > h: y1 = h - hh
        out.append((x1, y1, ww, hh))
    return out


class FullPassDetector:
    """프레임 단위로 full 창을 한 번 추론해 두고, 패치 stem 이 오면 그 창으로 잘라 돌려준다 (eval_defects.evaluate 호환)."""
    def __init__(self, pt, frames_dir, manifest_rows, conf, device, align, max_window, margin, masking_args, max_window_h=None, scale=1.0):
        from ultralytics import YOLO
        try:
            from defect_models import register_ultralytics
            register_ultralytics()
        except Exception:
            pass
        self.model = YOLO(pt)
        self.frames_dir, self.conf, self.device = frames_dir, conf, device
        self.align, self.max_window, self.margin, self.masking = align, max_window, margin, masking_args
        self.max_window_h = max_window_h or max_window
        self.max_area = 0
        self.scale = scale
        self.patch_of = {r['stem']: (r['frame'], int(r['x']), int(r['y']), int(r['width']), int(r['height'])) for r in manifest_rows}
        self.cache = {}
        self.stats = {'frames': 0, 'windows': 0, 'fallback': 0, 'split': 0, 'win_px': [], 'infer_px': [], 'ms': []}

    def _frame(self, frame):
        if frame in self.cache:
            return self.cache[frame]
        img = cv2.imread(os.path.join(self.frames_dir, 'images', frame + '.png'), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape
        masks = self.masking(img)
        wins = full_windows(masks, w, h, self.margin, self.align, self.max_window, self.max_window_h)
        preds = []  # (cls, score, mask bool full-frame)
        t0 = time.time()
        run = []   # (x, y, w, h) 창 목록: full 창(면적 상한 넘으면 분할), 또는 폴백이면 896/448 타일 (rov crop_block 과 동일)
        for (bbox, mask, _), win in zip(masks, wins):
            if win is None:
                self.stats['fallback'] += 1
                run += [(x, y, 896, 896) for x, y, _c in mp.find_crop_positions(mask, bbox, w, h, 896, 448, 0.1, self.margin)]
            else:
                parts = split_window(win, self.max_area, self.align)
                self.stats['split'] += len(parts) - 1
                run += parts
        for win in run:
            x, y, ww, hh = win
            crop = cv2.cvtColor(img[y:y + hh, x:x + ww], cv2.COLOR_GRAY2BGR)
            sh, sw = hh, ww
            if self.scale != 1.0:   # 창을 배율로 줄여 추론 (align 배수), 마스크는 아래서 원 크기로
                sh = max(self.align, int(round(hh * self.scale / self.align)) * self.align)
                sw = max(self.align, int(round(ww * self.scale / self.align)) * self.align)
                crop = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA)
            r = self.model.predict(crop, imgsz=(sh, sw), conf=0.001, device=self.device, verbose=False, retina_masks=True, max_det=300)[0]
            self.stats['windows'] += 1; self.stats['win_px'].append(ww * hh / 1e6); self.stats['infer_px'].append(sw * sh / 1e6)
            if r.masks is None:
                continue
            ms = r.masks.data.cpu().numpy() > 0.5
            cls = r.boxes.cls.cpu().numpy().astype(int); sc = r.boxes.conf.cpu().numpy()
            for k in range(len(cls)):
                m = ms[k]
                if m.shape != (hh, ww):
                    m = cv2.resize(m.astype(np.uint8), (ww, hh), interpolation=cv2.INTER_NEAREST) > 0
                preds.append((int(cls[k]), float(sc[k]), (x, y, m)))
        self.stats['ms'].append((time.time() - t0) * 1000.0); self.stats['frames'] += 1
        self.cache = {frame: preds}  # 프레임 하나만 유지 (stem 은 프레임 순으로 온다)
        return preds

    def __call__(self, gray):
        raise RuntimeError('use call_stem')

    def call_stem(self, stem):
        frame, px, py, pw, ph = self.patch_of[stem]
        out = []
        for c, s, (x, y, m) in self._frame(frame):
            # 창 마스크를 패치 창으로 자른다
            ix0, iy0 = max(px, x), max(py, y); ix1, iy1 = min(px + pw, x + m.shape[1]), min(py + ph, y + m.shape[0])
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            pm = np.zeros((ph, pw), bool); pm[iy0 - py:iy1 - py, ix0 - px:ix1 - px] = m[iy0 - y:iy1 - y, ix0 - x:ix1 - x]
            if pm.sum() >= 30:
                out.append((c, s, pm))
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('val'); ap.add_argument('frames')
    ap.add_argument('--pt', required=True)
    ap.add_argument('--imgsz', type=int, default=896, help='타일 방식 추론 크기 (896 모델이면 896)')
    ap.add_argument('--align', type=int, default=32); ap.add_argument('--max-window', type=int, default=2880, help='창 폭 상한'); ap.add_argument('--max-window-h', type=int, default=1792, help='창 높이 상한'); ap.add_argument('--margin', type=int, default=30); ap.add_argument('--max-area', type=int, default=3000000, help='창 면적 상한(px), 넘으면 긴 축 분할 (0 = 분할 없음)')
    ap.add_argument('--conf', type=float, default=0.3); ap.add_argument('--device', default='0')
    ap.add_argument('--scale', type=float, default=1.0, help='full 창 축소 배율 (640 모델 = 0.714). 1.0 = 원 해상도')
    ap.add_argument('--limit-frames', type=int, default=0); ap.add_argument('--csv', default=None)
    ap.add_argument('--rates', default=None, help='패치·프레임 단위 미검율·과검율 CSV (eval_defects.compute_rates, 타일·full 둘 다)')
    ap.add_argument('--masking-onnx', default=mp.MASKING_ONNX)
    a = ap.parse_args()
    import yaml
    names = yaml.safe_load(open(os.path.join(a.val, 'dataset.yaml')))['names']; names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    rows = list(csv.DictReader(open(os.path.join(a.val, 'manifest.csv'))))
    frames = sorted({r['frame'] for r in rows})
    if a.limit_frames:
        frames = frames[:a.limit_frames]
    rows = [r for r in rows if r['frame'] in set(frames)]
    stems = [r['stem'] for r in sorted(rows, key=lambda r: (r['frame'], r['stem']))]
    img_dir, lbl_dir = os.path.join(a.val, 'images'), os.path.join(a.val, 'labels')
    print(f'val 패치 {len(stems)} (프레임 {len(frames)}), 모델 {a.pt}')
    # 마스킹 (make_defect_patches 재현)
    masker = mp.Masker(a.masking_onnx) if hasattr(mp, 'Masker') else None
    if masker is None:
        raise SystemExit('make_defect_patches.Masker 를 찾지 못함 — 마스킹 함수 이름을 확인')
    masking = lambda img: masker(img)  # noqa: E731
    # 1) 타일: 패치마다 추론 (eval_defects.PtDetector)
    tile = ev.PtDetector(a.pt, a.imgsz, 0.001, a.device)
    rec_tile, rec_full = ([], []) if a.rates else (None, None)
    t0 = time.time(); rows_tile = ev.evaluate('tile896', tile, stems, img_dir, lbl_dir, names, a.conf, collect=rec_tile); t_tile = time.time() - t0
    # 2) full: 프레임마다 창 1장 추론
    fp = FullPassDetector(a.pt, a.frames, rows, 0.001, a.device, a.align, a.max_window, a.margin, masking, a.max_window_h, a.scale); fp.max_area = a.max_area
    class _Adapter:
        def __init__(self): self.i = 0
        def __call__(self, gray):
            s = stems[self.i]; self.i += 1; return fp.call_stem(s)
    t0 = time.time(); rows_full = ev.evaluate('fullpass', _Adapter(), stems, img_dir, lbl_dir, names, a.conf, collect=rec_full); t_full = time.time() - t0
    for rs in (rows_tile, rows_full):
        for r in rs:
            print(f"{r['model']:9s} {r['class']:10s} n_gt {r['n_gt']:5d} AP50 {r['AP50']:.3f} AP50-95 {r['AP50-95']:.3f} P {r['P']:.3f} R {r['R']:.3f} F1 {r['F1']:.3f}" + (f" patch_acc {r['patch_acc']:.3f}" if 'patch_acc' in r else ''))
    st = fp.stats
    print(f"full-pass: 프레임 {st['frames']}, 창 {st['windows']} (프레임당 {st['windows'] / max(1, st['frames']):.2f}), 타일 폴백 인스턴스 {st['fallback']}, 분할로 늘어난 창 {st['split']}, 창 면적 MP 중앙 {np.median(st['win_px']) if st['win_px'] else 0:.2f} p90 {np.percentile(st['win_px'], 90) if st['win_px'] else 0:.2f} max {max(st['win_px']) if st['win_px'] else 0:.2f}, 추론 면적(배율 {a.scale}) 중앙 {np.median(st['infer_px']) if st['infer_px'] else 0:.2f} p90 {np.percentile(st['infer_px'], 90) if st['infer_px'] else 0:.2f} max {max(st['infer_px']) if st['infer_px'] else 0:.2f}, 프레임당 추론 {np.median(st['ms']) if st['ms'] else 0:.0f} ms (이 PC GPU)")
    print(f"타일 전체 {t_tile:.0f}s / full 전체 {t_full:.0f}s (마스킹·평가 포함)")
    if a.rates:
        frame_of = {r['stem']: r['frame'] for r in rows}
        rr = ev.compute_rates('tile896', rec_tile, frame_of, names, a.conf) + ev.compute_rates('fullpass', rec_full, frame_of, names, a.conf)
        ev.print_rates(rr, a.conf); ev.write_rates(a.rates, rr)
    if a.csv:
        with open(a.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for rs in (rows_tile, rows_full) for r in rs for k in r})); w.writeheader(); w.writerows(rows_tile + rows_full)


if __name__ == '__main__':
    main()
