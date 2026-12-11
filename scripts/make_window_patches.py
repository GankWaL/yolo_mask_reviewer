#!/usr/bin/env python3
"""전수 검수 창 데이터셋(merge_review_parts.py 출력)을 현장 rov 결함 검출기 입력 단위(896 패치)로 다시 자른다 (2026-11-09).

현장 구형 모델(segment_model.onnx, 입력 1×3×448×448)은 rov defect_detector 가 자른 896 패치(stride 448, 패턴 마스크 10% 이상,
margin 30)를 448 로 줄여 받는다. 옛 학습셋 `train_896_260601` 과 같은 형식(896×896 3채널, images/{split}, labels/{split})으로 만든다.

- 판정 ok(train_exclude=0) 창의 라벨(0.714 배 창 좌표 정규화)을 원본 프레임 좌표로 되돌려 프레임 단위로 모은다.
  한 프레임에 ok 창이 둘 이상이면 클래스별 합집합 → 연결성분으로 다시 나눈다 (겹치는 창의 같은 인스턴스를 하나로).
- 패치 위치는 make_defect_patches.py 와 같다: 원본 프레임 → 마스킹 모델(rov 재현) → 인스턴스 bbox±margin 을 window·stride 로
  타일링, 창 안 마스크 비율 ≥ tolerance. 마스킹이 아무것도 못 찾고 라벨이 있으면 라벨 합집합으로 자른다 (mask_src=labels).
- 같은 프레임의 판정 ok 가 아닌 창(reject·보류)과 겹치는 패치는 버린다 — 그 영역의 라벨을 믿을 수 없어서.
- 분할은 프레임 단위로 make_window_tiles.py 와 같다: --test-frames → test, --val-manifest 의 frame → val, 나머지 → train.
- 이미지는 원본 프레임에서 그대로 자른 새 파일(리샘플 없음). --channels 3 이면 흑백을 3채널로 복제해 쓴다 (옛 학습셋과 같음).

python scripts/make_window_patches.py MERGED --raw RAW_FRAMES --out OUT --test-frames test_frames.txt \\
    --val-manifest VALID/manifest.csv [--hold HOLD/manifest.csv]
출력: OUT/images/{train,val,test}, OUT/labels/{train,val,test}, OUT/manifest.csv, OUT/frames.csv, OUT/data.yaml
"""
import argparse
import collections
import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from make_defect_patches import MASKING_ONNX, Masker, find_crop_positions, md5  # noqa: E402
from mask_reviewer import maskops  # noqa: E402
from split_by_category import ds_names, read_csv, write_csv  # noqa: E402

SPLITS = ('train', 'val', 'test')


def read_window_labels(path, w, h, x, y):
    """창 정규화 폴리곤 → 원본 프레임 픽셀 폴리곤 [(cls, (N,2))]. w,h 는 원본 기준 창 크기."""
    out = []
    if os.path.exists(path):
        for ln in open(path, encoding='utf-8'):
            p = ln.split()
            if len(p) >= 7:
                q = np.array(p[1:], np.float64).reshape(-1, 2)
                out.append((int(p[0]), q * [w, h] + [x, y]))
    return out


def frame_instances(polys, n_windows, fw, fh):
    """프레임 인스턴스 [(cls, (x0,y0,x1,y1), 로컬 bool 마스크)]."""
    inst = []
    if n_windows <= 1:
        for c, pts in polys:
            m = np.zeros((fh, fw), np.uint8)
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
            ys, xs = np.nonzero(m)
            if xs.size:
                x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
                inst.append((c, (x0, y0, x1, y1), m[y0:y1, x0:x1].astype(bool)))
        return inst
    for c in sorted({c for c, _ in polys}):
        m = np.zeros((fh, fw), np.uint8)
        for cc, pts in polys:
            if cc == c:
                cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            x0, y0, bw, bh = (int(v) for v in st[i, :4])
            inst.append((c, (x0, y0, x0 + bw, y0 + bh), lab[y0:y0 + bh, x0:x0 + bw] == i))
    return inst


def overlaps(ax, ay, aw, ah, bx, by, bw, bh):
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


def job(arg):
    frame, split, oks, bads, a, masker = arg
    gray = cv2.imread(os.path.join(a.raw, frame + '.png'), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return frame, None, f'이미지 읽기 실패: {frame}'
    fh, fw = gray.shape[:2]
    polys = []
    for r in oks:
        polys += read_window_labels(os.path.join(a.merged, 'labels', r['stem'] + '.txt'),
                                    int(r['w']), int(r['h']), int(r['x']), int(r['y']))
    inst = frame_instances(polys, len(oks), fw, fh)

    masks = masker(gray)
    mask_src = 'model'
    if not masks and inst:
        full = np.zeros((fh, fw), np.uint8)
        for _, (x0, y0, x1, y1), lm in inst:
            full[y0:y1, x0:x1] |= lm.astype(np.uint8)
        ys, xs = np.nonzero(full)
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        masks, mask_src = [((x0, y0, x1 - x0, y1 - y0), full[y0:y1, x0:x1] * 255, 0.0)], 'labels'

    positions = {}
    for bbox, mask, _ in masks:
        for x, y, cov in find_crop_positions(mask, bbox, fw, fh, a.window, a.stride, a.tolerance, a.mask_margin):
            if (x, y) not in positions or cov > positions[(x, y)]:
                positions[(x, y)] = cov
    W = a.window
    n_bad = 0
    kept, rows = set(), []
    for (x, y) in sorted(positions):
        if any(overlaps(x, y, W, W, int(b['x']), int(b['y']), int(b['w']), int(b['h'])) for b in bads):
            n_bad += 1
            continue
        lines, classes = [], set()
        for k, (c, (x0, y0, x1, y1), lm) in enumerate(inst):
            ix0, iy0, ix1, iy1 = max(x, x0), max(y, y0), min(x + W, x1), min(y + W, y1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            sub = lm[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
            if np.count_nonzero(sub) < a.min_frag:
                continue
            m = np.zeros((W, W), bool)
            m[iy0 - y:iy1 - y, ix0 - x:ix1 - x] = sub
            ln = maskops.mask_to_yolo_line(c, m, W, W, eps=a.eps, min_area=0.0)
            if ln and ln not in lines:  # 원본 창 라벨에 같은 폴리곤이 두 번 있는 경우
                lines.append(ln)
                classes.add(c)
                kept.add(k)
        stem = f'{frame}_x{x:04d}_y{y:04d}'
        crop = gray[y:y + W, x:x + W]
        if a.channels == 3:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        dst = os.path.join(a.out, 'images', split, stem + '.png')
        tmp = dst + '.tmp.png'
        cv2.imwrite(tmp, crop)
        os.replace(tmp, dst)
        with open(os.path.join(a.out, 'labels', split, stem + '.txt'), 'w', encoding='utf-8') as f:
            f.write(''.join(ln + '\n' for ln in lines))
        cls = '+'.join(a.names[c] for c in sorted(classes))
        rows.append(dict(stem=stem, split=split, frame=frame, source=oks[0]['source'], part=oks[0]['part'],
                         windows=';'.join(r['stem'] for r in oks), x=x, y=y, mask_src=mask_src,
                         mask_cov=f'{positions[(x, y)]:.3f}', n_mask=len(masks) if mask_src == 'model' else 0,
                         n_inst=len(lines), classes=cls, code=cls or 'no_defect'))
    lost = [k for k in range(len(inst)) if k not in kept]
    fr = dict(frame=frame, split=split, n_ok_windows=len(oks), n_bad_windows=len(bads), mask_src=mask_src if masks else '',
              n_mask=len(masks) if mask_src == 'model' else 0, n_patches=len(rows), n_drop_bad=n_bad, n_inst=len(inst),
              n_inst_kept=len(kept), lost=len(lost), lost_classes='+'.join(sorted({a.names[inst[k][0]] for k in lost})),
              lost_px=int(sum(np.count_nonzero(inst[k][2]) for k in lost)))
    return frame, (rows, fr), None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('merged', help='merge_review_parts.py 출력 (images/ labels/ manifest.csv: frame,x,y,w,h,status,train_exclude)')
    ap.add_argument('--raw', required=True, help='원본 프레임 폴더 (<frame>.png)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--test-frames', required=True)
    ap.add_argument('--val-manifest', required=True)
    ap.add_argument('--hold', action='append', default=[], help='보류 창 manifest (그 창과 겹치는 패치를 버림, 여러 번 가능)')
    ap.add_argument('--masking-onnx', default=MASKING_ONNX)
    ap.add_argument('--window', type=int, default=896, help='crop.yaml window_width/height')
    ap.add_argument('--stride', type=int, default=448, help='crop.yaml stride')
    ap.add_argument('--tolerance', type=float, default=0.1, help='crop.yaml window_tolerance_threshold')
    ap.add_argument('--mask-margin', type=int, default=30, help='crop.yaml mask_margin')
    ap.add_argument('--masking-imgsz', type=int, default=544)
    ap.add_argument('--masking-conf', type=float, default=0.25)
    ap.add_argument('--masking-nms', type=float, default=0.7)
    ap.add_argument('--mask-thr', type=float, default=0.2)
    ap.add_argument('--min-frag', type=int, default=8, help='패치에 잘린 조각 최소 픽셀 수 (원본 px)')
    ap.add_argument('--eps', type=float, default=0.7)
    ap.add_argument('--channels', type=int, choices=(1, 3), default=3)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0, help='앞에서 N 프레임만 (시험용)')
    a = ap.parse_args()
    a.merged, a.raw, a.out = (os.path.abspath(os.path.expanduser(p)) for p in (a.merged, a.raw, a.out))
    if os.path.exists(a.out):
        sys.exit(f'이미 있음: {a.out}')
    a.names = ds_names(a.merged)  # 4범주 또는 5클래스(not_defect)

    test = set(open(os.path.expanduser(a.test_frames)).read().split())
    val = {r['frame'] for r in csv.DictReader(open(os.path.expanduser(a.val_manifest), newline=''))}
    _, rows = read_csv(os.path.join(a.merged, 'manifest.csv'))
    ok = collections.defaultdict(list)
    bad = collections.defaultdict(list)
    for r in rows:
        if r.get('train_exclude', '0') in ('0', '') and r.get('status', 'ok') == 'ok':
            ok[r['frame']].append(r)
        else:
            bad[r['frame']].append(r)
    for h in a.hold:
        for r in csv.DictReader(open(os.path.expanduser(h), newline='')):
            bad[r['frame']].append(r)
    frames = sorted(ok)
    if a.limit:
        frames = frames[:a.limit]

    for s in SPLITS:
        for sub in ('images', 'labels'):
            os.makedirs(os.path.join(a.out, sub, s))
    masker = Masker(a.masking_onnx, a.masking_imgsz, a.masking_conf, a.masking_nms, a.mask_thr)
    jobs = [(f, 'test' if f in test else 'val' if f in val else 'train', ok[f], bad.get(f, []), a, masker) for f in frames]

    out_rows, out_frames, errors = [], [], []
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (f, res, err) in enumerate(ex.map(job, jobs), 1):
            if err:
                errors.append(err)
            else:
                out_rows += res[0]
                out_frames.append(res[1])
            if i % 200 == 0 or i == len(jobs):
                print(f'  {i}/{len(jobs)}  패치 {len(out_rows)}  {time.time() - t0:.0f}s', flush=True)

    fields = ['stem', 'split', 'frame', 'source', 'part', 'windows', 'x', 'y', 'mask_src', 'mask_cov', 'n_mask', 'n_inst', 'classes', 'code']
    write_csv(os.path.join(a.out, 'manifest.csv'), fields, sorted(out_rows, key=lambda d: (d['split'], d['stem'])))
    ffields = ['frame', 'split', 'n_ok_windows', 'n_bad_windows', 'mask_src', 'n_mask', 'n_patches', 'n_drop_bad', 'n_inst',
               'n_inst_kept', 'lost', 'lost_classes', 'lost_px']
    write_csv(os.path.join(a.out, 'frames.csv'), ffields, sorted(out_frames, key=lambda d: d['frame']))
    y = dict(path=a.out, train='images/train', val='images/val', test='images/test', names={i: n for i, n in enumerate(a.names)},
             source=a.merged, raw=a.raw, hold=a.hold or None,
             split=dict(test_frames=a.test_frames, val_manifest=a.val_manifest),
             patch=dict(window=a.window, stride=a.stride, window_tolerance_threshold=a.tolerance, mask_margin=a.mask_margin,
                        model_input=a.window // 2, channels=a.channels, masking_onnx=a.masking_onnx,
                        masking_onnx_md5=md5(a.masking_onnx), masking_imgsz=a.masking_imgsz, masking_conf=a.masking_conf,
                        masking_nms=a.masking_nms, mask_threshold=a.mask_thr, min_frag=a.min_frag,
                        note='rov robot_tasker defect_detector (preprocess→masking→crop) 재현. 검출 모델은 패치를 448×448 로 축소해 받는다.'))
    yaml.safe_dump(y, open(os.path.join(a.out, 'data.yaml'), 'w', encoding='utf-8'), allow_unicode=True, sort_keys=False)

    print(f'{a.out}: 프레임 {len(out_frames)} (오류 {len(errors)})')
    for s in SPLITS:
        rs = [r for r in out_rows if r['split'] == s]
        fs = [f for f in out_frames if f['split'] == s]
        inst = collections.Counter(c for r in rs for c in (r['classes'].split('+') if r['classes'] else []))
        print(f'  {s}: 프레임 {len(fs)} (패치 없음 {sum(1 for f in fs if not f["n_patches"])}), 패치 {len(rs)} '
              f'(라벨 있음 {sum(1 for r in rs if r["n_inst"])}), 클래스별 패치 {dict(inst)}, '
              f'라벨 폴백 {sum(1 for f in fs if f["mask_src"] == "labels")}, 보류·reject 겹침으로 버린 패치 {sum(f["n_drop_bad"] for f in fs)}, '
              f'못 들어간 인스턴스 {sum(f["lost"] for f in fs)}/{sum(f["n_inst"] for f in fs)}')
    for e in errors:
        print('[error]', e)


if __name__ == '__main__':
    main()
