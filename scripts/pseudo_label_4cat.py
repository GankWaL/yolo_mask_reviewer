#!/usr/bin/env python3
"""옛 1클래스 학습셋(train_896_260601, 라벨 defect 하나)의 인스턴스에 4범주 종류를 자동 부여해 4범주 학습에 합칠 데이터셋을 만든다 (2026-10-26).

  CUDA_DEVICE_ORDER=PCI_BUS_ID python scripts/pseudo_label_4cat.py OLD_DS --out OUT \\
      --pt RUNS/cat4_y26s_640_fn_dice_20261023/weights/best.pt --imgsz 640 --unet RUNS/cat4_unet_448_fn_skel_20261023/best.pt [--device 0] [--limit N] [--empty-keep 1.0]

OLD_DS: images/{train,val}, labels/{train,val} (YOLO seg 폴리곤, 클래스 0 뿐). OUT: images/(하드링크, train+val 합침) labels/ manifest.csv changes.csv dataset.yaml.

인스턴스마다 (위에서부터 처음 맞는 것; 기준표 docs/label_criteria_20261021.md 와 apply_label_criteria.py 의 수치 그대로):
  삭제     면적 < --min-area(기본 0 = 하한 없음), 패턴 밖(v5 패턴 가중 w ≥ 0.1 픽셀 없음)
  ① yolo   4범주 YOLO 검출(conf ≥ --conf 0.1)과 마스크 IoU ≥ 0.3 또는 GT 덮임 ≥ 0.5 로 맞으면 그 검출의 종류
  ② rule   길쭉함 ≥ 3 → 두께 ≤ 18px 면 scratch, 아니면 streak
  ③ unet   UNet 확률맵의 GT 마스크 안 전경(배경 아님) 비율 ≥ 0.3 이면 전경 다수 클래스 (spot 인데 긴변 > 60px 면 streak)
  ④ rule5  긴변 ≤ 60px 이면 spot (기준표 ⑤ "나머지 → spot"; 작은 무늬 얼룩(waterstain)은 못 가른다)
  ⑤ none   긴변 > 60px 인데 못 정함 → 그 패치는 통째로 뺀다 (라벨 없는 결함을 배경으로 가르치지 않기 위해).
           600장 시험에서 여기 걸린 라벨은 면적 중앙 69,000px²·긴변 320px 의 영역 라벨(edgecrack 둘레·stain)이었다.
빈 라벨 패치는 --empty-keep 비율만큼(결정적 샘플링) 하드링크로 넣는다.
"""
import argparse
import csv
import hashlib
import os
import sys
import time

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
from apply_label_criteria import metrics, poly_to_line  # noqa: E402
from preprocess_dataset import pattern_weight  # noqa: E402

NAMES = ['spot', 'waterstain', 'scratch', 'streak']


class UnetProbs:
    def __init__(self, path, device):
        import torch
        from defect_models import DefectUNet
        ck = torch.load(path, map_location='cpu', weights_only=False)
        self.names = ck['names']; self.img = int(ck.get('img', 448)); self.dev = torch.device(f'cuda:{device}')
        self.model = DefectUNet(nc=len(self.names), pre_out=ck.get('pre_out', 'bgr'), pretrained=False).to(self.dev).eval()
        self.model.load_state_dict(ck['model'])

    def __call__(self, gray):
        import torch
        h, w = gray.shape[:2]
        g = cv2.resize(gray, (self.img, self.img), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(g).float()[None, None].to(self.dev)
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            logits = self.model(x)
        probs = torch.softmax(logits.float(), 1)
        probs = torch.nn.functional.interpolate(probs, size=(h, w), mode='bilinear', align_corners=False)[0]
        return probs.cpu().numpy()  # (1+nc, h, w), 0 = 배경


def link(src, dst):
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        import shutil
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('old'); ap.add_argument('--out', required=True)
    ap.add_argument('--pt', required=True); ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--unet', required=True); ap.add_argument('--device', default='0')
    ap.add_argument('--conf', type=float, default=0.1); ap.add_argument('--iou', type=float, default=0.3); ap.add_argument('--cover', type=float, default=0.5)
    ap.add_argument('--min-area', type=float, default=0.0); ap.add_argument('--w-thresh', type=float, default=0.1)
    ap.add_argument('--elong', type=float, default=3); ap.add_argument('--thick', type=float, default=18); ap.add_argument('--big', type=float, default=60)
    ap.add_argument('--fg', type=float, default=0.3, help='UNet 전경 비율 하한')
    ap.add_argument('--empty-keep', type=float, default=1.0); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    old = os.path.abspath(a.old); out = os.path.abspath(a.out)
    items = []
    for split in ('train', 'val'):
        d = os.path.join(old, 'images', split)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith('.png'):
                s = f[:-4]
                items.append((s, os.path.join(d, f), os.path.join(old, 'labels', split, s + '.txt')))
    if a.limit:
        items = items[:a.limit]
    os.makedirs(os.path.join(out, 'images'), exist_ok=True); os.makedirs(os.path.join(out, 'labels'), exist_ok=True)

    from eval_defects import PtDetector
    det = PtDetector(a.pt, a.imgsz, a.conf, a.device)
    unet = UnetProbs(a.unet, a.device)
    print(f'{old}: 패치 {len(items)}, YOLO {a.pt} (imgsz {a.imgsz}), UNet {a.unet}', flush=True)

    man, changes = [], []
    n_src = {'yolo': 0, 'rule': 0, 'unet': 0, 'rule5': 0, 'none': 0, 'delete:small': 0, 'delete:outside': 0}
    n_cls = {n: 0 for n in NAMES}
    n_empty_all = n_empty_kept = n_excl = n_lab = 0
    t0 = time.time()
    for k, (stem, ip, lp) in enumerate(items):
        lines = [ln for ln in open(lp).read().splitlines() if ln.strip()] if os.path.exists(lp) else []
        if not lines:
            n_empty_all += 1
            h = int(hashlib.md5(stem.encode()).hexdigest()[:8], 16) / 0xffffffff
            if h < a.empty_keep:
                n_empty_kept += 1
                link(ip, os.path.join(out, 'images', stem + '.png')); open(os.path.join(out, 'labels', stem + '.txt'), 'w').close()
                man.append(dict(stem=stem, n_inst=0, classes='', sources='', excluded=0))
            continue
        gray = cv2.imread(ip, cv2.IMREAD_GRAYSCALE); H, W = gray.shape[:2]
        wmap = pattern_weight(gray)[3]
        preds = det(gray)                      # [(cls, conf, mask)]
        probs = None
        new_lines, srcs, excluded = [], [], False
        for li, ln in enumerate(lines):
            p = ln.split()
            if len(p) < 7:
                continue
            pts = np.array(p[1:], np.float32).reshape(-1, 2) * [W, H]
            m = metrics(pts)
            mask = np.zeros((H, W), np.uint8); cv2.fillPoly(mask, [pts.astype(np.int32)], 1); mb = mask > 0
            rec = dict(patch=stem, inst=li, **{q: round(v, 2) for q, v in m.items()})
            if m['area'] < a.min_area:
                rec.update(new='', source='delete:small'); changes.append(rec); n_src['delete:small'] += 1; continue
            rec['w_max'] = round(float(wmap[mb].max()), 3) if mb.any() else 0.0
            if rec['w_max'] < a.w_thresh:
                rec.update(new='', source='delete:outside'); changes.append(rec); n_src['delete:outside'] += 1; continue
            # ① YOLO 매칭
            best, bi, bc = 0.0, -1, 0.0
            ga = float(mb.sum())
            for c, sc, pm in preds:
                inter = float(np.logical_and(mb, pm).sum())
                if inter == 0:
                    continue
                iou = inter / (ga + float(pm.sum()) - inter); cov = inter / ga
                if iou > best or (bi < 0 and cov >= a.cover):
                    best, bi, bc = max(iou, best), c, cov
            cls, src = None, None
            if bi >= 0 and (best >= a.iou or bc >= a.cover):
                cls, src = int(bi), 'yolo'
            elif m['elong'] >= a.elong:
                cls, src = (2 if m['thick'] <= a.thick else 3), 'rule'
            else:
                if probs is None:
                    probs = unet(gray)
                pr = probs[:, mb]                     # (1+nc, n)
                lab = pr.argmax(0)
                fg = lab > 0
                rec['fg'] = round(float(fg.mean()), 3)
                if fg.mean() >= a.fg:
                    cnt = np.bincount(lab[fg] - 1, minlength=len(NAMES))
                    cls, src = int(cnt.argmax()), 'unet'
                    if cls == 0 and m['maxside'] > a.big:
                        cls = 3
                elif m['maxside'] <= a.big:
                    cls, src = 0, 'rule5'
            if cls is None:
                rec.update(new='', source='none'); changes.append(rec); n_src['none'] += 1; excluded = True; continue
            rec.update(new=NAMES[cls], source=src, iou=round(best, 3)); changes.append(rec); n_src[src] += 1
            new_lines.append(poly_to_line(cls, pts, W, H)); srcs.append(src)
            n_cls[NAMES[cls]] += 1
        if excluded:
            n_excl += 1
            man.append(dict(stem=stem, n_inst=len(new_lines), classes=' '.join(sorted({l.split()[0] for l in new_lines})), sources=' '.join(srcs), excluded=1))
            continue
        link(ip, os.path.join(out, 'images', stem + '.png'))
        with open(os.path.join(out, 'labels', stem + '.txt'), 'w') as f:
            f.write('\n'.join(new_lines) + ('\n' if new_lines else ''))
        n_lab += int(bool(new_lines))
        man.append(dict(stem=stem, n_inst=len(new_lines), classes=' '.join(sorted({NAMES[int(l.split()[0])] for l in new_lines})), sources=' '.join(srcs), excluded=0))
        if (k + 1) % 2000 == 0:
            print(f'  {k + 1}/{len(items)}  {time.time() - t0:.0f}s  src {n_src}  cls {n_cls}', flush=True)

    with open(os.path.join(out, 'manifest.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['stem', 'n_inst', 'classes', 'sources', 'excluded']); w.writeheader(); w.writerows(man)
    with open(os.path.join(out, 'changes.csv'), 'w', newline='') as f:
        keys = ['patch', 'inst', 'area', 'maxside', 'thick', 'elong', 'w_max', 'iou', 'fg', 'new', 'source']
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore'); w.writeheader(); w.writerows(changes)
    with open(os.path.join(out, 'dataset.yaml'), 'w') as f:
        yaml.safe_dump({'path': out, 'train': 'images', 'val': 'images', 'names': dict(enumerate(NAMES)),
                        'source': old, 'pseudo_label': {'yolo': a.pt, 'imgsz': a.imgsz, 'unet': a.unet, 'conf': a.conf, 'iou': a.iou, 'cover': a.cover,
                                                        'min_area': a.min_area, 'w_thresh': a.w_thresh, 'elong': a.elong, 'thick': a.thick, 'big': a.big, 'fg': a.fg,
                                                        'empty_keep': a.empty_keep}}, f, allow_unicode=True, sort_keys=False)
    n_img = len([m for m in man if not m['excluded']])
    print(f'완료 {time.time() - t0:.0f}s: 넣은 패치 {n_img} (라벨 있음 {n_lab}, 빈 {n_empty_kept}/{n_empty_all}), 뺀 패치(none) {n_excl}')
    print(f'인스턴스 출처 {n_src}'); print(f'종류 {n_cls}')
    print('out:', out)


if __name__ == '__main__':
    main()
