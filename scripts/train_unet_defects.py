#!/usr/bin/env python3
"""DefectUNet(FringeNormalize v5 → DINOv3-ConvNeXt-T UNet) 결함 4범주 학습 (2026-10-22).

  CUDA_DEVICE_ORDER=PCI_BUS_ID python scripts/train_unet_defects.py DATA.yaml --name cat4_unet_448_fn_20261022 --img 448 --batch 16 --device 0

- 입력: 896 원본 패치를 --img 로 축소(INTER_AREA), 전처리는 모델 안(FringeNormalize). 라벨은 배경 0 + 클래스 k → k+1 (qtseg.common.PatchSegDataset 재사용).
  라벨 축소는 기본 `--label-down max`(블록에 전경이 있으면 전경; 2026-10-23) — 옛 nearest 는 1~2px 선을 지워 scratch GT 가 부분 소실됐다.
- 손실 CE(`--class-weights auto`: 전경 픽셀 빈도 중앙값 대비 역빈도 제곱근, 0.5~--cw-max, 배경 1) + 배치 Dice + Skeleton Recall(`--skel`, 기본 1.0;
  GT 골격 픽셀에서의 soft 재현율, 가는 선 연결성) = qtseg.common.SegLoss. AdamW + cosine(워밍업), bf16 autocast.
  증강은 PatchSegDataset(albumentations: 반전·90° 회전·affine·밝기/대비·노이즈·블러).
- `--empty-weight 0.3`: 라벨 없는 패치(약 63%)를 덜 뽑아 전경 신호를 늘린다 (train_qtseg 의 경험).
- 매 epoch 고정 검수셋(val)에서 클래스별 픽셀 IoU·Dice, 전경 평균 IoU(mIoU), 패치 결함 유무 정확도 → mIoU 최고를 best.pt 로.
- 결과: RUNS/<name>/{best.pt,last.pt,log.csv,train.log}. best.pt 는 DefectUNet state_dict (+names) → ONNX 는 scripts/defect_models.py --export-unet --weights.
"""
import argparse
import csv
import datetime as dt
import math
import os
import sys
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
from defect_models import DefectUNet  # noqa: E402
from qtseg.common import PatchSegDataset, SegLoss  # noqa: E402
from mask_reviewer import maskops  # noqa: E402


def compute_class_weights(items, nc, cw_max=4.0, power=0.5):
    """학습 라벨의 클래스별 픽셀(폴리곤 면적, 정규화 좌표) 빈도 → CE 가중. 전경 클래스는 (중앙값 빈도/빈도)^power 를 [0.5, cw_max] 로 자르고 배경은 1."""
    import cv2
    area = np.zeros(nc)
    for _, lp, _ in items:
        if not os.path.exists(lp):
            continue
        with open(lp, encoding='utf-8') as f:
            for line in f:
                p = maskops.parse_yolo_line(line, 1000, 1000)
                if p:
                    area[int(p[0]) + 1] += cv2.contourArea(np.asarray(p[1], np.float32))
    fg = area[1:]
    med = np.median(fg[fg > 0]) if (fg > 0).any() else 1.0
    w = np.ones(nc)
    w[1:] = np.clip((med / np.maximum(fg, 1e-9)) ** power, 0.5, cw_max)
    return w, fg / max(1.0, fg.sum())


def load_data_yaml(path):
    d = yaml.safe_load(open(path, encoding='utf-8'))
    root = d.get('path', '')
    def dirs(v):
        v = v if isinstance(v, list) else [v]
        out = []
        for p in v:
            p = p if os.path.isabs(p) else os.path.join(root, p)
            out.append(os.path.dirname(p.rstrip('/')) if os.path.basename(p.rstrip('/')) == 'images' else p)
        return out
    names = d['names']
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    return dirs(d['train']), dirs(d['val']), names


def to_raw255(x):
    """PatchSegDataset 의 입력([-1,1], 3채널 복제) → 0~255 1채널 (FringeNormalize 입력)."""
    return ((x[:, :1] + 1.0) * 127.5)


@torch.no_grad()
def validate(model, loader, nc, device, amp):
    model.eval()
    inter = np.zeros(nc); union = np.zeros(nc); tp = np.zeros(nc); gt = np.zeros(nc); pr = np.zeros(nc); ok = n = 0
    for batch in loader:
        x, y = to_raw255(batch[0]).to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=amp):
            logits = model(x)
        pred = logits.argmax(1)
        for c in range(1, nc):
            p, g = pred == c, y == c
            i = (p & g).sum().item(); u = (p | g).sum().item()
            inter[c] += i; union[c] += u; tp[c] += i; gt[c] += g.sum().item(); pr[c] += p.sum().item()
        ok += ((y > 0).flatten(1).any(1) == (pred > 0).flatten(1).any(1)).sum().item(); n += x.shape[0]
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    dice = np.where(gt + pr > 0, 2 * tp / np.maximum(gt + pr, 1), np.nan)
    fg = [c for c in range(1, nc) if gt[c] > 0]
    return {'miou': float(np.nanmean(iou[fg])) if fg else 0.0, 'mdice': float(np.nanmean(dice[fg])) if fg else 0.0, 'patch_acc': ok / max(1, n), 'iou': iou, 'dice': dice}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data')
    ap.add_argument('--runs', default=os.path.expanduser('~/jhw/data/SL_defects/runs'))
    ap.add_argument('--name', default='unet_' + dt.datetime.now().strftime('%Y%m%d_%H%M'))
    ap.add_argument('--img', type=int, default=448)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--warmup', type=float, default=2.0)
    ap.add_argument('--patience', type=int, default=20)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--device', default='0')
    ap.add_argument('--pre-out', default='bgr')
    ap.add_argument('--empty-weight', type=float, default=0.3)
    ap.add_argument('--label-down', default='max', choices=['max', 'nearest'], help='896→img 라벨 축소: max(전경 보존, 기본) / nearest(옛 방식)')
    ap.add_argument('--class-weights', default='auto', help="CE 클래스 가중: auto(픽셀 역빈도 제곱근) / none / 쉼표 목록(배경 포함 nc개)")
    ap.add_argument('--cw-max', type=float, default=4.0)
    ap.add_argument('--skel', type=float, default=1.0, help='Skeleton Recall 손실 가중 (0 이면 끔)')
    ap.add_argument('--skel-dilate', type=int, default=1, help='GT 골격 두께 (3×3 dilate 반복)')
    ap.add_argument('--no-amp', action='store_true')
    ap.add_argument('--limit', type=int, default=0, help='train/val 앞 N 장만 (연기 테스트)')
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()

    out = os.path.join(a.runs, a.name); os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, 'train.log'), 'a')
    def say(*s):
        msg = ' '.join(str(v) for v in s); print(msg, flush=True); log.write(msg + '\n'); log.flush()
    device = torch.device(f'cuda:{a.device}' if a.device != 'cpu' else 'cpu'); amp = not a.no_amp and device.type == 'cuda'
    tr_dirs, va_dirs, names = load_data_yaml(a.data); nc = len(names) + 1
    use_skel = a.skel > 0
    tr = PatchSegDataset(tr_dirs, img_size=a.img, augment=True, limit=a.limit, label_down=a.label_down, num_classes=nc, skeleton=use_skel, skel_dilate=a.skel_dilate)
    va = PatchSegDataset(va_dirs, img_size=a.img, augment=False, limit=a.limit, label_down=a.label_down, num_classes=nc)
    say(f'train {len(tr)} / val {len(va)} 패치, 클래스 {nc}(배경 포함) {names}, img {a.img}, batch {a.batch}, device {device}, amp {amp}, pre_out {a.pre_out}, label_down {a.label_down}')
    cw = None
    if a.class_weights == 'auto':
        w, freq = compute_class_weights(tr.items, nc, a.cw_max)
        say('클래스 픽셀 비율(전경 내) ' + ' '.join(f'{n}:{f:.3f}' for n, f in zip(names, freq)) + ' → CE 가중 bg:1 ' + ' '.join(f'{n}:{v:.2f}' for n, v in zip(names, w[1:])))
        cw = torch.tensor(w, dtype=torch.float32, device=device)
    elif a.class_weights != 'none':
        w = [float(v) for v in a.class_weights.split(',')]
        assert len(w) == nc, f'--class-weights 는 배경 포함 {nc}개'
        cw = torch.tensor(w, dtype=torch.float32, device=device); say(f'CE 가중 {w}')
    say(f'손실: CE + Dice + Skeleton Recall×{a.skel}' if use_skel else '손실: CE + Dice')
    sampler = None
    if a.empty_weight != 1.0:
        w = [a.empty_weight if (not os.path.exists(lp) or os.path.getsize(lp) == 0) else 1.0 for _, lp, _ in tr.items]
        sampler = WeightedRandomSampler(w, num_samples=len(w), replacement=True)
    tl = DataLoader(tr, a.batch, shuffle=sampler is None, sampler=sampler, num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=a.workers > 0)
    vl = DataLoader(va, a.batch, shuffle=False, num_workers=a.workers, pin_memory=True)
    model = DefectUNet(nc=len(names), pre_out=a.pre_out, pretrained=True).to(device)
    crit = SegLoss(nc, class_weights=cw, skel_weight=a.skel)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd)
    steps = len(tl); total = a.epochs * steps; warm = int(a.warmup * steps)
    lr_at = lambda st: a.lr * (st + 1) / warm if st < warm else a.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (st - warm) / max(1, total - warm))))  # noqa: E731
    start, best, bad, step = 0, -1.0, 0, 0
    if a.resume and os.path.exists(os.path.join(out, 'last.pt')):
        ck = torch.load(os.path.join(out, 'last.pt'), map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); start, best, step = ck['epoch'] + 1, ck.get('best', -1.0), ck.get('step', 0); say(f'resume epoch {start}')
    csvp = os.path.join(out, 'log.csv')
    if not os.path.exists(csvp):
        with open(csvp, 'w', newline='') as f:
            csv.writer(f).writerow(['epoch', 'time', 'loss', 'ce', 'dice', 'skel', 'lr', 'val_miou', 'val_mdice', 'val_patch_acc'] + [f'iou_{n}' for n in names])
    for ep in range(start, a.epochs):
        model.train(); t0 = time.time(); tot = 0.0; nb = 0; parts = np.zeros(3)
        for i, batch in enumerate(tl):
            for g in opt.param_groups: g['lr'] = lr_at(step)
            x, y = to_raw255(batch[0]).to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
            sk = batch[2].to(device, non_blocking=True) if use_skel else None
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=amp):
                logits = model(x)
                loss, ce, dice, skl = crit(logits.float(), y, sk)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tot += loss.item(); nb += 1; step += 1; parts += (ce.item(), dice.item(), skl.item())
            if i % 200 == 0:
                say(f'  ep {ep} {i}/{steps} loss {tot / nb:.4f} (ce {parts[0] / nb:.3f} dice {parts[1] / nb:.3f} skel {parts[2] / nb:.3f}) lr {lr_at(step):.2e} {time.time() - t0:.0f}s')
        v = validate(model, vl, nc, device, amp)
        say(f'epoch {ep} loss {tot / max(1, nb):.4f} val mIoU {v["miou"]:.4f} mDice {v["mdice"]:.4f} patch_acc {v["patch_acc"]:.4f} ' + ' '.join(f'{n}:{v["iou"][k + 1]:.3f}' for k, n in enumerate(names)) + f' ({time.time() - t0:.0f}s)')
        with open(csvp, 'a', newline='') as f:
            csv.writer(f).writerow([ep, round(time.time() - t0), round(tot / max(1, nb), 5)] + [round(v / max(1, nb), 5) for v in parts] + [f'{lr_at(step):.2e}', round(v['miou'], 5), round(v['mdice'], 5), round(v['patch_acc'], 5)] + [round(float(v['iou'][k + 1]), 4) for k in range(len(names))])
        loss_cfg = {'class_weights': None if cw is None else [round(float(x), 3) for x in cw.tolist()], 'skel': a.skel, 'skel_dilate': a.skel_dilate, 'label_down': a.label_down}
        ck = {'model': model.state_dict(), 'opt': opt.state_dict(), 'epoch': ep, 'step': step, 'best': max(best, v['miou']), 'names': names, 'img': a.img, 'pre_out': a.pre_out, 'loss': loss_cfg, 'val': {k: v[k] for k in ('miou', 'mdice', 'patch_acc')}}
        torch.save(ck, os.path.join(out, 'last.pt'))
        if v['miou'] > best:
            best, bad = v['miou'], 0; torch.save({'model': model.state_dict(), 'names': names, 'img': a.img, 'pre_out': a.pre_out, 'loss': loss_cfg, 'epoch': ep, 'val': ck['val']}, os.path.join(out, 'best.pt')); say(f'  best mIoU {best:.4f} → best.pt')
        else:
            bad += 1
            if bad >= a.patience:
                say(f'patience {a.patience} 도달, 중단'); break
    say(f'끝. best mIoU {best:.4f}')


if __name__ == '__main__':
    main()
