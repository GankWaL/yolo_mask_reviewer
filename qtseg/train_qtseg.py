#!/usr/bin/env python3
"""QTSeg 결함 분할 학습 (PyTorch, 2026-10-19). 데이터는 YOLO 학습 yaml 과 같은 것을 쓴다 (train/val = images 폴더, names).

  CUDA_DEVICE_ORDER=PCI_BUS_ID python qtseg/train_qtseg.py ~/jhw/data/SL_defects/defects_patch896.yaml \\
      --name qtseg_896_20261019 --img 896 --batch 8 --epochs 100 --device 0

- 입력 896(축소 없음), 배경+클래스 수 채널 softmax, 손실 CE + 배치 Dice, AdamW + cosine(워밍업 1 epoch), bf16 autocast.
- 증강: 상하좌우 반전·90° 회전·작은 affine·밝기/대비·노이즈·블러 (albumentations).
- `--empty-weight 0.3` 이면 빈 패치를 덜 뽑아(가중 샘플링) 전경 신호를 늘린다. 2026-10-20 v1(lr 5e-4, 빈 패치 그대로)은 3 epoch 뒤 loss 가 멈추고
  val 이 흔들려(best mIoU 0.12) v2 는 lr 1e-4·warmup 2·empty-weight 0.3 으로 다시 돌림.
- 매 epoch 고정 검수셋(val)으로 클래스별 픽셀 IoU·Dice, 전경 평균 IoU(mIoU), 패치 결함 유무 정확도를 재고 mIoU 최고를 best.pt 로 저장.
- 결과: RUNS/<name>/{best.pt,last.pt,results.csv,train.log}. 평가·비교는 scripts/eval_defects.py 에 `이름=qtseg:RUNS/<name>/best.pt`.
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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from qtseg.common import PatchSegDataset, SegLoss, build_model, save_checkpoint  # noqa: E402


def load_data_yaml(path):
    with open(os.path.expanduser(path), encoding='utf-8') as f:
        y = yaml.safe_load(f)
    root = y.get('path', '')
    def paths(v):
        v = v if isinstance(v, list) else [v]
        return [p if os.path.isabs(p) else os.path.join(root, p) for p in v]
    names = y['names']
    names = {int(k): str(v) for k, v in (names.items() if isinstance(names, dict) else enumerate(names))}
    return paths(y['train']), paths(y['val']), names


@torch.no_grad()
def validate(model, loader, nc, device, amp):
    model.eval()
    inter = np.zeros(nc); union = np.zeros(nc); tp_px = np.zeros(nc); gt_px = np.zeros(nc); pr_px = np.zeros(nc)
    patch_ok = n = 0
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=amp):
            logits = model(x)[0]
        pred = logits.argmax(1)
        for c in range(1, nc):
            p, g = pred == c, y == c
            i = (p & g).sum().item(); u = (p | g).sum().item()
            inter[c] += i; union[c] += u; tp_px[c] += i; gt_px[c] += g.sum().item(); pr_px[c] += p.sum().item()
        has_gt = (y > 0).flatten(1).any(1); has_pr = (pred > 0).flatten(1).any(1)
        patch_ok += (has_gt == has_pr).sum().item(); n += x.shape[0]
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    dice = np.where(gt_px + pr_px > 0, 2 * tp_px / np.maximum(gt_px + pr_px, 1), np.nan)
    fg = [c for c in range(1, nc) if gt_px[c] > 0]
    return {'miou': float(np.nanmean(iou[fg])) if fg else 0.0, 'mdice': float(np.nanmean(dice[fg])) if fg else 0.0,
            'patch_acc': patch_ok / max(1, n), 'iou': iou, 'dice': dice}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data')
    ap.add_argument('--runs', default=os.path.expanduser('~/jhw/data/SL_defects/runs'))
    ap.add_argument('--name', default='qtseg_' + dt.datetime.now().strftime('%Y%m%d_%H%M'))
    ap.add_argument('--img', type=int, default=896)
    ap.add_argument('--n-channel', type=int, default=16, help='인코더 폭 (16 = fpn-nano)')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--warmup', type=float, default=1.0, help='워밍업 epoch 수')
    ap.add_argument('--patience', type=int, default=20)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--device', default='0')
    ap.add_argument('--no-amp', action='store_true')
    ap.add_argument('--no-pretrained', action='store_true', help='fpn-nano 사전학습 인코더를 쓰지 않음')
    ap.add_argument('--limit', type=int, default=0, help='train/val 앞 N 장만 (연기 테스트)')
    ap.add_argument('--empty-weight', type=float, default=1.0, help='라벨 없는 패치의 샘플링 가중치 (1 = 그대로, 0.3 = 빈 패치를 덜 뽑음; 59%% 가 빈 패치라 전경 신호를 늘림)')
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()

    device = f'cuda:{a.device}' if a.device != 'cpu' else 'cpu'
    amp = not a.no_amp and device != 'cpu'
    train_dirs, val_dirs, names = load_data_yaml(a.data)
    nc = max(names) + 2                                   # 배경 + (최대 id + 1)
    out = os.path.join(a.runs, a.name)
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, 'train.log'), 'a', encoding='utf-8')
    def say(*s):
        msg = ' '.join(str(x) for x in s)
        print(msg, flush=True); log.write(msg + '\n'); log.flush()

    tr = PatchSegDataset(train_dirs, a.img, augment=True, limit=a.limit)
    va = PatchSegDataset(val_dirs, a.img, augment=False, limit=a.limit)
    say(f'train {len(tr)} / val {len(va)} 패치, 클래스 {nc}(배경 포함) {names}, img {a.img}, batch {a.batch}, device {device}, amp {amp}')
    sampler = None
    if a.empty_weight != 1.0:
        has = [os.path.getsize(l) > 0 if os.path.exists(l) else False for _, l, _ in tr.items]
        w = [1.0 if h else a.empty_weight for h in has]
        sampler = WeightedRandomSampler(w, num_samples=len(tr), replacement=True)
        say(f'빈 패치 {len(has) - sum(has)} 장 가중치 {a.empty_weight} (에폭당 샘플 수는 그대로 {len(tr)})')
    tl = DataLoader(tr, a.batch, shuffle=sampler is None, sampler=sampler, num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=a.workers > 0)
    vl = DataLoader(va, max(1, a.batch), shuffle=False, num_workers=a.workers, pin_memory=True)

    model = build_model(nc, a.img, a.n_channel, encoder_pretrained='' if a.no_pretrained else 'auto').to(device)
    say(f'params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M')
    crit = SegLoss(nc).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_per_epoch = len(tl)
    total = a.epochs * steps_per_epoch
    warm = int(a.warmup * steps_per_epoch)
    def lr_at(step):
        if step < warm:
            return a.lr * (step + 1) / warm
        t = (step - warm) / max(1, total - warm)
        return a.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t)))

    start_epoch, best, bad, step = 0, -1.0, 0, 0
    if a.resume and os.path.exists(os.path.join(out, 'last.pt')):
        ck = torch.load(os.path.join(out, 'last.pt'), map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
        start_epoch, best, bad = ck['epoch'], ck['best'], ck['bad']; step = start_epoch * steps_per_epoch
        say(f'resume epoch {start_epoch}, best {best:.4f}')

    rpath = os.path.join(out, 'results.csv')
    if not os.path.exists(rpath) or not a.resume:
        with open(rpath, 'w', newline='') as f:
            csv.writer(f).writerow(['epoch', 'time', 'loss', 'ce', 'dice', 'lr', 'val_miou', 'val_mdice', 'val_patch_acc']
                                   + [f'iou_{names.get(c - 1, c)}' for c in range(1, nc)])
    for epoch in range(start_epoch, a.epochs):
        model.train(); t0 = time.time(); ls = ces = ds = 0.0
        for i, (x, y, _) in enumerate(tl):
            for g in opt.param_groups:
                g['lr'] = lr_at(step)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=amp):
                logits = model(x)[0]
            loss, ce, dice, *_ = crit(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); step += 1
            ls += loss.item(); ces += ce.item(); ds += dice.item()
            if (i + 1) % 200 == 0:
                say(f'  ep {epoch + 1} {i + 1}/{steps_per_epoch} loss {ls / (i + 1):.4f} (ce {ces / (i + 1):.4f} dice {ds / (i + 1):.4f}) lr {lr_at(step):.2e} {time.time() - t0:.0f}s')
        n = max(1, len(tl))
        v = validate(model, vl, nc, device, amp)
        row = [epoch + 1, round(time.time() - t0), ls / n, ces / n, ds / n, lr_at(step), v['miou'], v['mdice'], v['patch_acc']] + [v['iou'][c] for c in range(1, nc)]
        with open(rpath, 'a', newline='') as f:
            csv.writer(f).writerow([f'{x:.5f}' if isinstance(x, float) else x for x in row])
        say(f'epoch {epoch + 1}/{a.epochs} loss {ls / n:.4f} | val mIoU {v["miou"]:.4f} mDice {v["mdice"]:.4f} patch_acc {v["patch_acc"]:.4f} | '
            + ' '.join(f'{names.get(c - 1, c)} {v["iou"][c]:.3f}' for c in range(1, nc) if not np.isnan(v['iou'][c])) + f' | {time.time() - t0:.0f}s')
        improved = v['miou'] > best
        if improved:
            best, bad = v['miou'], 0
            save_checkpoint(os.path.join(out, 'best.pt'), model, names, {'epoch': epoch + 1, 'val': {k: v[k] for k in ('miou', 'mdice', 'patch_acc')}})
        else:
            bad += 1
        save_checkpoint(os.path.join(out, 'last.pt'), model, names, {'epoch': epoch + 1, 'opt': opt.state_dict(), 'best': best, 'bad': bad})
        if bad >= a.patience:
            say(f'patience {a.patience} 초과 — 중단 (best mIoU {best:.4f})')
            break
    say(f'done: best val mIoU {best:.4f} → {out}/best.pt')


if __name__ == '__main__':
    main()
