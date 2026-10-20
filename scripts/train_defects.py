#!/usr/bin/env python3
"""결함(패치) YOLO-seg 학습 — rov 결함 검출기 입력(896 패치 → 448)과 같은 imgsz 448 로 학습한다 (2026-10-19).

  CUDA_DEVICE_ORDER=PCI_BUS_ID python scripts/train_defects.py DATA.yaml --base yolo26x-seg.pt --name defects_x --device 0

강건성 증강(hsv·회전 10°·이동 0.15·스케일 0.7·copy_paste 0.1·bgr 0.05 + albumentations)은 공통 규칙대로 기본이고 모자이크는 끈다.
결함은 좌우·상하 방향이 의미 없으므로 fliplr·flipud 0.5 (제품코드 학습과 다른 점).
결과: RUNS/<name>/weights/best.pt
2026-10-20: imgsz 896·batch 8 의 m/x 는 AMP 에서 seg loss 가 NaN 으로 발산했다(s batch 16 은 정상) → `--no-amp` 로 fp32 학습.
"""
import argparse
import datetime as dt
import os


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data')
    ap.add_argument('--base', default='yolo26s-seg.pt')
    ap.add_argument('--runs', default=os.path.expanduser('~/jhw/data/SL_defects/runs'))
    ap.add_argument('--name', default='defects_' + dt.datetime.now().strftime('%Y%m%d_%H%M'))
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--imgsz', type=int, default=448)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr0', type=float, default=0.001)
    ap.add_argument('--optimizer', default='AdamW')
    ap.add_argument('--device', default='0')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--patience', type=int, default=20)
    ap.add_argument('--no-amp', action='store_true', help='AMP(fp16) 끔 — 896 입력·작은 batch 에서 seg loss 가 NaN 으로 발산할 때')
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()

    from ultralytics import YOLO
    if a.resume:
        YOLO(os.path.join(a.runs, a.name, 'weights', 'last.pt')).train(resume=True)
        return
    YOLO(a.base).train(
        data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device, workers=a.workers,
        project=a.runs, name=a.name, exist_ok=False,
        optimizer=a.optimizer, lr0=a.lr0, cos_lr=True, warmup_epochs=1.0, warmup_bias_lr=0.0, patience=a.patience,
        mosaic=0.0, close_mosaic=0,   # 모자이크 끔 (공통 규칙)
        fliplr=0.5, flipud=0.5,       # 결함은 방향이 없다
        hsv_h=0.03, hsv_s=0.8, hsv_v=0.6, degrees=10.0, translate=0.15, scale=0.7, copy_paste=0.1, bgr=0.05,
        amp=not a.no_amp,
        plots=True, verbose=True,
    )


if __name__ == '__main__':
    main()
