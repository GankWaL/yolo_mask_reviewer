#!/usr/bin/env python3
"""결함(패치) YOLO-seg 학습 — rov 결함 검출기 입력(896 패치 → 448)과 같은 imgsz 448 로 학습한다 (2026-10-19).

  CUDA_DEVICE_ORDER=PCI_BUS_ID python scripts/train_defects.py DATA.yaml --base yolo26x-seg.pt --name defects_x --device 0

강건성 증강(hsv·회전 10°·이동 0.15·스케일 0.7·copy_paste 0.1·bgr 0.05 + albumentations)은 공통 규칙대로 기본이고 모자이크는 끈다.
결함은 좌우·상하 방향이 의미 없으므로 fliplr·flipud 0.5 (제품코드 학습과 다른 점).
결과: RUNS/<name>/weights/best.pt
2026-10-20: imgsz 896·batch 8 의 m/x 는 AMP 에서 seg loss 가 NaN 으로 발산했다(s batch 16 은 정상) → `--no-amp` 로 fp32 학습.
2026-10-23: 손실 변형 — `--dice W` 인스턴스 마스크 BCE 에 Dice 를 섞음(scripts/defect_losses.py), `--cls-pw P` cls BCE 클래스 가중(ultralytics cls_pw,
역빈도^P 평균 1 정규화; 0.5 → spot 0.49 · waterstain 0.60 · scratch 1.37 · streak 1.54), `--mask-ratio 2` GT 마스크 1/2 해상도(기본 4).
2026-11-12: `--cls-loss {bce,focal,ce}` cls(신뢰도) 손실 교체 (scripts/defect_losses.py) — focal = BCE×|t−σ|^γ(`--focal-gamma`), ce = 배경 클래스를 덧붙인 softmax CE.
전처리 층: `--pre` 없이 = raw(층 없음). `--pre --pre-layer fn|fn2|zn` — fn = FringeNormalize(v5, 기본), fn2 = 회전을 고친 판(FringeNormalize2),
zn = z 정규화만(ZNormalize). 층 yaml·이식 가중치는 RUNS/<name>/yolo26<size>-seg-<층>.yaml, -<층>-init.pt.
`--seed N`(기본 0) 은 ultralytics train 의 seed (deterministic 은 ultralytics 기본 True). --pre 면 init.pt 의 새 헤드 초기값도 이 seed 로 고정한다.
2026-12-16: 증류 `--distill 교사` — 교사.pt(같은 구조의 YOLO, 예: 같은 데이터로 학습한 yolo26m-seg)면 ultralytics 내장 증류(넥 P3·P4·P5 특징,
교사 점수 가중 L2), `timm:<모델>`(예: timm:convnext_tiny.dinov3_lvd1689m)이면 파운데이션 교사 특징 증류(scripts/defect_distill.py, 코사인).
`--dis W` 증류 손실 가중 (기본: YOLO 교사 6 = ultralytics 기본값, timm 교사 2). 학생 구조·저장 가중치는 그대로다.
2026-12-29: 학습 중 val 의 마스크 채점을 입력 해상도로 (`--val-mask native`, 기본; scripts/defect_val.py). 예전 방식(1/4 해상도)은 `--val-mask proto`.
--class-weights: 결함 단위 클래스 가중 (scripts/defect_losses.py) — 드문 클래스 결함의 cls·box·마스크 손실을 모두 키우고 배경 항은 그대로 둔다.
`auto`(역빈도 제곱근) / `auto:P`(역빈도^P) / `streak=2,scratch=1.5`(안 적은 클래스는 1). 켜면 cls_pw 는 0 으로 끈다 (이중 가중 방지).
--balance-aug [P]: 클래스 균형 증강 (scripts/defect_balance.py) — 드문 클래스 타일 반복 + 확률 P(기본 0.2)로 드문 결함을 다른 타일에 합성.
같이 켜면 --class-weights auto 는 증강 뒤 기대 인스턴스 수로 계산한다 (이중으로 키우지 않게).
작은 spot 이 1/4 해상도에서 뭉개져 (M) 지표와 best.pt 선택이 왜곡됐다. 옛 run 의 (M) 지표와는 비교하지 않는다.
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
    ap.add_argument('--pre', action='store_true', help='FringeNormalize(v5) 전처리 층을 0번 층으로 넣은 모델로 학습 (scripts/defect_models.py; 학습 입력은 원본 패치)')
    ap.add_argument('--pre-layer', choices=('fn', 'fn2', 'zn'), default=None,
                    help='--pre 일 때 층 종류: fn(FringeNormalize v5, 기본) / fn2(회전을 고친 판) / zn(z 정규화만)')
    ap.add_argument('--pre-out', default=None, help="--pre 일 때 전처리 출력: fn·fn2 는 bgr(기본, top-hat/z/black-hat 3채널)·gray·rgb, zn 은 z3 만")
    ap.add_argument('--pre-size', default='s', help='--pre 일 때 yolo26 크기 (s/m/x)')
    ap.add_argument('--dice', type=float, default=0.0, help='인스턴스 마스크 손실에 섞는 Dice 가중 (0 = ultralytics 원본 BCE 만)')
    ap.add_argument('--cls-loss', default='bce', choices=('bce', 'focal', 'ce'),
                    help='cls(신뢰도) 손실: bce(원본) / focal(BCE×|t−σ|^γ) / ce(배경 클래스를 덧붙인 softmax CE)')
    ap.add_argument('--focal-gamma', type=float, default=1.5, help='--cls-loss focal 의 γ')
    ap.add_argument('--cls-pw', type=float, default=0.0, help='cls BCE 클래스 가중 지수 (ultralytics cls_pw; 0 = 없음, 0.5 = 역빈도 제곱근)')
    ap.add_argument('--class-weights', default=None,
                    help='결함 단위 클래스 손실 가중 (cls·box·마스크): auto / auto:P / 이름=값,… — 켜면 --cls-pw 는 0 으로 (기본 끔)')
    ap.add_argument('--balance-aug', type=float, nargs='?', const=0.2, default=None, metavar='P',
                    help='클래스 균형 증강: 드문 클래스 타일 반복 + 확률 P 로 드문 결함 합성 (값 없이 쓰면 0.2, 기본 끔)')
    ap.add_argument('--mask-ratio', type=int, default=4, help='GT 마스크 축소 비율 (ultralytics mask_ratio; 2 면 896 입력에서 448² 마스크)')
    ap.add_argument('--fraction', type=float, default=1.0, help='학습 데이터 비율 (연기 테스트용)')
    ap.add_argument('--seed', type=int, default=0, help='ultralytics train seed')
    ap.add_argument('--distill', default=None, help='증류 교사: YOLO .pt (내장 증류) 또는 timm:<모델 이름> (파운데이션 특징 증류)')
    ap.add_argument('--dis', type=float, default=None, help='증류 손실 가중 (기본 YOLO 교사 6, timm 교사 2)')
    ap.add_argument('--val-mask', choices=('native', 'proto'), default=None,
                    help='학습 중 val 의 마스크 채점 해상도: native(입력 해상도, 기본) / proto(ultralytics 원본, 1/4). --resume 은 처음 방식을 따른다')
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    if not a.pre and (a.pre_layer or a.pre_out):
        ap.error('--pre-layer·--pre-out 은 --pre 와 함께 쓴다')
    if a.pre_out and a.pre_out not in (('z3',) if a.pre_layer == 'zn' else ('bgr', 'gray', 'rgb')):
        ap.error(f'--pre-out {a.pre_out}: zn 은 z3 만, fn·fn2 는 bgr·gray·rgb')
    cw = None
    if a.class_weights:
        import yaml as _y
        nm = _y.safe_load(open(a.data))['names']
        nm = list(nm.values()) if isinstance(nm, dict) else list(nm)
        try:
            if a.class_weights.split(':')[0] == 'auto':
                cw = float(a.class_weights.partition(':')[2] or 0.5)
            else:
                kv = {k.strip(): float(v) for k, v in (x.split('=') for x in a.class_weights.split(','))}
                if set(kv) - set(nm) or min(kv.values()) <= 0:
                    raise ValueError
                cw = [kv.get(n, 1.0) for n in nm]
        except ValueError:
            ap.error(f'--class-weights {a.class_weights}: auto, auto:P, 또는 이름=양수,… (이름은 {nm})')
        if a.cls_pw:
            print(f'--class-weights 를 켜서 cls_pw {a.cls_pw} 는 0 으로 끈다')
            a.cls_pw = 0.0

    from ultralytics import YOLO
    if a.pre:
        import sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import yaml as _yaml
        from defect_models import PRE_LAYERS, make_yolo_with_preprocess, register_ultralytics
        register_ultralytics()
        layer, tag, out_default = PRE_LAYERS[a.pre_layer or 'fn']
        nc = len(_yaml.safe_load(open(a.data))['names'])
        os.makedirs(os.path.join(a.runs, a.name), exist_ok=True)
        pre_yaml = os.path.join(a.runs, a.name, f'yolo26{a.pre_size}-seg-{tag}.yaml')
        pre_pt = os.path.join(a.runs, a.name, f'yolo26{a.pre_size}-seg-{tag}-init.pt')
        # 이식되지 않는 헤드(nc 다른 층)의 초기값이 init.pt 에 그대로 실린다 — ultralytics 의 seed 설정보다 먼저 만들므로 여기서 고정
        from ultralytics.utils.torch_utils import init_seeds
        init_seeds(a.seed)
        make_yolo_with_preprocess(pre_yaml, size=a.pre_size, nc=nc, pre_out=a.pre_out or out_default, pretrained=a.base, save_pt=pre_pt,
                                  layer=layer)
        a.base = pre_pt
    if a.dice > 0 or a.cls_loss != 'bce' or cw is not None:
        import sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from defect_losses import install_dice_seg_loss
        install_dice_seg_loss(a.dice, cls_loss=a.cls_loss, focal_gamma=a.focal_gamma)
        print(f'seg loss: BCE + Dice×{a.dice}, cls loss: {a.cls_loss}' + (f' γ={a.focal_gamma}' if a.cls_loss == 'focal' else ''))
    if a.balance_aug is not None:
        import sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from defect_balance import install_balance
        install_balance(a.balance_aug, seed=a.seed)
    kd = {}
    if a.distill:
        if a.distill.startswith('timm:'):
            import sys
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from defect_distill import install_foundation_distill
            install_foundation_distill()
            dis = 2.0 if a.dis is None else a.dis
        else:
            if not os.path.isfile(a.distill):
                ap.error(f'--distill 교사 파일 없음: {a.distill}')
            dis = 6.0 if a.dis is None else a.dis
        kd = dict(distill_model=a.distill, dis=dis)
        print(f'distill: teacher={a.distill} dis={dis}')
    # val 마스크 채점 해상도. 이어 갈 때는 처음 방식을 유지한다 (한 run 안에서 섞이면 best.pt 선택이 틀어진다; 기록이 없는 옛 run 은 proto)
    mark = os.path.join(a.runs, a.name, 'val_mask.txt')
    first = (open(mark).read().strip() if os.path.isfile(mark) else 'proto') if a.resume else 'native'
    val_mask = a.val_mask or first
    if val_mask == 'native':
        import sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from defect_val import install_native_mask_val
        install_native_mask_val()
    print(f'val mask: {val_mask}')

    def write_mark(trainer):
        (trainer.save_dir / 'val_mask.txt').write_text(val_mask + '\n')

    model = YOLO(os.path.join(a.runs, a.name, 'weights', 'last.pt') if a.resume else a.base)
    model.add_callback('on_pretrain_routine_end', write_mark)
    if cw is not None:
        def set_weights(trainer):
            from defect_losses import auto_class_weights, set_instance_weights
            n = getattr(trainer.train_loader.dataset, 'balance_counts', None)     # 균형 증강을 켰으면 증강 뒤 기대 수
            w = auto_class_weights(trainer.get_class_counts() if n is None else n, cw) if isinstance(cw, float) else cw
            set_instance_weights(w)
            print('class weights (결함 단위):', {n: round(float(x), 3) for n, x in zip(nm, w)})
        model.add_callback('on_train_start', set_weights)
    if a.resume:
        model.train(resume=True)
        return
    model.train(
        data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device, workers=a.workers,
        project=a.runs, name=a.name, exist_ok=a.pre,
        optimizer=a.optimizer, lr0=a.lr0, cos_lr=True, warmup_epochs=1.0, warmup_bias_lr=0.0, patience=a.patience,
        mosaic=0.0, close_mosaic=0,   # 모자이크 끔 (공통 규칙)
        fliplr=0.5, flipud=0.5,       # 결함은 방향이 없다
        hsv_h=0.03, hsv_s=0.8, hsv_v=0.6, degrees=10.0, translate=0.15, scale=0.7, bgr=0.05,
        copy_paste=0.1 if a.balance_aug is None else 0.0,   # 균형 증강이 대신한다 (not_defect 를 복사하지 않게)
        amp=not a.no_amp,
        cls_pw=a.cls_pw, mask_ratio=a.mask_ratio, fraction=a.fraction, seed=a.seed,
        plots=True, verbose=True, **kd,
    )


if __name__ == '__main__':
    main()
