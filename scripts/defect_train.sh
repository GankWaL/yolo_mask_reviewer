#!/usr/bin/env bash
# 4범주 결함 모델 학습 → 끝나면 test 셋 평가까지 한 번에 (2026-11-12).
#   scripts/defect_train.sh DATA_YAML NAME [--device 0] [--imgsz 640] [--no-eval] [--tests "newtest oldtest"] [--resume] [-- train_defects.py 추가 인자]
#
# 레시피는 현재 1순위 A(runs/cat4_y26s_640_fn_dice_p23_20261108) 와 같다:
#   yolo26s-seg + FringeNormalize(v5) 전처리 층(--pre), Dice 1.0, cls-pw 0.5, mask-ratio 2, imgsz 640, batch 16, 100 epoch, patience 20
#   (+ train_defects.py 기본 증강: mosaic 0, flip 0.5, hsv·회전 10°·scale 0.7·copy_paste 0.1·albumentations)
# `--` 뒤 인자는 train_defects.py 에 그대로 붙는다 (뒤에 온 값이 이김. 예: -- --batch 8 --base yolo26m-seg.pt --pre-size m).
# 결과: RUNS/NAME/weights/best.pt, 학습 로그 RUNS/NAME.log, 평가는 scripts/defect_eval.sh NAME best.pt 와 같다 (태그 = NAME).
# 학습 도중 멈추면(cuDNN 오류 등) 같은 명령에 --resume 을 붙여 last.pt 에서 이어 간다.
# 오래 걸리므로 보통 nohup 으로 띄운다: nohup scripts/defect_train.sh … > /dev/null 2>&1 &
set -uo pipefail
DATA=${1:?DATA_YAML}; NAME=${2:?NAME}; shift 2
DEVICE=0; IMGSZ=640; EVAL=1; TESTS="newtest oldtest"; RESUME=(); EXTRA=()
while [ $# -gt 0 ]; do
  case $1 in
    --device) DEVICE=$2; shift 2 ;;
    --imgsz) IMGSZ=$2; shift 2 ;;
    --no-eval) EVAL=0; shift ;;
    --tests) TESTS=$2; shift 2 ;;
    --resume) RESUME=(--resume); shift ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "모르는 옵션: $1"; exit 2 ;;
  esac
done
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HOME/anaconda3/envs/yolo_mask_reviewer/bin/python}
RUNS=${RUNS:-$HOME/jhw/data/SL_defects/runs}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
DATA=$(readlink -f "$DATA"); [ -f "$DATA" ] || { echo "데이터 yaml 없음: $DATA"; exit 1; }
mkdir -p "$RUNS"; LOG=$RUNS/$NAME.log
echo "[defect_train] $(date '+%F %T') data=$DATA name=$NAME device=$DEVICE imgsz=$IMGSZ ${RESUME[*]} ${EXTRA[*]}" | tee -a "$LOG"

cd "$HERE/.."
"$PY" scripts/train_defects.py "$DATA" --name "$NAME" --runs "$RUNS" --device "$DEVICE" \
  --pre --base yolo26s-seg.pt --dice 1.0 --cls-pw 0.5 --mask-ratio 2 \
  --imgsz "$IMGSZ" --batch 16 --epochs 100 --patience 20 "${RESUME[@]}" "${EXTRA[@]}" >> "$LOG" 2>&1
rc=$?
BEST=$RUNS/$NAME/weights/best.pt
# ultralytics 의 마지막 final_eval 이 half/float 오류로 0 이 아닌 값을 낼 때가 있다 — best.pt 가 있으면 학습은 된 것으로 본다.
[ -f "$BEST" ] || { echo "[defect_train] 학습 실패 (rc=$rc, best.pt 없음) — $LOG 확인" | tee -a "$LOG"; exit 1; }
echo "[defect_train] $(date '+%F %T') 학습 끝 (rc=$rc) → $BEST" | tee -a "$LOG"
[ "$EVAL" = 1 ] || exit 0
"$HERE/defect_eval.sh" "$NAME" "$BEST" --imgsz "$IMGSZ" --device "$DEVICE" --tests "$TESTS" 2>&1 | tee -a "$LOG"
