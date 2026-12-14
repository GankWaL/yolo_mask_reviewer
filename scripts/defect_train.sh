#!/usr/bin/env bash
# 결함 모델 학습 → 끝나면 test 셋 평가까지 한 번에 (2026-11-12).
#   scripts/defect_train.sh DATA_YAML NAME [--device 0] [--imgsz 640] [--no-eval] [--tests "newtest oldtest"] [--resume]
#                           [--no-pre] [--eval-weights best|last] [-- train_defects.py 추가 인자]
#
# 레시피는 현재 1순위 A(runs/cat4_y26s_640_fn_dice_p23_20261108) 와 같다:
#   yolo26s-seg + FringeNormalize(v5) 전처리 층(--pre), Dice 1.0, cls-pw 0.5, mask-ratio 2, imgsz 640, batch 16, 100 epoch, patience 20
#   (+ train_defects.py 기본 증강: mosaic 0, flip 0.5, hsv·회전 10°·scale 0.7·copy_paste 0.1·albumentations)
# --no-pre: 전처리 층 없이(raw) 학습. 층 종류(fn 기본 / fn2 / zn)는 `-- --pre-layer fn2` 처럼 넘긴다 (--no-pre 와 같이 쓰면 학습이 인자 오류로 멈춘다).
# --eval-weights: 학습 뒤 평가할 가중치 best(기본, val 최고 epoch, 평가 태그 NAME) 또는 last(마지막 epoch, 태그 NAME_last).
# --tests 이름은 defect_eval.sh 와 같다 (newtest/oldtest/val/fieldtest 별칭 또는 이름=경로).
# `--` 뒤 인자는 train_defects.py 에 그대로 붙는다 (뒤에 온 값이 이김. 예: -- --seed 1 --patience 0 --workers 4, -- --batch 8 --base yolo26m-seg.pt --pre-size m).
# 결과: RUNS/NAME/weights/{best,last}.pt, 학습 로그 RUNS/NAME.log, 평가는 scripts/defect_eval.sh TAG <가중치> 와 같다 (TAG 는 위 --eval-weights).
# 학습 도중 멈추면(cuDNN 오류 등) 평가하지 않고 끝난다 — 같은 명령에 --resume 을 붙여 last.pt 에서 이어 간다.
# 같은 NAME 의 run 폴더가 이미 있으면 (--resume 이 아니면) 시작하지 않는다 (raw 도 같다). last.pt 가 없는 남은 폴더는 지우고 다시 실행.
# 오래 걸리므로 보통 nohup 으로 띄운다: nohup scripts/defect_train.sh … > /dev/null 2>&1 &
set -uo pipefail
DATA=${1:?DATA_YAML}; NAME=${2:?NAME}; shift 2
DEVICE=0; IMGSZ=640; EVAL=1; TESTS="newtest oldtest"; RESUME=(); EXTRA=(); PRE=(--pre); EVALW=best
while [ $# -gt 0 ]; do
  case $1 in
    --device) DEVICE=${2:?--device 값}; shift 2 ;;
    --imgsz) IMGSZ=${2:?--imgsz 값}; shift 2 ;;
    --no-eval) EVAL=0; shift ;;
    --tests) TESTS=${2:?--tests 값}; shift 2 ;;
    --resume) RESUME=(--resume); shift ;;
    --no-pre) PRE=(); shift ;;
    --eval-weights) EVALW=${2:?--eval-weights 값 (best|last)}; shift 2 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "모르는 옵션: $1"; exit 2 ;;
  esac
done
# `-- …` 뒤에 붙인 --resume 도 이 스크립트의 --resume 으로 받는다 (처음 명령 끝에 붙이기만 하면 되게)
KEEP=(); for x in "${EXTRA[@]}"; do [ "$x" = --resume ] && RESUME=(--resume) || KEEP+=("$x"); done; EXTRA=("${KEEP[@]}")
# 평가 test 이름은 학습 전에 확인한다 (몇 시간 학습한 뒤 평가에서 틀리지 않게)
for spec in $TESTS; do case $spec in newtest|oldtest|val|fieldtest|*=*) ;; *) echo "모르는 test: $spec (newtest/oldtest/val/fieldtest 또는 이름=경로)"; exit 2 ;; esac; done
case $EVALW in best|last) ;; *) echo "--eval-weights 는 best 또는 last: $EVALW"; exit 2 ;; esac
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HOME/anaconda3/envs/yolo_mask_reviewer/bin/python}
RUNS=${RUNS:-$HOME/jhw/data/SL_defects/runs}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
DATA=$(readlink -f "$DATA"); [ -f "$DATA" ] || { echo "데이터 yaml 없음: $DATA"; exit 1; }
# 같은 NAME 을 새로 시작하면 옛 best.pt 가 남아 새 학습 결과로 오인될 수 있다 — 이어 갈 때(--resume)만 허용.
# 폴더만 있어도 막는다: raw(층 없음)는 ultralytics 가 있는 폴더를 피해 NAME2 로 조용히 바꿔 평가할 가중치를 못 찾는다.
if [ ${#RESUME[@]} -eq 0 ] && [ -e "$RUNS/$NAME" ]; then
  if [ -f "$RUNS/$NAME/weights/last.pt" ]; then
    msg="다른 NAME 을 쓰거나, 멈춘 학습을 이어 가려면 --resume"
  else  # 데이터 오류 등으로 첫 epoch 전에 멈추면 층 yaml·init.pt 만 남는다 — last.pt 가 없어 --resume 도 안 된다
    msg="last.pt 가 없다(학습이 시작되지 못하고 남은 폴더). 폴더를 지우고 다시 실행"
  fi
  echo "[defect_train] $(date '+%F %T') 이미 있는 run: $RUNS/$NAME — 시작하지 않음. $msg" | tee -a "$RUNS/$NAME.log"; exit 1
fi
mkdir -p "$RUNS"; LOG=$RUNS/$NAME.log
echo "[defect_train] $(date '+%F %T') data=$DATA name=$NAME device=$DEVICE imgsz=$IMGSZ pre=${PRE[*]:-none} eval=$EVALW ${RESUME[*]} ${EXTRA[*]}" | tee -a "$LOG"

cd "$HERE/.."
"$PY" scripts/train_defects.py "$DATA" --name "$NAME" --runs "$RUNS" --device "$DEVICE" \
  "${PRE[@]}" --base yolo26s-seg.pt --dice 1.0 --cls-pw 0.5 --mask-ratio 2 \
  --imgsz "$IMGSZ" --batch 16 --epochs 100 --patience 20 "${RESUME[@]}" "${EXTRA[@]}" >> "$LOG" 2>&1
rc=$?
WEIGHTS=$RUNS/$NAME/weights/$EVALW.pt; TAG=$NAME; [ "$EVALW" = last ] && TAG=${NAME}_last
# ultralytics 의 마지막 final_eval 이 전처리 층 half/float 오류(무해, best.pt 는 저장됨)로 0 이 아닌 값을 낸다 — 그 오류만 통과시킨다.
# 그 밖의 비정상 종료(cuDNN 오류·OOM·kill)는 중간 epoch 의 best.pt 가 있어도 평가하지 않는다.
if [ $rc -ne 0 ]; then
  if tail -n 3 "$LOG" | grep -q 'weight type (torch.cuda.HalfTensor)'; then
    echo "[defect_train] 끝의 final_eval half/float 오류는 무해 — 계속" | tee -a "$LOG"
  else
    if [ -f "$RUNS/$NAME/weights/last.pt" ]; then msg="이어 가려면 같은 명령에 --resume"; else msg="last.pt 없음 — 원인을 고친 뒤 $RUNS/$NAME 을 지우고 다시 실행"; fi
    echo "[defect_train] 학습이 중간에 멈춤 (rc=$rc) — 원인은 $LOG 끝부분. $msg" | tee -a "$LOG"; exit 1
  fi
fi
[ -f "$WEIGHTS" ] || { echo "[defect_train] 학습 실패 ($EVALW.pt 없음) — $LOG 확인" | tee -a "$LOG"; exit 1; }
echo "[defect_train] $(date '+%F %T') 학습 끝 (rc=$rc) → $WEIGHTS" | tee -a "$LOG"
[ "$EVAL" = 1 ] || exit 0
"$HERE/defect_eval.sh" "$TAG" "$WEIGHTS" --imgsz "$IMGSZ" --device "$DEVICE" --tests "$TESTS" 2>&1 | tee -a "$LOG"
