#!/usr/bin/env bash
# 결함 모델 하나를 test 셋들로 평가해 비교용 CSV 를 정해진 이름으로 남긴다 (2026-11-12).
#   scripts/defect_eval.sh TAG WEIGHTS [--imgsz 640] [--tests "newtest oldtest"] [--device 0] [--ultralytics DIR] [--limit N] [--dump]
#
# TAG     : 결과 이름 (예: p23_20261108). CSV 안의 model 이름도 TAG.
# WEIGHTS : .pt(ultralytics) / .onnx(현장 rov 후처리 재현) / unet:PATH / qtseg:PATH — eval_defects.py 와 같다.
# --imgsz : 모델이 학습한 입력 크기 (yolo26s 640 Dice = 640, 현장 구조·옛 모델 = 448).
# --tests : 아래 별칭 또는 이름=경로. 별칭은 환경변수로 바꿀 수 있다.
#             newtest = $NEWTEST (dataset_ring_20261228/tiles/test_lab, lab 고정 test, 12-28 고리 기준 라벨, 640 타일.
#                       12-28 전 결과 CSV 는 옛 p23_tile640_20261108/test 기준 — 라벨이 다른 타일 20장)
#             oldtest = $OLDTEST (test_patch896_4cat_20261022, 10-21 기준 라벨, 896 패치)
#             val     = $VALTEST (dataset_ring_20261228/tiles/val_field_op, 학습 val = 현장 로봇. best epoch 를 고른 셋이라 참고만)
#             fieldtest = $FIELDTEST (dataset_ring_20261228/tiles/test_field_op, 현장 로봇 O·P 창, 12-28 고리 기준 라벨, 640 타일)
#             고정식 test 는 이름=경로로: fixedtest10=$SLD/dataset_ring_20261228/tiles/test_field_f (옛 fixedold 1클래스 평가셋은 tiles/test_fixedold10)
# --ultralytics DIR : ultralytics 사본이 필요한 모델(SLF-YOLO 등)이면 그 사본 경로를 PYTHONPATH 앞에 붙인다.
# --limit N : 앞 N 장만 (돌아가는지 확인용). 결과 이름은 TAG_limitN 이 되어 실제 결과를 덮어쓰지 않는다.
# --dump    : ① 에 프레임·인스턴스 덤프를 붙인다 → frames_<t>_<TAG>.csv, insts_<t>_<TAG>.csv (형식은 eval_defects.py 설명).
#             덤프로 다시 센 프레임 미검·과검은 ①②③ 의 frame·ALL 행과 같다. seed 묶음·운영점·부트스트랩 요약은 scripts/defect_exp_summary.py.
# RUNS (환경변수): 결과 폴더 (기본 $SLD/runs).
#
# test 하나마다 eval_defects.py 를 세 번 돈다 (결과는 RUNS/ 에):
#   ① 4범주            eval_<t>_<TAG>.csv  + rates_<t>_<TAG>.csv            (로그 eval_<t>_<TAG>.log)
#   ② 불량 유무(--agnostic) eval_agn_<t>_<TAG>.csv + rates_agn_<t>_<TAG>.csv   (로그 rates_agn_<t>_<TAG>.log)
#   ③ 종류별, 검출 클래스 무관(--rates-anyclass) rates_anyclass_<t>_<TAG>.csv  (로그 rates_anyclass_<t>_<TAG>.log)
# not_defect(5클래스)는 eval_defects.py 가 정답·검출에서 빼고 4범주로 센다. 단 .onnx 는 이름이 없어 검출 쪽은 못 뺀다 (eval_defects.py --nd-id 를 직접 써야 함).
# 비교표·그림은 scripts/compare_defect_models.py 로 만든다.
set -uo pipefail
TAG=${1:?TAG}; W=${2:?WEIGHTS}; shift 2
IMGSZ=640; TESTS="newtest oldtest"; DEVICE=0; ULT=; LIMIT=0; DUMP=0
while [ $# -gt 0 ]; do
  case $1 in
    --imgsz) IMGSZ=$2; shift 2 ;;
    --tests) TESTS=$2; shift 2 ;;
    --device) DEVICE=$2; shift 2 ;;
    --ultralytics) ULT=$2; shift 2 ;;
    --limit) LIMIT=$2; shift 2 ;;
    --dump) DUMP=1; shift ;;
    *) echo "모르는 옵션: $1"; exit 2 ;;
  esac
done
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HOME/anaconda3/envs/yolo_mask_reviewer/bin/python}
SLD=${SLD:-$HOME/jhw/data/SL_defects}
RUNS=${RUNS:-$SLD/runs}
NEWTEST=${NEWTEST:-$SLD/dataset_ring_20261228/tiles/test_lab}
OLDTEST=${OLDTEST:-$SLD/test_patch896_4cat_20261022}
VALTEST=${VALTEST:-$SLD/dataset_ring_20261228/tiles/val_field_op}
FIELDTEST=${FIELDTEST:-$SLD/dataset_ring_20261228/tiles/test_field_op}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
[ -n "$ULT" ] && export PYTHONPATH=$(readlink -f "$ULT")${PYTHONPATH:+:$PYTHONPATH}
case $W in unet:*|qtseg:*) ;; *) [ -f "$W" ] || { echo "가중치 없음: $W"; exit 1; } ;; esac
[ "$LIMIT" != 0 ] && TAG=${TAG}_limit$LIMIT
mkdir -p "$RUNS"
E="$PY $HERE/eval_defects.py"
fail=0
for spec in $TESTS; do
  case $spec in
    newtest) t=newtest; T=$NEWTEST ;;
    oldtest) t=oldtest; T=$OLDTEST ;;
    val) t=val; T=$VALTEST ;;
    fieldtest) t=fieldtest; T=$FIELDTEST ;;
    *=*) t=${spec%%=*}; T=${spec#*=}; T=${T/#\~/$HOME} ;;   # 따옴표 안 ~ 도 풀어 준다
    *) echo "모르는 test: $spec (newtest/oldtest/val/fieldtest 또는 이름=경로)"; exit 2 ;;
  esac
  [ -d "$T/images" ] || { echo "test 셋 없음: $T"; fail=1; continue; }
  M="$TAG=$W"; C="--imgsz $IMGSZ --device $DEVICE --limit $LIMIT"
  D=; [ $DUMP = 1 ] && D="--dump-frames $RUNS/frames_${t}_$TAG.csv --dump-insts $RUNS/insts_${t}_$TAG.csv"
  echo "[defect_eval] $(date '+%T') $TAG × $t ($T) imgsz $IMGSZ"
  $E "$T" "$M" $C --csv "$RUNS/eval_${t}_$TAG.csv" --rates "$RUNS/rates_${t}_$TAG.csv" $D > "$RUNS/eval_${t}_$TAG.log" 2>&1 || fail=1
  $E "$T" "$M" $C --agnostic --csv "$RUNS/eval_agn_${t}_$TAG.csv" --rates "$RUNS/rates_agn_${t}_$TAG.csv" > "$RUNS/rates_agn_${t}_$TAG.log" 2>&1 || fail=1
  $E "$T" "$M" $C --rates "$RUNS/rates_anyclass_${t}_$TAG.csv" --rates-anyclass > "$RUNS/rates_anyclass_${t}_$TAG.log" 2>&1 || fail=1
  grep -E '^ +ALL n=|\[frame\] +(ALL|defect) ' "$RUNS/eval_${t}_$TAG.log" "$RUNS/rates_agn_${t}_$TAG.log" | sed 's|.*/||'
done
[ $fail = 0 ] && echo "[defect_eval] 끝 — 비교: $PY $HERE/compare_defect_models.py 이름=$TAG …" || { echo "[defect_eval] 실패한 단계가 있다 — RUNS/*_$TAG.log 확인"; exit 1; }
