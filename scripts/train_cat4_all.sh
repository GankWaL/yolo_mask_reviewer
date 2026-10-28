#!/usr/bin/env bash
# 최종 검수된 4범주 마스터(패치 데이터셋)로 비교 모델 3종을 한 번에 학습 (2026-10-22).
#   scripts/train_cat4_all.sh MASTER_DIR [TAG] [--dry-run]
#   MASTER_DIR : apply_label_criteria / split_by_category 산출 마스터 (images/ labels/ manifest.csv(frame·train_exclude 열) dataset.yaml(names 4개))
#   TAG        : run 이름 접미 (기본 오늘 날짜)
# 하는 일: ① val = 고정 검수셋 프레임(test_fixed_20251222_20251224/test_frames.txt) 패치, train = 나머지 − train_exclude=1 (subset_dataset.py, 하드링크)
#          ② SL_defects/defects_4cat_<TAG>.yaml  ③ yolo26s 448(GPU1)·yolo26s 896(GPU0)·DINOv3-ConvNeXt-T UNet 448(GPU0) 학습 시작 (nohup, 로그 runs/<name>.log)
# 학습 입력은 원본 패치이고 전처리(v5)는 모델 안 FringeNormalize 가 한다 (scripts/defect_models.py). 끝나면 scripts/eval_defects.py 로 val 비교.
set -euo pipefail
MASTER=${1:?MASTER_DIR}; TAG=${2:-$(date +%Y%m%d)}; DRY=${3:-}
MASTER=$(readlink -f "$MASTER"); SLD=$(dirname "$MASTER"); NAME=$(basename "$MASTER")
PY=${PY:-$HOME/anaconda3/envs/yolo_mask_reviewer/bin/python}; HERE=$(cd "$(dirname "$0")" && pwd)
TEST_FRAMES=${TEST_FRAMES:-$SLD/test_fixed_20251222_20251224/test_frames.txt}
[ -f "$MASTER/manifest.csv" ] || { echo "manifest.csv 없음: $MASTER"; exit 1; }
[ -f "$TEST_FRAMES" ] || { echo "고정 검수셋 프레임 목록 없음: $TEST_FRAMES"; exit 1; }
echo "[train_cat4_all] master=$MASTER tag=$TAG"
# ① 분할
rm -rf "${MASTER}_val" "${MASTER}_train" "${MASTER}_train_tmp"
$PY "$HERE/subset_dataset.py" "$MASTER" --stems "$TEST_FRAMES" --out "${MASTER}_val" | tail -1
$PY "$HERE/subset_dataset.py" "$MASTER" --stems "$TEST_FRAMES" --out "${MASTER}_train_tmp" --exclude | tail -1
$PY - "$MASTER" <<'PYEOF'
import csv, sys
m = sys.argv[1]; rows = list(csv.DictReader(open(f'{m}/manifest.csv')))
ex = [r['stem'] for r in rows if r.get('train_exclude', '0') == '1']
open(f'{m}_train_exclude_patches.txt', 'w').write('\n'.join(ex) + ('\n' if ex else ''))
print(f'train_exclude=1 패치 {len(ex)}')
PYEOF
if [ -s "${MASTER}_train_exclude_patches.txt" ]; then
  $PY "$HERE/subset_dataset.py" "${MASTER}_train_tmp" --stems "${MASTER}_train_exclude_patches.txt" --out "${MASTER}_train" --exclude --by-patch | tail -1
  rm -rf "${MASTER}_train_tmp"
else
  mv "${MASTER}_train_tmp" "${MASTER}_train"
fi
echo "train $(ls "${MASTER}_train/images" | wc -l) / val $(ls "${MASTER}_val/images" | wc -l)"
# ② yaml
YAML=$SLD/defects_4cat_$TAG.yaml
$PY - "$MASTER" "$YAML" "$TAG" <<'PYEOF'
import sys, yaml, os
m, out, tag = sys.argv[1:4]; d = yaml.safe_load(open(f'{m}/dataset.yaml')); names = d['names']
names = {int(k): v for k, v in names.items()} if isinstance(names, dict) else {i: n for i, n in enumerate(names)}
y = {'path': os.path.dirname(m), 'train': f'{os.path.basename(m)}_train/images', 'val': f'{os.path.basename(m)}_val/images', 'names': names}
with open(out, 'w', encoding='utf-8') as f:
    f.write(f'# 4범주 결함 학습 ({tag}): train = {os.path.basename(m)} 에서 고정 검수셋 프레임과 train_exclude=1 패치를 뺀 것, val = 고정 검수셋 프레임의 패치. 이미지는 원본 패치, 전처리는 모델 안 FringeNormalize(v5).\n')
    yaml.safe_dump(y, f, allow_unicode=True, sort_keys=False)
print('yaml', out, names)
PYEOF
# ③ 학습 3종
RUNS=$SLD/runs; mkdir -p "$RUNS"; cd "$HERE/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID
launch() { local name=$1; shift; if [ "$DRY" = "--dry-run" ]; then echo "[dry] $*"; else nohup "$@" > "$RUNS/$name.log" 2>&1 & echo "started $name (pid $!) → $RUNS/$name.log"; fi; }
launch cat4_y26s_448_fn_$TAG $PY scripts/train_defects.py "$YAML" --pre --base yolo26s-seg.pt --name cat4_y26s_448_fn_$TAG --imgsz 448 --batch 32 --device 1 --workers 8
sleep 3
launch cat4_y26s_896_fn_$TAG $PY scripts/train_defects.py "$YAML" --pre --base yolo26s-seg.pt --name cat4_y26s_896_fn_$TAG --imgsz 896 --batch 16 --device 0 --workers 8
sleep 3
launch cat4_unet_448_fn_$TAG $PY scripts/train_unet_defects.py "$YAML" --name cat4_unet_448_fn_$TAG --img 448 --batch 16 --epochs 100 --device 0 --workers 8
echo "[train_cat4_all] 진행 확인: tail -f $RUNS/cat4_*_$TAG.log ; 결과 runs/cat4_*_$TAG/"
