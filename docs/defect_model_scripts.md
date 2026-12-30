# 결함 모델 학습·평가·비교 스크립트 매뉴얼

4범주(spot / waterstain / scratch / streak) 결함 모델을 학습하고, test 셋으로 평가하고, 여러 모델의 미검율·과검율을 비교하는 스크립트 5개의 사용법이다.
모두 `scripts/` 에 있고 저장소 루트(`~/yolo_mask_reviewer`)에서 실행한다.

| 스크립트 | 한 줄 설명 | 결과 |
|---|---|---|
| [`defect_train.sh`](#defect_trainsh--학습) | 정해진 설정으로 학습하고, 끝나면 평가까지 | `RUNS/<NAME>/weights/best.pt`, 평가 CSV |
| [`defect_eval.sh`](#defect_evalsh--평가) | 모델 하나를 test 셋들로 평가해 CSV 를 정해진 이름으로 저장 | `RUNS/*_<test>_<TAG>.csv` |
| [`compare_defect_models.py`](#compare_defect_modelspy--비교표그림) | 여러 모델의 CSV 를 읽어 비교 md(표 + 그림) 생성 | `docs/defect_model_comparison_*.md` |
| [`defect_exp_summary.py`](#defect_exp_summarypy--구성--seed-요약) | 구성 × seed 평가를 seed 평균·운영점·부트스트랩 구간으로 한 md 에 묶음 | 요약 md |
| [`defect_exp_queue.py`](#defect_exp_queuepy--실험-큐) | 작업 목록(TSV)을 GPU 마다 순서대로 학습 → last·best 평가(덤프)까지 | `RUNS/<NAME>/`, 평가 CSV·덤프, 상태 파일 |

데이터 준비부터 결론 정리까지 전체 실행 순서는 `~/jhw/data/SL_defects/docs/defect_train_eval_pipeline.md` 에 있다.

## 빠른 시작

```bash
cd ~/yolo_mask_reviewer
conda activate yolo_mask_reviewer
# 1) 학습 + 평가 (몇 시간 걸리므로 nohup)
nohup scripts/defect_train.sh ~/jhw/data/SL_defects/dataset_ring_20261228/data.yaml my_model_20261228 --device 0 > /dev/null 2>&1 &
tail -f ~/jhw/data/SL_defects/runs/my_model_20261228.log      # 진행 확인. "[defect_eval] 끝" 이 나오면 학습·평가 완료
# 2) 학습·평가가 끝난 뒤, 기존 1순위 모델(A)과 비교
python scripts/compare_defect_models.py "A=p23_20261108" "새 모델=my_model_20261228" \
    --out ~/jhw/data/SL_defects/docs/defect_model_comparison_my_model_20261228.md
```

nohup 으로 띄웠는데 로그 파일이 생기지 않으면 옵션·test 이름·데이터 경로 오류다 (로그를 만들기 전에 멈춤). 같은 명령을 nohup 없이 돌려 메시지를 본다.
로그 첫 줄에는 시작 시각이 찍히므로, 같은 이름의 옛 로그와 헷갈리지 않게 시각을 확인한다.

## 공통

- conda 환경 `yolo_mask_reviewer` 를 쓴다. 셸 스크립트 둘은 `PY` 환경변수(기본 `~/anaconda3/envs/yolo_mask_reviewer/bin/python`)로 Python 을 고르고,
  `compare_defect_models.py` 는 환경을 켠 뒤 `python` 으로 부른다.
- 셸 스크립트 둘은 `CUDA_DEVICE_ORDER=PCI_BUS_ID` 를 직접 설정하므로 `--device` 번호는 nvidia-smi 번호와 같다 (0 = RTX PRO 5000, 1 = 4070 Ti SUPER). GPU 는 하나만 준다.
- 결과 폴더는 `RUNS` 환경변수(기본 `~/jhw/data/SL_defects/runs`). 시험할 때는 `RUNS=/tmp/시험폴더 scripts/…` 로 실제 runs 를 건드리지 않는다.
  `RUNS` 는 셸 스크립트 둘만 읽는다 — 비교·요약·큐 스크립트는 `--runs /tmp/시험폴더` 로 준다 (큐는 이 값을 `defect_eval.sh` 에 `RUNS` 로 넘긴다). 명령줄의 가중치 경로에는 `RUNS/…` 가 아니라 실제 경로를 적는다.
- **TAG** = 평가 결과 묶음의 이름. 평가 CSV 파일 이름과 CSV 안 `model` 열에 들어가고, 비교할 때 이 이름으로 모델을 가리킨다.
  `defect_train.sh` 는 best.pt 평가를 NAME, last.pt 평가를 `NAME_last` 로 쓴다. **`defect_exp_queue.py` 는 반대**(last.pt = NAME, best.pt = `NAME_best`)이니 요약에 넘길 때 섞지 않는다.
- 같은 TAG 로 다시 평가하면 그 TAG 의 CSV 를 덮어쓴다. 지금 있는 기준 결과(`p23_20261108`, `slf_20261110` 등)의 TAG 는 다시 쓰지 않는다.

---

## `defect_train.sh` — 학습

```bash
scripts/defect_train.sh DATA_YAML NAME [--device 0] [--imgsz 640] [--no-eval] [--tests "newtest oldtest"] [--resume]
                        [--no-pre] [--eval-weights best|last] [-- train_defects.py 인자…]
```

`scripts/train_defects.py` 를 현재 1순위 모델 A(`runs/cat4_y26s_640_fn_dice_p23_20261108`)와 같은 설정으로 돌리고, 끝나면 `defect_eval.sh` 로 평가한다.

| 인자·옵션 | 기본 | 뜻 |
|---|---|---|
| `DATA_YAML` | (필수) | ultralytics 데이터 yaml (예: `dataset_ring_20261228/data.yaml`) |
| `NAME` | (필수) | run 이름. 결과 `RUNS/NAME/`, 로그 `RUNS/NAME.log`(이어 씀), 평가 TAG. **`RUNS/NAME` 폴더가 이미 있으면 시작하지 않는다** (`--resume` 일 때만 허용, 거부 메시지는 로그에도 남김) |
| `--device` | `0` | 학습·평가 GPU 번호 하나 |
| `--imgsz` | `640` | 학습·평가 입력 크기 |
| `--no-eval` | 꺼짐 | 학습만 하고 평가는 하지 않음 |
| `--tests` | `"newtest oldtest"` | 학습 뒤 평가할 test 셋 (`defect_eval.sh --tests` 와 같음: 별칭 `newtest`·`oldtest`·`val`·`fieldtest` 또는 `이름=경로`). 이름은 학습 전에 확인한다 |
| `--resume` | 꺼짐 | 멈춘 학습을 `RUNS/NAME/weights/last.pt` 에서 이어 감. `--` 뒤 인자 끝에 붙여도 이 옵션으로 받는다 |
| `--no-pre` | 꺼짐 | 전처리 층 없이(raw) 학습. `-- --pre-layer …` 와 같이 쓰면 학습이 인자 오류로 멈춘다 |
| `--eval-weights` | `best` | 학습 뒤 평가할 가중치. `best`(val 최고 epoch, 평가 TAG = NAME) 또는 `last`(마지막 epoch, 평가 TAG = `NAME_last`) |
| `-- …` | 없음 | 뒤의 인자를 `train_defects.py` 에 그대로 붙인다. 아래 기본 설정보다 뒤에 오므로 같은 옵션이면 이쪽 값이 쓰인다 |

기본 학습 설정 (`train_defects.py` 에 넘기는 값):

| 항목 | 값 |
|---|---|
| 모델 | `--pre --base yolo26s-seg.pt` — yolo26s-seg 앞에 FringeNormalize(v5) 전처리 층. 학습 입력은 원본 이미지. 층 없이는 `--no-pre`, 층 종류는 `-- --pre-layer fn2`·`zn` |
| 손실 | `--dice 1.0`(마스크 BCE + Dice), `--cls-pw 0.5`(드문 종류 가중), `--mask-ratio 2`. cls(신뢰도) 손실은 BCE(`--cls-loss bce`, 기본) |
| 학습 | `--batch 16 --epochs 100 --patience 20`, AdamW lr0 0.001 cosine (train_defects 기본) |
| 증강 | train_defects 기본: mosaic 0, fliplr·flipud 0.5, hsv 0.03/0.8/0.6, 회전 ±10°, 이동 0.15, scale 0.7, copy_paste 0.1, bgr 0.05 + albumentations |
| val 채점 | `--val-mask native`(기본): 학습 중 val 의 마스크 IoU 를 입력 해상도로 잰다 (`scripts/defect_val.py`). ultralytics 원본(`proto`, 1/4 해상도)은 긴 변 11px 인 spot 이 3px 로 줄어 맞게 찾아도 틀린 것으로 센다 — ring s1 last.pt 의 spot 마스크 AP50 0.381(proto) ↔ 0.881(native). 손실·가중치에는 영향이 없고 `results.csv` 의 (M) 지표와 best.pt 선택만 달라진다. 2026-12-29 이전 run 의 (M) 지표와 비교하지 않는다. `--resume` 은 그 run 의 `val_mask.txt` 방식을 따른다 |
| 클래스 가중 | `-- --class-weights auto`(기본 끔): 결함 단위 가중. 드문 클래스 결함의 cls·box·마스크(BCE·Dice) 손실을 모두 키우고 배경 항은 그대로 둔다. `auto` = 역빈도 제곱근(`auto:P` 로 지수 변경), 직접 주려면 `streak=2,scratch=1.5`(안 적은 클래스는 1). `dataset_ring_20261229` 의 auto = spot 0.73 · waterstain 1.0 · scratch 1.55 · streak 2.04 · not_defect 1.01. 켜면 `--cls-pw` 는 0 이 된다. `--cls-pw` 는 cls 손실에만, 그것도 배경 항까지 같은 비율로 곱한다 |
| 균형 증강 | `-- --balance-aug`(기본 끔, 합성 확률 0.2): 불량 검출 모델 전용 (`scripts/defect_balance.py`). ① 드문 클래스 타일 반복(scratch 약 1.5배, streak 약 2배) ② 드문 결함의 밝기 차이만 뽑아 배경이 비슷한 다른 타일에 합성. not_defect 는 늘리지 않고 ultralytics `copy_paste` 는 0 이 된다 (원래 0.1 은 라벨 6개 이상인 타일 0.4% 에서만 돌았다). `--class-weights auto` 와 같이 켜면 가중은 증강 뒤 기대 수로 정한다. 미리보기 `python scripts/defect_balance.py DATA.yaml OUT.jpg` |

`--` 로 바꾸는 예:

```bash
# 배치를 줄여 4070 Ti(GPU 1)에서
scripts/defect_train.sh DATA.yaml my_b8_20261112 --device 1 -- --batch 8
# yolo26m 으로 — 구조는 --pre-size 가 정하고 --base 는 이식할 가중치라 둘을 같이 바꾼다
scripts/defect_train.sh DATA.yaml my_y26m_20261112 -- --base yolo26m-seg.pt --pre-size m
# 896 입력 (AMP 에서 seg loss NaN 이 나면 --no-amp)
scripts/defect_train.sh DATA.yaml my_896_20261112 --imgsz 896 -- --batch 8 --no-amp
# cls(신뢰도) 손실 교체: focal = BCE×|t−σ|^γ (--focal-gamma, 기본 1.5) / ce = 배경 클래스를 덧붙인 softmax CE
scripts/defect_train.sh DATA.yaml my_focal_20261112 -- --cls-loss focal
# seed 바꾸기 (기본 0). 층이 있는 run 은 새 헤드 초기값도 이 seed 로 고정된다
scripts/defect_train.sh DATA.yaml my_s1_20261211 -- --seed 1
# 전처리 층 종류: fn(기본, v5) / fn2(선형 연산 회전 방향을 고친 판) / zn(국소 z 정규화만)
scripts/defect_train.sh DATA.yaml my_fn2_20261211 -- --pre-layer fn2
# 층 없이(raw), 마지막 epoch(last.pt)로 평가 → 평가 TAG my_raw_20261211_last
scripts/defect_train.sh DATA.yaml my_raw_20261211 --no-pre --eval-weights last
# 증류 (2026-12-16): 같은 데이터로 먼저 학습한 큰 YOLO(교사 .pt)의 넥 특징을 따라 배운다 — ultralytics 내장 증류, dis 기본 6
scripts/defect_train.sh DATA.yaml my_kdm_20261216 --no-pre -- --distill RUNS/<m 교사 run>/weights/last.pt
# 파운데이션 교사(timm, 예: DINOv3 ConvNeXt-T)의 특징을 따라 배운다 — scripts/defect_distill.py, dis 기본 2
scripts/defect_train.sh DATA.yaml my_kddino_20261216 --no-pre -- --distill timm:convnext_tiny.dinov3_lvd1689m
```

- 층 종류(`--pre-layer`)·출력(`--pre-out`)의 뜻과 제약(fn2 는 동적 H×W ONNX 내보내기가 안 되고 ONNX·TensorRT 미검증, zn 은 `--pre-out z3` 만)은 `docs/manual.md` 의 "4범주 결함 학습 — 전처리 층 포함" 절.

- `--distill`·`--dis` (2026-12-16): 학습 때만 교사를 붙이고 배포 학생(yolo26s-seg) 구조·ONNX 출력은 그대로다. 저장되는 last.pt·best.pt 는 학생만 담는다(정상 종료 때 ultralytics 가 정리).
  - 교사가 `.pt` 면 ultralytics 내장 증류다. 학생 넥 P3·P4·P5(Segment 헤드 입력 층 16·19·22)를 1×1 프로젝터로 교사 채널에 맞추고, 교사 점수(클래스 최대 sigmoid)로 가중한 L2 로 맞춘다.
    교사는 같은 층 번호의 YOLO(yolo26 n\~x)여야 하고, 우리 데이터(같은 nc)로 먼저 학습해야 점수 가중이 뜻을 가진다. 박스·클래스 로짓·마스크 계수·proto 는 직접 맞추지 않는다.
  - 교사가 `timm:<모델>` 이면 `scripts/defect_distill.py` 의 FoundationDistillationModel 이다. 교사 stage 1·2·3(stride 8·16·32) 특징과 학생 넥을 위치별 (1 − 코사인)으로 맞추고,
    GT 상자(한 칸 넓힘) 안 칸 평균과 밖 칸 평균을 반씩 더한다. 입력은 ImageNet 정규화. `python scripts/defect_distill.py --teacher 이름` 으로 교사 특징 모양을 볼 수 있다.
  - 비용(학습 PC, batch 16, 640): GPU1 기준 학습 속도가 DINOv3 교사 약 1.36배 느림, yolo26x 교사 약 1.7배 느림. results.csv 에 `train/dis_loss` 열이 붙는다(검증 dis_loss 는 0).
  - AMP 초기 약 13 스텝은 GradScaler 가 건너뛰므로 1 epoch·작은 fraction 스모크로는 증류 효과를 볼 수 없다.
  - 결과(2026-12-17, SL_defects `docs/defect_model_comparison_distill_20261217.md`): 5클래스 raw_mix10lab 에서 m 교사·DINOv3 교사 모두 lab test 효과 없음(m 교사는 해로움). 기준 모델 유지.

- `--cls-loss` (scripts/defect_losses.py): yolo26 은 objectness 가 없고 conf = 클래스 로짓 sigmoid 다. 원본 cls 손실은 요소별 BCE(정답값 = TAL 정렬 점수, 0\~1)이고
  옵션은 그 요소별 함수만 바꾼다 — cls-pw 가중·정규화·one2many/one2one 두 분기에 그대로 적용되고 모델 구조·ONNX·추론(sigmoid)은 같다.
  focal 은 정답값이 0/1 이면 표준 Focal 과 같고 손실 크기가 BCE 의 약 6% 로 작아진다 (results.csv 의 cls_loss 를 BCE 모델과 직접 비교하지 않는다).
  ce 는 클래스가 1개면 BCE 와 정확히 같고, 같은 배치에서 BCE 와 크기가 거의 같다. 학습 결과의 conf 눈금이 달라지므로 비교는 conf 를 스윕해 같은 과검에서 한다.

- `--imgsz`·`--device`·`--name`·`--runs` 는 `--` 뒤에 넣지 않는다. 학습만 바뀌고 best.pt 확인·평가는 스크립트 옵션 값으로 돌아 서로 어긋난다. 크기·GPU 는 스크립트 옵션으로, 저장 위치는 NAME·`RUNS` 로 준다.

동작:

- 시작 줄(시각·데이터·옵션)을 화면과 `RUNS/NAME.log` 에 적고, 학습 출력은 로그에만 쓴다.
- 학습이 끝나면 종료 코드를 본다. 0 이 아니면 로그 끝이 ultralytics final_eval 의 `Input type (torch.cuda.FloatTensor) and weight type (torch.cuda.HalfTensor)` 오류인지 확인한다.
  이 오류는 마지막 검증에서만 나고 best.pt 는 정상 저장되므로 "무해 — 계속" 을 적고 넘어간다.
  그 밖의 이유(cuDNN 오류·메모리 부족·kill)로 멈췄으면 "학습이 중간에 멈춤" 을 적고 **평가하지 않고** 끝난다.
- `--no-eval` 이 아니면 `defect_eval.sh NAME RUNS/NAME/weights/best.pt` 를 학습과 같은 `--imgsz`·`--device`·`--tests` 로 돌린다
  (`--eval-weights last` 면 `defect_eval.sh NAME_last RUNS/NAME/weights/last.pt`).
  평가 진행·요약 줄은 화면과 `RUNS/NAME.log` 에 붙고, 자세한 평가 출력은 `RUNS/eval_<t>_NAME.log` 등 평가 로그에 따로 남는다.
- 이 평가는 `--dump` 없이 돈다. `defect_exp_summary.py` 의 부트스트랩·0.01 격자 운영점이 필요하면 `defect_eval.sh … --dump` 로 다시 평가한다.

종료 코드: 0 = 학습·평가 끝 / 1 = 데이터 yaml 없음, 이미 있는 NAME, 학습 중간 멈춤, 평가할 가중치(best.pt·last.pt) 없음, 평가 단계 실패 / 2 = 모르는 옵션이나 test 이름, `--eval-weights` 값 오류 (모두 학습 전에 멈춤).
평가 단계만 실패했으면 학습은 끝난 것이므로 `defect_eval.sh NAME …/best.pt` 로 평가만 다시 돌린다.

멈추거나 이어 가기:

- 학습 중 `cuDNN error: CUDNN_STATUS_EXECUTION_FAILED` 등으로 멈추면, **처음 명령을 `--` 뒤 인자까지 그대로** 쓰고 맨 끝에 `--resume` 만 붙여 다시 실행한다.
  ultralytics 가 저장한 설정(epoch·batch·GPU 등)으로 이어 가므로 `--device` 를 바꿔도 학습은 처음 GPU 에서 돈다 (평가만 새 GPU).
  Dice 가중·cls 손실(`--cls-loss`)은 저장되지 않아 이번 명령 값이 쓰이므로, 처음에 `-- --dice 0.5`·`-- --cls-loss focal` 을 줬다면 이어 갈 때도 같이 준다.
- 직접 멈출 때는 `pgrep -af train_defects.py` 로 나오는 목록 중 **가장 먼저 시작한 PID**(나머지는 데이터 로더 워커)를 `kill <PID>` 한다.
  스크립트는 "학습이 중간에 멈춤" 을 적고 평가 없이 끝나고, 워커도 따라 종료된다. 넓은 패턴(`pkill -f …`)으로 죽이지 않는다.
- `RUNS/NAME` 폴더가 이미 있으면 (`--resume` 이 아니면) 시작하지 않는다 (raw 도 같다). 거부 메시지로 다음 할 일을 알려 준다:
  `RUNS/NAME/weights/last.pt` 가 있으면 다른 NAME 을 쓰거나 `--resume` 으로 이어 간다. last.pt 가 없으면(첫 epoch 전에 멈춰 층 yaml·init.pt 만 남은 폴더) `--resume` 도 안 되니 폴더를 지우고 다시 실행한다.
- 같은 NAME 으로 처음부터 다시 하려면 `RUNS/NAME/`·`RUNS/NAME.log` 를 지우거나 옮긴 뒤 실행한다.

---

## `defect_eval.sh` — 평가

```bash
scripts/defect_eval.sh TAG WEIGHTS [--imgsz 640] [--tests "newtest oldtest"] [--device 0] [--ultralytics DIR] [--limit N] [--dump]
```

모델 하나를 test 셋마다 `scripts/eval_defects.py` 로 세 번 평가해 비교용 CSV 를 남긴다.

| 인자·옵션 | 기본 | 뜻 |
|---|---|---|
| `TAG` | (필수) | 결과 이름 (예: `my_model_20261112`). 이미 있는 TAG 면 덮어쓴다 |
| `WEIGHTS` | (필수) | `.pt`(ultralytics), `.onnx`(현장 rov 후처리 재현), `unet:PATH`, `qtseg:PATH` — `eval_defects.py` 와 같다 |
| `--imgsz` | `640` | 모델 입력 크기. **그 모델이 학습한 크기**로 준다 (yolo26s 640 Dice = 640, SLF·현장 모델 = 448). `unet:`·`qtseg:` 는 체크포인트의 크기를 써서 적용되지 않는다 |
| `--tests` | `"newtest oldtest"` | 평가할 test 셋. 별칭 또는 `이름=경로`, 여러 개는 공백으로 |
| `--device` | `0` | GPU 번호 (ONNX 는 CPU 로 돈다) |
| `--ultralytics DIR` | 없음 | ultralytics 사본이 필요한 모델(SLF-YOLO 등)이면 그 사본 폴더를 `PYTHONPATH` 앞에 붙인다 |
| `--limit N` | `0`(전부) | 파일 이름순 앞 N 장만. 돌아가는지 확인용이다. 결과 이름이 `TAG_limitN` 이 되어 실제 결과를 덮어쓰지 않는다. 프레임 몇 개만 들어가므로 수치는 쓰지 않는다 |
| `--dump` | 꺼짐 | ① 단계에 프레임·인스턴스 덤프를 붙인다 → `frames_<t>_<TAG>.csv`, `insts_<t>_<TAG>.csv` (아래). `defect_exp_summary.py` 가 읽는다 |
| `RUNS` (환경변수) | `SLD/runs` | 결과 폴더 |

test 셋:

| 별칭 | 기본 경로 (`SLD` 아래) | 내용 |
|---|---|---|
| `newtest` | `dataset_ring_20261228/tiles/test_lab` | lab 고정 test (12-28 고리 기준 라벨), 640 타일 5,499 / 프레임 823. 12-28 전 CSV 는 옛 `p23_tile640_20261108/test` 기준(라벨 다른 타일 20장) |
| `oldtest` | `test_patch896_4cat_20261022` | 저번 test, 896 패치 11,772 / 프레임 1,740 |
| `val` | `dataset_ring_20261228/tiles/val_field_op` | 학습 val (현장 로봇만). best epoch 를 고른 셋이라 참고만 |
| `fieldtest` | `dataset_ring_20261228/tiles/test_field_op` | 현장 로봇 O·P test (12-28 고리 기준 라벨), 640 타일 1,615 / 프레임 197. 기본 `--tests` 에는 없다 |
| `이름=경로` | 직접 지정 | 그 `이름` 으로 결과 파일이 저장된다 |

- `SLD` 는 환경변수(기본 `~/jhw/data/SL_defects`)이고, 바꾸면 `RUNS` 기본값과 별칭 경로가 모두 그 아래로 바뀐다. 별칭마다 `NEWTEST`·`OLDTEST`·`VALTEST`·`FIELDTEST` 로 경로만 바꿀 수도 있지만,
  그러면 다른 test 결과가 같은 `newtest` 이름으로 저장돼 섞이므로 **새 test 는 `이름=경로` 로 이름을 따로 준다**.
- `이름=경로` 의 폴더에는 `images/`·`labels/`·`dataset.yaml` 과, 프레임 지표용 `manifest.csv`(`stem`·`frame` 열)가 있어야 한다.
  manifest 가 없으면 파일 이름 끝의 `_x####_y####` 만 떼어 프레임으로 묶는데, 640 타일(`…_t0000_0000`)은 이 규칙에 맞지 않아 타일 하나가 프레임 하나로 세진다.
  경로의 `~` 는 따옴표 안에서도 풀어 준다. 공백이 든 경로는 쓸 수 없다.

만들어지는 파일 (`RUNS/`, `<t>` = test 이름):

| 단계 | eval_defects 옵션 | 파일 | 내용 |
|---|---|---|---|
| ① 4범주 | (기본) | `eval_<t>_<TAG>.csv`, `rates_<t>_<TAG>.csv`, 로그 `eval_<t>_<TAG>.log` | 종류별 AP50·AP50-95·P·R·F1 / 종류별 패치·프레임 미검·과검·혼동 |
| ② 불량 유무 | `--agnostic` | `eval_agn_<t>_<TAG>.csv`, `rates_agn_<t>_<TAG>.csv`, 로그 `rates_agn_<t>_<TAG>.log` | 종류를 묻지 않은 AP50 / 미검·과검 — **주 지표** |
| ③ 종류별, 검출 종류 무관 | `--rates-anyclass` | `rates_anyclass_<t>_<TAG>.csv`, 로그 같은 이름 `.log` | 그 종류 결함을 다른 종류로라도 잡았으면 미검이 아닌 것으로 |
| (`--dump` 일 때) ① 에 덧붙음 | `--dump-frames`, `--dump-insts` | `frames_<t>_<TAG>.csv`, `insts_<t>_<TAG>.csv` | 프레임마다·정답 인스턴스마다 한 줄. 임계값을 나중에 바꿔 다시 세거나 부트스트랩할 때 |

덤프 열 (`eval_defects.py` 설명과 같다):

| 파일 | 열 | 뜻 |
|---|---|---|
| `frames_` (프레임마다) | `model`, `frame`, `n_tiles` | 모델 TAG, manifest 의 frame, 타일 수 |
| | `has_defect` | not_defect 를 뺀 정답이 있으면 1 |
| | `n_gt_<클래스>`, `n_gt_nd` | 클래스별 정답 수, 정답 not_defect 수 |
| | `max_conf`, `max_conf_<클래스>` | 결함 검출(conf ≥ 0.001 전부, not_defect 제외)의 최고 conf, 없으면 0 |
| | `n_det_03` | conf ≥ 0.3 결함 검출 수 |
| | `max_conf_nd`, `n_nd_03` | not_defect 검출의 최고 conf, conf ≥ 0.3 수 |
| `insts_` (정답 인스턴스마다, not_defect 제외) | `model`, `frame`, `stem`, `cls`, `area_px` | 위치·클래스·면적(타일 픽셀) |
| | `matched_conf` | 같은 클래스 검출과의 평가 매칭(마스크 IoU ≥ 0.5)에서 짝이 된 검출의 conf, 없으면 0 |
| | `matched_conf_any` | 클래스 무관 매칭(`--agnostic` 과 같은 규칙)에서 짝이 된 검출의 conf |
| | `nd_conf` | 이 인스턴스와 IoU ≥ 0.5 인 not_defect 검출의 최고 conf (실결함을 not_defect 로 낸 것) |

- conf t 의 프레임 미검 = `has_defect=1` 이고 `max_conf < t`, 과검 = `has_defect=0` 이고 `max_conf ≥ t`. ①②③ 의 frame·ALL 행과 모든 conf 에서 건수가 같다.
- 인스턴스는 `matched_conf ≥ t` 면 conf t 에서 tp(①의 클래스별 tp 와 같다), `matched_conf_any ≥ t` 면 ② 의 tp 와 같다.
- 1클래스 test(정답이 `defect` 하나, 예: 옛 고정식 사람 라벨)에서 여러 클래스 모델의 클래스 일치 값(`max_conf_defect`, `matched_conf`, ①의 클래스·ALL 행)은 모델 0번 클래스만 본 값이라 뜻이 없다. `max_conf`·`has_defect`·`matched_conf_any` 만 쓴다.

- **not_defect 는 기본으로 뺀다.** 5클래스 test·모델이면 `eval_defects.py` 가 이름이 `not_defect` 인 클래스를 정답·검출에서 빼고 4범주로 센다 (`--agnostic` 에서도 결함으로 합치지 않는다). 뺀 수는 평가 로그에 `not_defect 제외: …` 한 줄.
  not_defect 자체를 보려면 `eval_defects.py … --keep-not-defect`, 이름이 없는 `.onnx` 의 not_defect 검출을 빼려면 `eval_defects.py … --nd-id 4` 를 직접 돌린다 (`defect_eval.sh` 에는 두 옵션이 없다).
- `rates_*.csv` 는 conf 0.05\~0.95(0.05 간격)를 모두 담는다. P·R·F1 은 conf 0.3(현장 rov 임계, `eval_defects.py` 기본)에서 잰다.
- 화면에는 test 마다 시작 줄 `[defect_eval] 시각 TAG × test (경로) imgsz N` 과, 끝나면 4범주 ALL(AP50·P·R·F1)·불량 유무 ALL(AP50)·프레임 미검·과검(conf 0.3) 줄이 로그 파일 이름과 함께 나온다.
  프레임 미검·과검 줄은 여러 로그에서 나와 같은 값이 세 번 보인다.
- 종료 코드: 가중치 파일이 없으면 시작하자마자 1, 모르는 옵션·test 별칭은 그 자리에서 2. test 폴더(`images/`)가 없거나 평가 단계가 실패하면 나머지는 계속 돌고 마지막에 1.
  원인은 화면의 "test 셋 없음" 이나 그 단계의 `.log` 에서 본다.

예:

```bash
# 우리 모델
scripts/defect_eval.sh my_model_20261112 ~/jhw/data/SL_defects/runs/my_model_20261112/weights/best.pt --imgsz 640
# val 까지
scripts/defect_eval.sh my_model_20261112 ~/jhw/data/SL_defects/runs/my_model_20261112/weights/best.pt --tests "newtest oldtest val"
# 현장 구조 SLF-YOLO (ultralytics 8.2.91 사본, 448 입력) — 2026-11-10 에 쓴 형태 (pro 환경)
O=~/Workspace/AI/DefectDetection/object_learning
PY=~/anaconda3/envs/pro/bin/python scripts/defect_eval.sh slf2_20261112 $O/_SL_PRODUCT/<run>/weights/best.pt --imgsz 448 --ultralytics $O/ultralytics --device 1
# 현장 ONNX
scripts/defect_eval.sh field_20261112 /path/segment_model.onnx --imgsz 448
# 새로 만든 test (이름을 따로 주고, 비교할 모델도 모두 같은 이름으로 다시 평가)
scripts/defect_eval.sh my_model_20261112 ~/jhw/data/SL_defects/runs/my_model_20261112/weights/best.pt --tests "newtest1120=~/jhw/data/SL_defects/p23_tile640_20261120/test"
# 돌아가는지만 확인 (결과는 my_model_20261112_limit150)
scripts/defect_eval.sh my_model_20261112 ~/jhw/data/SL_defects/runs/my_model_20261112/weights/best.pt --tests newtest --limit 150
# 덤프까지 (defect_exp_summary.py 용), 결과는 시험 폴더에
RUNS=~/jhw/data/_work_<주제>_<날짜>/runs scripts/defect_eval.sh my_model_20261211 …/best.pt --tests "newtest fieldtest" --dump
```

SLF 는 2026-11-10 에 `pro` 환경으로 돌렸다. 기본 `yolo_mask_reviewer` 환경 + `--ultralytics` 로 도는지는 아직 확인하지 않았다.

---

## `compare_defect_models.py` — 비교표·그림

```bash
python scripts/compare_defect_models.py "표시 이름=TAG[:모델명]" … --out OUT.md \
    [--tests newtest oldtest] [--conf 0.3] [--over 0.02 0.03 0.05 0.10] [--sweep 0.10 … 0.40] [--runs RUNS] [--title 제목] [--fig-dir DIR] [--no-fig]
```

`defect_eval.sh` 가 남긴 CSV 를 TAG 로 찾아 비교 md 를 만든다.

| 인자·옵션 | 기본 | 뜻 |
|---|---|---|
| 모델 (여러 개) | (필수) | `표시 이름=TAG`. 한 CSV 에 모델이 여럿이면 `표시 이름=TAG:CSV 의 model 이름`. 첫 번째에 기준 모델(현재 1순위)을 둔다 |
| `--out` | (필수) | 만들 md 경로. 있으면 덮어쓰고, 폴더가 없으면 만든다 |
| `--tests` | `newtest oldtest` | 비교할 test 이름 (CSV 파일 이름의 `<t>`). 5클래스 모델은 `newtest fieldtest` |
| `--conf` | `0.3` | §1 미검·과검, §5, 그림의 conf (현장 rov 임계). AP50·F1 은 바뀌지 않는다 (F1 은 평가 때 conf 0.3 으로 계산된 값) |
| `--over` | `0.02 0.03 0.05 0.10` | "같은 과검에서 미검" 표의 과검 기준값 |
| `--sweep` | `0.10 0.15 … 0.40` | conf 스윕 표에 보일 conf |
| `--runs` | `~/jhw/data/SL_defects/runs` | CSV 폴더 |
| `--title` | `결함 모델 비교 — A vs B …` | md 제목 |
| `--fig-dir` | OUT 옆 `fig/` | 그림 PNG 저장 폴더 |
| `--no-fig` | 꺼짐 | 그림을 만들지 않음 |

- `--conf`·`--sweep` 값은 rates CSV 에 있는 0.05 간격 값이어야 한다. 없는 값이면 그 칸은 `-`.
- 지금 있는 TAG:

  | TAG | 모델 | test |
  |---|---|---|
  | `p23_20261108` | A — yolo26s 640 Dice, 전수 검수 part2·3 학습 (현재 1순위) | newtest, oldtest, fieldtest |
  | `p23drop_20261108` | B — A 에서 part3 의 아주 작은 spot 을 뺀 학습 | newtest, oldtest |
  | `slf_20261110` | 현장 구조 SLF-YOLO 448 재학습 | newtest, oldtest |
  | `base_20261108` | 모델 둘(`y26s_640_dice`·`y26s_640_dice_plus`) — `:모델명` 필수. `eval_agn` 이 없어 불량 유무 AP50 은 `-` | newtest |

md 구성:

| 절 | 내용 | 원본 CSV |
|---|---|---|
| 결론 | 비워 둔다 — 표를 보고 사람이 쓴다 | — |
| 비교 조건 | 모델·TAG·가중치 경로(평가 로그에서), test 별 결함/무결함 프레임·패치 수 | `eval_*.log`, `rates_agn` |
| 1. 요약 | `--conf` 에서의 불량 프레임 미검/과검, 종류 무관 AP50/F1 + 막대 그림. 모델 비교의 기준이고 4범주 단순 평균은 쓰지 않는다 | `rates_agn`, `eval`, `eval_agn` |
| 2. 같은 과검에서 미검 | `--over` 마다 프레임·패치 미검 + 미검-과검 곡선 그림. **모델 우열은 여기로 본다** | `rates_agn` |
| 3. conf 스윕 | `--sweep` 의 conf 마다 불량 유무 프레임 미검 / 과검 | `rates_agn` |
| 4. 종류별 AP50 / F1 | 종류별 인스턴스 수와 AP50 / F1 | `eval` |
| 5. 종류별 프레임 | 결함 프레임 수, 미검(클래스 일치), 미검(검출 클래스 무관), 과검, 혼동 | `rates`, `rates_anyclass` |

표 읽는 법:

- 굵은 글씨 = 그 열에서 가장 좋은 값 (미검·과검·혼동은 낮은 쪽, AP50·F1 은 높은 쪽). 값이 있는 모델이 둘 이상일 때만 표시하고, 같은 값이 여럿이면 모두 굵게.
- §2 는 conf 스윕의 (과검, 미검) 점들을 과검 기준으로 선형 보간한 값이다. 기준 과검이 스윕(conf 0.05\~0.95)에서 나온 과검 범위 밖이면 끝값을 쓰고 `†` 를 붙인다.
  `†` 값도 굵은 글씨 비교에 들어가므로 `†` 칸의 우열은 참고만 한다.
- 결과가 없는 칸은 `-`, 그림 막대는 "결과 없음". 화면 경고: 그 test 의 CSV 가 전부 없으면 `경고: … 결과 없음`, 일부만 없으면 `경고: … 에 eval_agn CSV 없음 — 그 칸은 -` 처럼 빠진 것을 알려 준다.
  test 하나에 결과가 있는 모델이 없으면 §4·§5 의 그 test 표는 빠진다.

그림 (`--fig-dir` 에 `<md 이름>_bar.png`, `<md 이름>_curves.png`):

- 막대: `--conf` 에서의 불량 유무 프레임 미검율·과검율. 모델마다 색, 진한 막대 = 첫 test, 연한 막대 = 그다음 test.
- 곡선: test × (프레임, 패치) 마다 conf 스윕의 과검(가로)-미검(세로) 곡선. 점 = `--conf`. 왼쪽 아래일수록 좋다.
  축은 conf 0.1\~0.6 부분에 맞춰 잘리고, 결과가 없는 모델은 곡선·범례에서 빠진다. 색은 7가지라 모델이 8개 이상이면 되풀이된다.
- md 안에는 참조형 이미지(`![…][fig-bar]`)로 넣고 맨 아래에 base64 data URI 를 붙인다. md 파일 하나만 옮겨도 그림이 보인다.

오류:

| 메시지 | 원인 · 처리 |
|---|---|
| `모델 인자는 이름=TAG[:모델명]` | `=` 가 빠졌다 |
| `…csv: 모델이 여럿 [...]` | 그 CSV 에 모델이 둘 이상 — `이름=TAG:모델명` 으로 고른다 |
| `…csv: model X 없음 (있는 것 [...])` | `:모델명` 이 CSV 의 model 열과 다르다 |
| `경고: …` (계속 진행) | 그 TAG 의 CSV 가 없다 — `defect_eval.sh --tests` 로 그 test 를 돌린다 |

예:

```bash
# 지금까지의 모델 넷 비교 (옛 640 Dice 는 newtest 만 있어 저번 test 칸은 -)
python scripts/compare_defect_models.py "A=p23_20261108" "SLF=slf_20261110" "B=p23drop_20261108" \
    "640 Dice=base_20261108:y26s_640_dice" --out ~/jhw/data/SL_defects/docs/defect_model_comparison_all_20261112.md
# 새 test 하나만, 과검 기준을 바꿔서 (그림은 OUT 옆 fig/ 에 생긴다)
python scripts/compare_defect_models.py "A=p23_20261108" "새=my_model_20261112" --tests newtest --over 0.03 0.05 \
    --out ~/jhw/data/SL_defects/docs/defect_model_comparison_my_model_20261112.md
```

---

## `defect_exp_summary.py` — 구성 × seed 요약

```bash
python scripts/defect_exp_summary.py --config "fn=fn_s0,fn_s1" --config "raw=raw_s0,raw_s1" --ref "p23=p23_20261211" \
    --baseline fn --tests newtest fieldtest [--runs RUNS] [--over 0.05 fieldtest=0.5] [--match-miss-to TAG] \
    [--agnostic-tests 이름 …] [--conf 0.3] [--step 0.01] [--boot 10000] [--boot-seed 0] --out FILE.md
```

같은 구성(데이터·층 등)을 seed 만 바꿔 여러 번 학습한 결과를 한 md 로 묶는다. `compare_defect_models.py` 가 모델 하나씩 비교한다면, 이것은 seed 평균과 구간으로 "차이가 우연인지" 를 본다.

| 인자·옵션 | 기본 | 뜻 |
|---|---|---|
| `--config 이름=TAG1,TAG2,…` | (여러 개) | seed 묶음. 값 = seed 별 값의 평균, 괄호 안에 seed 별 값 |
| `--ref 이름=TAG` | (여러 개) | seed 없는 참고 모델 (p23, 현장 ONNX 등) |
| `--baseline 이름` | (필수) | 부트스트랩 Δ 와 운영점 (b) 의 기준. `--config`·`--ref` 이름 중 하나 |
| `--tests` | `newtest fieldtest` | 요약할 test 이름 (파일 이름의 `<t>`) |
| `--runs` | `~/jhw/data/SL_defects/runs` | 평가 결과 폴더 |
| `--conf` | `0.3` | ①·③·⑤ 의 conf. `--step` 격자 위의 값이어야 한다 |
| `--over X [test=X …]` | `0.05` | 운영점 (a) 의 과검 상한. `test=X` 로 test 별 값 |
| `--match-miss-to TAG` | baseline | 운영점 (b) 의 목표 미검 건수를 이 TAG 의 conf 0.3 미검 건수로 (기본은 baseline 의 seed 평균) |
| `--agnostic-tests` | 없음 | 클래스별 칸을 생략할 test. 1클래스 test 는 주지 않아도 자동 생략 (아래) |
| `--step` | `0.01` | 운영점 conf 격자 간격 (덤프가 있을 때) |
| `--boot`, `--boot-seed` | `10000`, `0` | 부트스트랩 횟수·난수 seed |
| `--out` | (필수) | 만들 md |

입력 (`RUNS` 에서 TAG·test 마다 찾는다):

| 파일 | 쓰는 곳 |
|---|---|
| `frames_<t>_<TAG>.csv`, `insts_<t>_<TAG>.csv` | `defect_eval.sh --dump` 의 덤프. 있으면 모든 표와 부트스트랩을 이것으로 |
| `rates_agn_<t>_<TAG>.csv` | 덤프가 없을 때 conf 0.3 프레임 미검·과검과 운영점 (0.05 격자) |
| `eval_<t>_<TAG>.csv`, `eval_agn_<t>_<TAG>.csv` | AP50 (4범주 ALL·클래스별, 불량 유무), 덤프가 없을 때 재현율 |
| `eval_<t>_<TAG>.log` | 덤프가 없을 때 not_defect 검출 수 (conf ≥ 0.3) |

md 구성 (test 마다):

| 표 | 내용 |
|---|---|
| ① conf 0.3 프레임 | 프레임 미검·과검 (불량 유무, not_defect 검출 제외 = `rates_agn` 의 frame·ALL). `[건수/분모]` |
| ② 운영점 | (a) 과검 ≤ X 가 되는 가장 낮은 conf 의 미검과 그 conf, (b) 기준 모델과 미검 건수를 맞춘(≤ 목표) 가장 높은 conf 의 과검과 그 conf — 실결함을 같은 수만큼 잡을 때 과검 |
| ③ 인스턴스 재현율 | conf 0.3 검출과 IoU ≥ 0.5 로 짝 지어진 정답 비율. 클래스별·4범주(클래스 일치)·종류 무관 |
| ④ AP50 | 종류 무관, 클래스별(정답 수·결함 프레임 수, 20프레임 미만은 ⚠), 맨 끝에 참고로 4범주 단순 평균 |
| ⑤ not_defect 흡수 | 실결함에 겹친 not_defect 검출 수, 그중 종류 무관으로도 놓친 수, not_defect 검출이 있는 미검·무결함 프레임 수, not_defect 검출 총수 |
| 짝 부트스트랩 Δ | 구성 − baseline 의 conf 0.3 미검·과검, 운영점 (a)·(b) 차이와 95% 구간 |

표 읽는 법:

- seed 묶음 칸 = seed 평균, 괄호 = seed 별 값.
- 부트스트랩: test 의 프레임을 복원추출해 같은 표본으로 모든 모델을 다시 센다(짝). 운영점 conf 와 (b) 의 목표 건수도 표본마다 다시 고른다. 95% 구간은 백분위, `*` = 구간이 0 을 벗어남.
  **프레임만 복원추출하므로 seed 간 변동은 구간에 들어가지 않는다** — seed 차이는 괄호 안 값으로 따로 본다.
- 운영점 지표는 계단식이라 횟수가 적으면 구간 끝이 난수에 따라 흔들린다 (fieldtest 2,000회에서 ±0.01\~0.02). 그래서 기본 10,000회.
- 부트스트랩에는 baseline 과 덤프·프레임 목록이 같은 구성만 들어간다. 덤프가 없거나 프레임이 다른 구성은 그 행만 `-` 이고 표 아래에 이름과 이유가 나온다.
  `--match-miss-to` 의 덤프가 없거나 프레임이 다르면 (b) 열만 `-`. baseline 에 덤프가 없으면 부트스트랩 표 전체를 생략한다.
- 덤프가 없는 TAG 는 `rates_agn` 의 0.05 격자로 운영점을 고르고 `‡` 를 붙인다. `†` = 조건을 못 맞춰 격자 끝값을 쓴 칸.
- 1클래스 test(정답 클래스가 `defect` 하나, 예: 옛 고정식 평가셋)는 자동으로 클래스별 칸을 생략하고 종류 무관 값만 낸다 (클래스 일치 값은 모델 0번 클래스만 본 값이라 뜻이 없다).

예 (큐의 TAG 규칙대로 last.pt = NAME):

```bash
python scripts/defect_exp_summary.py --runs ~/jhw/data/SL_defects/runs \
    --config "fn=cls5_y26s_640_fn_dice_fmix_s0_20261211,cls5_y26s_640_fn_dice_fmix_s1_20261211" \
    --config "raw=cls5_y26s_640_raw_dice_fmix_s0_20261211,cls5_y26s_640_raw_dice_fmix_s1_20261211" \
    --ref "p23=p23_20261211" --baseline fn --tests newtest fieldtest fixedtest --over 0.05 fieldtest=0.5 \
    --out ~/jhw/data/SL_defects/docs/<요약>.md
```

---

## `defect_exp_queue.py` — 실험 큐

```bash
python scripts/defect_exp_queue.py JOBS.tsv [--gpus 0 1] [--runs D/runs] [--state STATE.json] [--epochs 100] [--only 이름 …] [--retry-failed] [--dry-run]
python scripts/defect_exp_queue.py REFS.tsv --eval-only [...]       # 학습 없이 평가만
python scripts/defect_exp_queue.py --status --state STATE.json      # 상태 표
python scripts/defect_exp_queue.py --drain  --state STATE.json      # 지금 작업까지만 하고 멈춤
python scripts/defect_exp_queue.py --stop   --state STATE.json      # 지금 멈춤 (학습은 다음에 --resume 으로 이어 감)
```

작업 목록의 학습을 GPU 마다 일꾼 하나로 순서대로 돌리고, 학습이 끝나면 last.pt·best.pt 를 `--dump` 로 평가한다. 파이썬 표준 라이브러리만 쓴다.

| 옵션 | 기본 | 뜻 |
|---|---|---|
| `--gpus` | `0 1` | GPU 번호(nvidia-smi). GPU 마다 일꾼 하나 |
| `--runs` | `~/jhw/data/SL_defects/runs` | run·평가 결과 폴더 (`defect_eval.sh` 에 `RUNS` 로 넘김) |
| `--state` | 작업 목록 옆 `state.json` | 상태 파일. `--status`·`--drain`·`--stop` 에도 같은 것을 준다 |
| `--epochs` | `100` | 학습 epoch |
| `--only` | 전부 | 이 name/tag 만 |
| `--retry-failed` | 꺼짐 | '실패' 작업도 다시 (학습이 끝난 작업은 평가만) |
| `--dry-run` | 꺼짐 | 할 일과 명령만 출력 (상태 파일을 바꾸지 않음) |
| `--eval-only` | 꺼짐 | 목록이 평가만 목록 |

작업 목록 (탭 구분, `#` 줄·빈 줄·첫 열이 `name`/`tag` 인 머리줄은 건너뜀):

| 종류 | 열 |
|---|---|
| 학습 | `name  data_yaml  pre  seed  tests  extra  [tests_best]` |
| 평가만 (`--eval-only`) | `tag  weights  tests  imgsz  extra_eval` |

- `pre` 는 `raw`(층 없음)·`fn`·`fn2`·`zn`. raw 가 아니면 `--pre --pre-layer <pre>` 로 학습한다.
- `tests` 는 `defect_eval.sh --tests` 값(공백 구분). `extra` 는 `train_defects.py` 에, `extra_eval` 은 `defect_eval.sh` 에 덧붙는다. 평가만 목록의 `imgsz` 를 비우면 640.
- `tests_best` 는 best.pt 평가의 test. 비우면 `tests` 와 같고, `-` 면 best.pt 평가를 하지 않는다 (val 이 test 와 같은 구성 등).

학습 레시피는 `defect_train.sh` 와 같다 (yolo26s-seg, Dice 1.0, cls-pw 0.5, mask-ratio 2, imgsz 640, batch 16). 다른 점:

| 항목 | 큐 | `defect_train.sh` |
|---|---|---|
| 조기 종료 | `--patience 0` (끔, epoch 끝까지) | patience 20 |
| 데이터 로더 | `--workers 4` | train_defects 기본 8 |
| seed | 목록의 `seed` 열 | 0 (`-- --seed N` 으로) |
| 평가 | last·best 둘 다, `--dump` | best 또는 last 하나, 덤프 없음 |
| 실행 | `lim.sh -m 20`(학습)·`-m 8`(평가), 같은 GPU 는 잠금 `train-gpuG` 공유 | 직접 (lim 은 사용자가 감쌈) |

**TAG 규칙이 `defect_train.sh` 와 반대다.**

| | last.pt | best.pt |
|---|---|---|
| 큐 | `NAME` | `NAME_best` |
| `defect_train.sh` | `NAME_last` | `NAME` |

평가만 목록은 TAG = `tag` 열. `defect_exp_summary.py` 에 넘길 때 두 규칙을 섞지 않는다.

이어 가기와 확인:

- 상태 '완료' 는 건너뛴다. '실패' 는 `--retry-failed` 일 때만 다시 한다.
- `RUNS/NAME/weights/last.pt` 가 있고 학습이 안 끝났으면 `--resume` 으로 이어 간다. 끝났으면(results.csv 의 마지막 epoch = args.yaml epochs) 평가만 한다.
- `RUNS/NAME` 폴더는 있는데 last.pt 가 없으면 `RUNS/NAME_failed_<k>` 로 옮기고 새로 시작한다 (지우지 않음).
- **batch 16 확인**: args.yaml 의 batch 가 16 이 아니거나, 로그에 첫 epoch OOM 자동 축소(`Reducing to batch=`)가 찍히면 그 학습을 끝내고(PID 로) 실패로 둔다.
- 끝의 final_eval half/float 오류는 `defect_train.sh` 처럼 무해로 통과한다.
- 같은 train 캐시를 쓰는 학습이 동시에 캐시를 만들지 않게 학습 시작은 한 번에 하나씩 한다.
- 작업마다 run 잠금(`~/.cache/defect_exp_queue/`)을 잡는다. 실행기가 강제로 죽어 학습이 고아로 남아도, 새 실행기는 그 프로세스가 끝날 때까지 기다렸다가 run 폴더를 다시 보고 할 일을 정한다.
- `--stop` 이면 돌던 작업을 '중단' 으로 두고, 다시 띄우면 이어 간다. nohup 으로 띄우면 SIGHUP(터미널 닫힘)은 무시한다.
- 상태 값: 대기 / 학습 / 평가 / 완료 / 실패 / 중단 / 건너뜀(평가만 목록의 가중치가 아직 없음 — 다시 띄우면 다시 본다).

**큐가 도는 동안 `scripts/` 의 학습·평가 스크립트와 `lim.sh` 를 고치지 않는다.** bash 는 실행 중에 파일을 읽고, 파이썬은 작업마다 새로 읽기 때문이다.
실행기는 작업을 가져갈 때마다 `train_defects.py`·`defect_train.sh`·`defect_eval.sh`·`eval_defects.py`·`defect_models.py`·`preprocess_torch.py`·`defect_losses.py`·`defect_val.py`·`defect_balance.py`·`defect_distill.py`·`defect_exp_queue.py`·`lim.sh` 의 md5 를 시작 때와 비교해,
바뀌었으면 새 작업을 받지 않고 지금 작업만 끝낸 뒤 멈춘다 (`--status` 에 표시). 고쳐야 하면 `--drain` 으로 지금 작업을 끝낸 뒤 고치고 다시 띄운다.

띄우기 (진행 로그는 `queue.out`, 작업 로그는 `RUNS/<name>.log`):

```bash
cd <작업 폴더> && setsid nohup ~/anaconda3/envs/yolo_mask_reviewer/bin/python -u ~/jhw/yolo_mask_reviewer/scripts/defect_exp_queue.py \
    jobs.tsv --gpus 0 1 --runs ~/jhw/data/SL_defects/runs --state $PWD/state.json > queue.out 2>&1 < /dev/null &
python scripts/defect_exp_queue.py --status --state <작업 폴더>/state.json
```

## 지표

| 용어 | 뜻 |
|---|---|
| 미검율 | 결함이 있는 단위 중 검출이 0건인 비율 |
| 과검율 | 결함이 없는 단위 중 검출이 1건 이상인 비율 |
| 혼동 | 다른 종류 결함만 있는 단위에 그 종류를 낸 비율 (과검에 넣지 않음) |
| 프레임 | 제품 한 장 (양·불 판정 단위). test 의 `manifest.csv` `frame` 열로 타일·패치를 묶는다 (없으면 이름 끝 `_x####_y####` 을 뗀 이름으로) |
| 패치 | 모델 입력 하나 (newtest = 640 타일, oldtest = 896 패치) |
| 불량 유무 | 종류를 묻지 않음 (`--agnostic`). 4범주 모델의 검출도 결함 하나로 본다 |
| AP50 | conf 0.001 이상 검출 전부로 계산한 마스크 IoU 0.5 기준 AP |
| P / R / F1 | conf 0.3 이상 검출을 마스크 IoU 0.5 로 맞춘 정밀도·재현율 |
