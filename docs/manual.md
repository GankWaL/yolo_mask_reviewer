# 사용 매뉴얼

설치·다른 PC 동기화는 [install.md](install.md). 데이터 규약: 원본 `labels/` 는 절대 고치지 않는다. 편집본은 `<데이터셋>/labels_reviewed/<stem>.txt`,
자동 라벨(SAM2 대표 전파·재학습 모델 재추론)은 `<데이터셋>/labels_auto/<stem>.txt`,
판정·메모·대표 여부·자동 라벨 메타는 `<데이터셋>/review_state.json` 에 쌓인다 (다시 열면 이어서 작업).
유효 라벨 우선순위: 편집본 > 자동 > 원본.

## 실행

```bash
conda activate yolo_mask_reviewer
cd ~/yolo_mask_reviewer
./run.sh                                   # 기본: ~/jhw/data/SL_under_predict
./run.sh /path/to/dataset                  # images/ labels/ 가 있는 폴더
python3 -m mask_reviewer stats  DATASET    # 검수 현황 (제품코드별 확정·자동·대표 수)
python3 -m mask_reviewer export DATASET OUT --status ok --val 0.1   # GUI 없이 내보내기
python3 -m mask_reviewer propagate DATASET [--codes A,B] [--max-exemplars 3]   # GUI 없이 SAM2 대표 전파
python3 -m mask_reviewer propagate-holes DATASET [--codes A,B] [--no-refine]   # GUI 없이 대표 구멍 전파 (정합 + SAM2 다듬기)
python3 -m mask_reviewer rescore DATASET   # 기존 자동 라벨의 원본 대비 변화량(diff) 소급 계산 (툴을 닫고 실행)
```

YOLO 학습 폴더(`images/train`, `images/val` 처럼 split 폴더로 나뉜 것, 예 `yolo26_dataset/train_class139`·`valid_class145`)도 그대로 열 수 있다 (2026-09-29).
원본 라벨은 `labels/<split>/` 에서 읽고, 고치면 편집본은 데이터셋 루트의 `labels_reviewed/` 에 저장된다 (학습 폴더의 라벨은 바뀌지 않는다).
오른쪽 정보에 그 이미지의 분할(train/val)이 보인다.

## 화면

- 왼쪽: 이미지 목록(썸네일). 제품코드·속성(편집됨/자동 라벨/대표/정제 제외/최근 학습에 사용됨/학습 모델 자동 라벨)·파일명으로 필터.
  **판정: 보류/확정/제외** 체크박스는 체크한 판정만 보여 주고 여러 개를 함께 켤 수 있다 (예: 보류+확정). 하나도 안 켜면 전체이고, 제품·속성 필터와 겹쳐 적용된다.
  **제품의 ★ 대표: 있음/없음** 체크박스는 같은 12자리 제품코드(재지정 코드 기준)에 ★ 대표가 있는/없는 이미지만 보여 주고, 제품 콤보에는 코드마다 대표 수(★n, 없으면 —)와 요약(대표 있는 제품 a/b)이 표시된다. 오른쪽 정보에도 그 제품의 대표 장수가 보인다.
  정렬은 파일명 순 / 원본과 차이 큰 순 / 자동 점수 낮은 순 / 제품 코드 순. `✔` 확정, `✖` 제외, `·` 보류, `✎` 편집본, `⟳` 자동 라벨, `★` 대표.
  썸네일은 백그라운드로 만들어 `<데이터셋>/.thumb_cache/` 에 캐시하며 `보기 → 목록 썸네일 표시` 로 끌 수 있다.
- 가운데: 이미지 + 마스크 오버레이. 휠 확대, 휠클릭(또는 Ctrl+드래그) 이동, `F` 화면 맞춤.
- 오른쪽: manifest 정보(제품, reason, conf), 인스턴스 목록, 편집 버튼, 판정 버튼, 메모.
  이미지에 적힌 제품코드가 틀렸으면 `제품코드 변경…` 으로 고친다: 데이터셋에 있는 12자리 코드를 고르거나 직접 입력, `원본으로` 로 되돌림.
  제품코드 클래스 데이터셋(아래 "클래스 = 제품코드")이면 대화상자에 **모델 추정 코드**(라벨 인스턴스의 클래스)가 같이 보이고
  `모델 추정으로` 버튼으로 바로 저장할 수 있다. 목록에는 클래스 목록의 코드(학습 안 된 것 포함)도 들어 있다.
  왼쪽 목록에서 여러 장을 선택(Shift+드래그·드래그·Shift/Ctrl+클릭)한 뒤 누르면 선택 전부에 한 번에 적용된다 (`원본으로` 는 각자 자기 원본 코드로).
  **일괄 조작** — 같은 방식으로 여러 장을 선택하면 확정 `Space`·보류 `W`·제외 `X`(판정 버튼 포함), `자동 → 현재(선택) 이미지 자동 라벨 삭제`,
  ★ 대표 해제도 선택 전부에 적용된다. 목록 우클릭 메뉴에서도 고를 수 있다. 적용 전에 장수를 확인하는 창이 뜨고, 일괄 판정은 다음 이미지로
  넘어가지 않는다. 판정 필터가 켜져 있으면 바뀐 이미지는 목록에서 빠진다. ★ 대표 지정은 라벨을 확인해야 하므로 한 장씩(`R`)만 된다.
  일괄 적용 뒤에도 선택은 남아 있어 이어서 다른 일괄 조작을 할 수 있고, `Space`·`X`·`A`/`D`·`PgUp`/`PgDn` 으로 다른 이미지로 넘어가면 선택은
  현재 한 장으로 돌아온다 (남은 선택이 다음 판정·코드 변경에 번지지 않게).
  고친 값은 `review_state.json` 의 `code` 에 저장되고(manifest.csv·파일명은 그대로) 제품 필터·정렬·대표 전파·내보내기(층화 분할, export_manifest.csv)·재검수 묶음에 모두 반영된다.

## 편집 도구

| 도구 | 키 | 동작 |
|---|---|---|
| 선택 | V | 마스크 클릭으로 인스턴스 선택 |
| 브러시 | B | 좌클릭 드래그 칠하기, 우클릭 지우기. 크기 `[` `]` 또는 Ctrl+휠. 툴바 **보정 %** 로 마우스 흔들림 보정 (아래) |
| 지우개 | E | 양쪽 버튼 모두 지우기 |
| 폴리곤 | P | 클릭으로 점 추가 → Enter / 더블클릭 / 첫 점 클릭 / 우클릭으로 닫아 채움. Ctrl+Enter 는 빼기, Backspace 점 취소, Esc 취소 |
| 완드 | M | 좌클릭: 비슷한 색 연결 영역 추가 (허용치는 툴바), 우클릭: 제거. 검정 캡·팁처럼 색이 균일한 누락 부위에 유용 |
| SAM2 | S | 좌클릭 전경 점, 우클릭 배경 점, Shift+드래그 박스 → 청록 제안 마스크. Enter 현재 인스턴스에 추가, Ctrl+Enter 빼기, Shift+Enter 교체, Backspace 마지막 점 취소, Esc 취소 |
| 꼭짓점 | T | 현재 인스턴스 외곽선을 점으로 표시. 점 드래그 이동, 변 위 클릭으로 점 추가, 점 우클릭 삭제 (놓을 때마다 마스크에 반영) |
| 자르기 | K | 마스크를 가로지르는 선을 클릭으로 찍고 Enter(우클릭·더블클릭도 확정) → 현재 인스턴스가 선 양쪽의 두 인스턴스로 나뉜다 (같은 클래스). 물체 2개가 한 마스크로 붙은 라벨용 |

**브러시 흔들림 보정** (툴바 `보정 %`, 0 = 끔, 기본 0, 값은 재실행 후에도 유지): Photoshop 의 Pulled String 방식이다. 펜 끝이 커서에
끈(자홍 선)으로 묶여 있고, 커서 주위 자홍 원(끈 길이, 100% = 화면 60px) 밖으로 나갈 때만 펜 끝이 끌려온다. 원 안의 흔들림은 칠하지 않으므로
떨림이 원 지름보다 작으면 경계가 매끈해진다. 끈 길이가 화면 기준이라 확대하면 보정이 약해지고 축소하면 세진다. 버튼을 떼면 펜 끝에서 뗀 지점까지
이어 획을 마무리한다. 흰 원(브러시 크기)은 드래그 중에는 펜 끝 위치에 그려진다. 지우개·우클릭 지우기에도 똑같이 적용된다.

**밝기 올리기** (오른쪽 "이미지 정보" 칸의 체크박스 `밝기 올리기 (U)`, 보기 메뉴·단축키 `U`, 값은 재실행 후에도 유지): 어두운 그림을 화면에서만 2.4 배 밝게 보여 준다
(255 에서 자름). 완드·SAM2·저장·내보내기는 원래 밝기 그대로 쓴다. 밝은 그림에서 켜면 하얗게 날아가므로 어두운 그림을 볼 때만 켠다.

인스턴스 연산 (현재 인스턴스 대상): 새 인스턴스 `N`, 삭제 `Del`, 다음 `Tab`, 클래스 `1`\~`9`, 마스크 비우기 `C`,
목록에서 여러 개 선택(Shift+드래그·드래그·Shift/Ctrl+클릭)하면 클래스 `1`\~`9`·**클래스 적용**·삭제 `Del` 이 선택 전부에 한 번에 적용된다 (되돌리기 한 번에 묶임),
목록에서 2개 이상 선택(Ctrl+클릭) 후 **선택 병합**(같은 물체에 박스 2개 유형), **조각 분리**(떨어진 조각을 각각 인스턴스로 — 물체 2개가 한 라벨인데 서로 떨어져 있을 때; 붙어 있으면 자르기 `K`),
**GrabCut 보정** `G`(현재 마스크를 씨앗으로 색 분리 재계산; 먼저 브러시로 대충 덮고 누르면 경계가 정리됨),
구멍 채우기, 최대 조각만, 가장자리 정리, 원본 라벨 복원. 되돌리기 Ctrl+Z / 다시 Ctrl+Shift+Z(Ctrl+Y).

**클래스를 제품코드에 맞추기** (클래스 = 제품코드 데이터셋, 2026-09-28) — 이미지의 제품코드(`제품코드 변경…` 으로 확정한 값)를 기준으로 한다.

| 버튼 | 키 | 동작 |
|---|---|---|
| 클래스 → 제품코드 | J | 모든 인스턴스의 클래스를 그 이미지의 제품코드 클래스로 바꾼다 (마스크는 그대로) |
| 제품코드 마스크만 | Q | 제품코드 클래스의 마스크가 있으면 그것만 남기고 나머지를 지운다. 없으면 화면 중앙에 가장 가까운 마스크(중앙을 덮는 것이 여럿이면 넓은 것)를 제품코드 클래스로 바꾸고 나머지를 지운다 |

| 최대 마스크만 | L | 가장 넓은 마스크 하나만 남기고 나머지 인스턴스를 지운다. 클래스는 바꾸지 않고 제품코드와 무관하다 (`최대 조각만` 은 한 인스턴스 안의 조각 정리라 다르다) |

- 한 장일 때는 화면의 인스턴스에 바로 적용되고 Ctrl+Z 로 되돌릴 수 있다 (이미지를 옮기면 편집본으로 저장).
- 왼쪽 목록에서 여러 장을 선택했으면(전체는 Ctrl+A) 선택 전부에 적용된다. 버튼·단축키·목록 우클릭 메뉴 모두 같다. 확인 창이 뜨고,
  바뀐 이미지만 `labels_reviewed/` 에 편집본으로 저장된다 (원본 `labels/`·`labels_auto/` 는 그대로, 폴리곤 좌표도 그대로). 일괄 적용은 Ctrl+Z 가 안 되며
  한 장씩 `원본 라벨 복원` 으로 되돌린다. 이미 편집본이 있던 이미지는 그 편집본이 바뀐다.
- 제품코드 클래스의 마스크가 2개 이상이면 모두 남긴다 (물체가 2개일 수 있음 — 중복이면 직접 지운다).
- 제품코드가 클래스 목록(dataset.yaml names)에 없는 이미지는 (`최대 마스크만` 을 빼고) 건너뛰고 끝에 코드별 장수를 알려 준다. 판정(확정/보류)은 바꾸지 않는다.

인스턴스가 없는 이미지에서 브러시·폴리곤·완드·SAM2 를 쓰면 툴바 클래스 콤보의 클래스로 새 인스턴스가 자동 생성된다.

권장 흐름: 누락 부위가 크면 `S` 로 점 한두 개 찍고 Enter(추가) → `T` 로 경계 꼭짓점을 당겨 다듬기 → `Space` 확정.

## 검수 판정

- `Space` 확정 + 다음, `X` 제외 + 다음, `W` 보류, `R` 대표 지정/해제. 이동 `A`/`D`, PgUp/PgDn.
  왼쪽 목록에서 여러 장을 선택했으면 `Space`/`W`/`X` 가 선택 전부에 적용된다 (확인 창, 위 "일괄 조작").
- 이미지를 옮기거나 판정하면 편집본이 자동 저장된다 (`Ctrl+S` 수동 저장).
- 마스크를 손대지 않고 확정만 해도 된다 (내보낼 때 원본 라벨을 그대로 복사).

## 관통 구멍 (2026-09-21)

YOLO-seg 폴리곤은 구멍을 직접 표현하지 못해 기존 내보내기는 바깥 윤곽만 남겼다(구멍이 채워짐). 이제 두 가지를 지원한다.

- **구멍 유지 저장·내보내기**: `파일 → 구멍 유지 저장·내보내기` 를 켜면(데이터셋 `dataset.yaml` 의 `keep_holes: true` 가 기본값)
  편집본·자동 라벨·내보내기 폴리곤이 바깥 윤곽에서 구멍 윤곽으로 폭 0 의 다리를 넣은 **한 폴리곤**으로 저장된다.
  cv2.fillPoly 와 ultralytics 학습 래스터화(짝홀 채움)가 구멍을 그대로 남긴다. 읽기는 어느 쪽 라벨이든 그대로 마스크가 된다.
  운영 모델을 채운 마스크로 유지하려면 끄고 내보낸다.
- **모델×CAD 구멍 교차(`scripts/build_holes_review.py`)**: 구멍을 남기도록 학습한 YOLO-seg 추론과 운영 yaw 매처 CAD 정합을 교차해
  확정 구멍만 뺀 라벨을 만드는 스크립트. 2026-09-22 부터 GUI 의 보조 구멍 레이어(aux 표시)·확정/모델/CAD 구멍 빼기 버튼·"구멍 불일치 큰 순"
  정렬은 **제거**했다(jhw 결정: 대표 기반 SAM2 전파와 학습 모델 재라벨로 대체). 스크립트는 남아 있고 결과 `aux/` 는 툴이 읽지 않는다.

### 구멍 있는 대표 → SAM2 전파 (`scripts/propagate_holes.py`)

대표(★)에 구멍까지 라벨했으면 같은 제품의 보류 프레임에 SAM2 쌍 전파로 구멍 있는 자동 라벨을 만든다 (GUI 의 `SAM2 대표 전파` 와
같은 전파기, 게이트와 대표 선택만 구멍용). 2026-09-21 실험: 구멍 있는 대표 6 제품 × 5장에서 30/30 장 구멍이 그대로 옮겨졌고
(바깥 IoU 0.937), 유일한 실패는 물체 2개 프레임에서 옆 물체로 번지는 점묘였다.

- 대표 선택: SAM2 객체 점수는 거의 전부 1.0 이라 변별력이 없다 → 전파 결과(채움)와 원본 라벨(채움)의 바깥 IoU 가 큰 대표 (GUI 전파도 같음).
- 게이트: 바깥 IoU ≥ 0.85, 전경 조각 ≤ 3(점묘), 대표 대비 면적비 0.4\~2.5, 구멍 수 ≤ 대표+3, 구멍 면적비 ≤ 0.6.
  통과하면 `auto-ok`(status ok), 아니면 보류에 사유 메모. 둘 다 `labels_auto/` 에 쓴다.
- `--exemplars-from DS …` 로 다른 데이터셋(예: holes_review_*)의 대표를 빌려 쓸 수 있고, `--holed-only` 면 구멍이 있는 대표만 쓴다
  (`keep_holes: false` 로 저장된 대표가 구멍 있는 대표를 밀어내지 않도록).

```bash
python scripts/propagate_holes.py ~/jhw/data/SL/holes_review_<날짜> --device cuda:0
python scripts/propagate_holes.py ~/jhw/data/SL/field_all_<날짜> --exemplars-from ~/jhw/data/SL/holes_review_<날짜> --holed-only
```

대표가 없는 제품은 `scripts/relabel_with_model.py DS --model <구멍 모델> --map-codes` 로 모델 추론을 자동 라벨로 넣는다
(`--map-codes`: 12자리 코드 클래스 모델의 검출을 obj 이름의 부품 종류로 대분류 5클래스에 맞춘다).

### 대표 구멍 전파 — 정합으로 구멍만 옮기기 (`자동 → 대표 구멍 전파…`, Ctrl+Shift+P, 2026-10-02)

바깥 윤곽은 이미 검수된 프레임에서 **구멍만** 다시 뚫을 때 쓴다 (`recheck_holes_20261002` 같은 구멍 재검수 폴더). SAM2 영상 전파는
1024 입력의 저해상 로짓을 거쳐 수십 px 구멍이 뭉개지므로, 여기서는 SAM2 에 기대지 않고 대표를 **기하 정합**해 구멍을 옮긴다
(`mask_reviewer/holes.py`, CLI `python -m mask_reviewer propagate-holes DS`).

1. 대표(★) 인스턴스(구멍 채움)를 대상 인스턴스(현재 라벨, 구멍 채움)에 회전·배율·이동(유사변환)으로 정합한다 — 마스크 IoU 최대.
   5° 전수 탐색(반해상도) 뒤 각도·이동·배율을 미세 조정한다 (장당 약 0.1초). 같은 클래스의 대표 인스턴스 중 정합 IoU 가 가장 큰 것을 쓴다.
2. 정합된 대표의 구멍을 대상 안으로 옮긴다. **대상의 기존 구멍은 버리고 대표 기준으로 다시 뚫는다**. 바깥 윤곽은 그대로다.
   대표에 같은 클래스 인스턴스가 없는 대상 인스턴스(none 등)는 손대지 않는다.
3. (기본 켬) 구멍마다 대상 이미지의 작은 창을 잘라 SAM2 이미지 예측기(박스 + 중심점)로 경계를 다듬는다. 창을 자르면 작은 구멍도
   1024 입력에서 크게 보인다. 다듬은 결과가 옮긴 구멍과 IoU 0.3 미만이거나 면적비가 0.4\~2.5 를 벗어나면 옮긴 구멍을 그대로 둔다.
   다이얼로그의 체크를 끄거나 CLI `--no-refine` 으로 생략할 수 있다.

결과는 `labels_auto/` 에 쓰고(`keep_holes` 다리 폴리곤) **판정은 보류 그대로** 둔다. state 에 `auto.source = holes-align`,
`auto.score` = 정합 IoU(인스턴스 최소), `cross_iou`, `holes`(인스턴스별 구멍 수), 메모 `auto holes-align iou=… holes=[…] refined=k/n`.
정합 IoU 가 0.85 미만이면 메모에 `align-low` 가 붙는다 (뒤집힌 제품·다른 자세). 목록 정렬 "자동 점수 낮은 순" 으로 그런 장부터 본다.
대상은 SAM2 대표 전파와 같다 (보류이고 편집본·대표가 아닌 프레임). 대표는 상태와 무관하게 ★ 전부를 쓰므로 **대표를 먼저 검수해 구멍을
확정한 뒤** 실행한다.

2026-10-02 검증 (recheck_holes_20261002, 대표 train_class137 ★, 기존 라벨 구멍 수가 최빈값과 같은 프레임 202 인스턴스): 정합 IoU
평균 0.98 (최소 0.66, 뒤집힌 1장), 옮긴 구멍과 기존 라벨 구멍의 IoU 중앙값 0.93 (다듬기 전 0.925). 구멍 수가 다른 경우는 대부분
기존 라벨에 빠진 작은 구멍이 새로 뚫린 것이었다. 속도는 장당 약 1.3초(다듬기 포함, RTX PRO 5000).

**구멍 재검수 흐름** (`recheck_holes_20261002`):

```bash
# 1. 학습·검증 폴더의 ★ 대표를 재검수 폴더에 표시(없으면 이미지·라벨·manifest 행 추가) — 대표 없는 코드는 끝에 출력
python scripts/add_exemplars_to_review.py ~/jhw/data/SL/yolo26_dataset/recheck_holes_20261002 \
    --from ~/jhw/data/SL/yolo26_dataset/train_class137 ~/jhw/data/SL/yolo26_dataset/valid_class130
# 2. 검수 PC: 필터 "대표" 로 ★ 프레임부터 구멍을 확정 (대표 없는 코드는 잘 맞는 장을 R 로 지정)
# 3. 검수 PC: 자동 → 대표 구멍 전파… (Ctrl+Shift+P) → 나머지 프레임을 자동 라벨 보고 확정
```

대표가 이미 폴더에 있으면 state 에 ★ 만 켜고 메모 앞에 `★ 대표(<출처>) 먼저 검수` 를 붙인다 (판정은 그대로).

### 제품 코드 자동 재배열 (`scripts/reassign_codes.py`)

현장 json 의 제품 코드가 틀린 프레임을 찾아 고친다. 두 근거를 쓴다.

- ① 기준 프레임: 사람이 코드를 확정한 프레임(state 의 `code`, ★ 대표, 사람 ok)을 `--anchors DS …` 에서 모아 DINOv2 ViT-S/14
  물체 크롭 임베딩으로 가장 닮은 기준의 코드 A 를 찾는다. 기준끼리의 LOO 정확도 92% (2026-09-21, 913장 77코드). 1위 코드와
  2위 코드의 유사도 차이(`--margin` 0.05)가 작으면 기준이 없는 제품으로 보고 바꾸지 않는다.
- ② CAD 정합: 라벨 대분류와 같은 obj 전부를 운영 yaw 매처(캐시 전용, coarse 10°)로 정합해 점수 상위 3개를 기록한다.
- 판정: A == 현재 → confirmed. A ≠ 현재이고 margin 충분하고 CAD 가 A 를 현재보다 못하게 보지 않으면 → A 로 변경. CAD 가
  현재를 강하게 지지하면 유지 + conflict. `UNKNOWN_*` 프레임은 CAD 상위 3개와 fitness 문턱 통과 여부로 obj 존재를 판단한다.
- 결과는 `TARGET/reassign_report.csv`(stem, cur, anchor, sim, margin, cad top3, decision, new_code, flags). **코드 자동 반영은 기본
  금지**다 — 검수 후 안 바뀐 코드는 사람이 맞다고 본 것이고 문제 있는 제품은 제외로 처리하므로(2026-09-22). `--apply`/`--apply-report`
  는 `--force` 를 함께 줄 때만 동작하고, 그때도 사람이 바꾼 프레임은 건드리지 않는다. `push-ref` 의 3자 병합도 코드는 항상 검수 PC 값을 쓴다.
- 부모가 CUDA 를 초기화한 뒤 fork 하면 워커가 멈추므로 CAD 정합 풀은 spawn 으로 만든다. 3,600장 × 후보 88개에 16 워커로 약 1시간.

### 검수 PC 와 상태 주고받기 — 사람 판정 보호 (`review_sync.sh pull-ref/push-ref`, `merge_review_state.py`)

자동 처리(전파·재라벨·재배열) 전에 `pull-ref <이름>` 으로 검수 PC 상태를 가져오면 `review_state.json.pulled` 스냅샷이 남는다.
`push-ref <이름>` 은 보내기 전에 검수 PC 의 현재 상태를 다시 받아 3자 병합한다: 그 사이 사람이 바꾼 stem(status·code·★·메모)은
원격 것을 그대로 두고 자동 필드(auto·cross_iou·holes)만 얹는다. 어느 쪽이든 **제외(reject)인 stem 은 reject 로 남는다** — 자동
처리가 제외를 되살리지 않는다. 전파(`propagate_holes.py`, GUI 전파)도 보류 프레임만 대상으로 하고 reject 는 건드리지 않는다.

### 학습 데이터셋 정제 (`scripts/refine_dataset.py`, 2026-09-22)

제품이 **중앙 부근에 온전히, 단독으로** 있는 프레임만 학습에 쓴다. 프레임마다 유효 라벨의 가장 큰 인스턴스로 잰다
(none 인스턴스는 빼고 본다 — 가장자리 조각이 none 으로 라벨된 프레임은 `multi` 가 아니다, 2026-10-06).

- `multi` 라벨 인스턴스 2개 이상 · `border` 마스크가 크롭 경계(3px)에 20px 이상 닿음 · `partial` 경계 띠(6px)에 닿으면서 면적이
  같은 코드의 온전한 프레임 중앙값의 95% 미만 · `offcenter` 마스크 중심이 화면 중심에서 폭·높이의 25% 밖 ·
  `neighbor` 현장 YOLO(conf 0.1) 재검출에서 라벨과 안 겹치는 물체, 또는 벨트색(녹색 H 18\~75, S·V 중간)이 아닌 전경 덩어리
  (2,500px 이상, 라벨 15px 밖·벨트 중앙 띠 15\~85% 안 — 가장자리에 잘린 이웃 제품도 잡힘, 제품 그림자는 뺌).
- 면적 비율만으로는 자세(yaw)가 달라 정상 프레임까지 걸리므로 경계에 닿을 때만 쓴다. 벨트색은 조명 때문에 위치마다 달라
  통계 대신 고정 임계값을 쓴다.
- 결과 `refine_report.csv`. `--apply` 면 state 에 `train_exclude`·`refine_reasons` 를 쓴다(판정은 그대로). 내보내기는 `train_exclude`
  프레임을 기본으로 건너뛰고(`--keep-excluded` 로 포함), 목록 필터 `정제 제외(학습 미사용)` 로 툴에서 볼 수 있다.
- **어느 프레임이 학습에 들어갔는지**: 내보내기에 `--round <이름>` 을 주면(예 `codes_y26x_refined_20260922`) 내보낸 프레임의 state 에
  `train_round`·`train_split`(train/val)이 남고, 목록 필터 `최근 학습에 사용됨` 과 오른쪽 정보의 "학습 사용: …" 으로 구별된다.
  학습 뒤 보류 프레임을 그 모델로 재라벨한 것은 필터 `학습 모델 자동 라벨(보류)`(자동 라벨 출처 `yolo:*` 이고 보류)로 모아 본다.
  2026-09-22 field_data_hole_all: 5,357장 중 통과 3,559(이웃 1,793·중앙 이탈 34·경계 18·복수 3 제외).

### 여러 검수 데이터셋 모으기 (`scripts/gather_datasets.py`)

`--out OUT SRC …` 로 검수 데이터셋들을 하나로 합친다: 이미지 하드링크, **유효 라벨(편집본 > 자동 > 원본)을 원본 라벨로**, 재지정
코드·판정·대표·자동 라벨 메타를 state 에 유지, `aux/` 복사, manifest 에 source·code·status·label_src·has_holes. 같은 stem 이
여러 SRC 에 있으면 앞의 SRC 가 이기고 `--prefix` 면 SRC 이름을 붙여 모두 남긴다. YOLO 폴더(images/<split>)도 SRC 로 받는다.

### rov 인식기 기록 → 검수 데이터셋 (`scripts/import_rov_record.py`, 2026-11-12)

rov vision_tasker 가 남기는 인식기 기록(`build/record/recognizer` 의 `rgb/<stem>.png` 원본 프레임 + `meta/<stem>.yaml`)을 제품코드 325 클래스 검수 데이터셋으로 만든다.
기록을 이 PC 로 복사한 뒤 돌린다 (hub 도커 로그 `docker logs -t <hub 컨테이너>` 도 함께 받으면 피킹 실패 물체를 표시한다).

```
CUDA_DEVICE_ORDER=PCI_BUS_ID python scripts/import_rov_record.py RECORD_DIR --out OUT [--hub-log HUB.log] [--roi X Y W H] [--append]
```

- 이미지: `--roi`(기본 사무실 인식기 `segment_yolo.yaml` 의 crop_rect 668 245 576 577) 로 자른 크롭. 런타임 crop_rect 가 다르면 맞춰 준다.
- 마스크: `--seg-model`(기본 `yolo26s_best_20261016_aug`, imgsz 1024) 검출, none 검출은 none. 구멍 유지.
- 코드: rov 가 정상(state 0)으로 낸 코드가 프레임 코드다. 인식 실패 프레임(state ≠ 0)은 rov 분류기 1순위(`raw_class_name`) > `--code-model` > 가장 흔한 rov 코드 순으로 추정하고
  review_state 메모에 `코드 추정 — 확인 필요` 를 남긴다. 검수자가 `제품코드 변경…` → `클래스 → 제품코드` 로 확정한다.
- manifest 의 `rov_category`: ok · rec_signature_mismatch(219023) · rec_novel(211120) · hub_pick_failed · hub_yaw_skip. 전부 보류로 들어간다.
- 같은 기록 폴더에 새 프레임이 쌓이면 `--append` 로 없는 stem 만 더한다.
- rov 는 결과를 낸 프레임만 기록하므로 검출 자체를 놓친 프레임은 들어오지 않는다.

검수가 끝나면 `scripts/make_office_trainval.py` 로 확정 프레임을 학습·검증 폴더로 나눈다. 같은 물체가 연이어 찍히므로 검증은
`--val-blocks <PC>:<YYYYMMDD_HH>` 로 고른 촬영 묶음을 통째로 뗀다. 라벨 규칙은 `cap_per_code.py` 와 같다 (가장자리 작은 제품 none, 검증은 같은 코드 중복 제거).
결과 폴더의 `sort5_combined.yaml` 은 기존 학습(`train_class159/sort5`) + 사무실 train, 고정 검증(`valid_class163/sort5`) + 사무실 val 을 묶은 학습용 yaml 이다.

```
python scripts/make_office_trainval.py REVIEW_DS --out ~/jhw/data/SL/yolo26_dataset/office_rov_<날짜> --val-blocks 195:20261112_12 201:20261112_16 ...
```

특정 제품코드의 학습 프레임을 다른 검수 데이터셋의 프레임으로 바꿀 때는 `scripts/replace_codes_in_train.py` 를 쓴다 (2026-11-12, MQ4 HSG 4종 교체).
`--base` 5클래스 학습 폴더들에서 `--codes` 프레임을 빼고, `--add-ds` 의 같은 코드 프레임을 코드당 `--cap`(60) 장 외형 다양성(DINO) 으로 골라 넣는다.
결과는 이미지 경로 목록 `train_list.txt` 와 그것을 train 으로 쓰는 `sort5_combined.yaml`, 상한에서 빠진 프레임 `heldout/`(추가 평가용)이다.
기본은 확정(ok) 프레임만, `--allow-pending` 이면 보류도 넣는다.

```
python scripts/replace_codes_in_train.py --codes 10H231000NT9 10H232000NT9 10H241000NT9 10H242000NT9 \
    --add-ds ~/jhw/data/SL/mq4_hsg_review_20261111 --allow-pending --out ~/jhw/data/SL/yolo26_dataset/mq4_hsg_60_20261112 \
    --base ~/jhw/data/SL/yolo26_dataset/{train_class159,office_rov_20261112}/sort5 \
    --val ~/jhw/data/SL/yolo26_dataset/{valid_class163,office_rov_20261112}/sort5/images/val
```

### 클래스 인덱스 마스크(결함 라벨링 도구) → 검수 데이터셋 (`scripts/import_mask_dataset.py`, 2026-10-16)

Workspace 라벨링 도구(`Workspace/AI/labeling_tool`)가 만든 결함 데이터(`images/` + `masks/<stem>.png`, 픽셀값 v = 클래스 v-1)를
이 툴이 여는 데이터셋(images/ labels/ manifest.csv dataset.yaml)으로 바꾼다. 클래스 이름은 `defect.yaml`(`classes:`)에서 읽고
(0 dirt, 1 scratch, 2 waterstain, 3 waterflow, 4 blackdot, 5 stain, 6 edgecrack), 같은 클래스라도 떨어진 조각(8-연결)은 각각
한 인스턴스로 만든다(16px² 미만 조각은 버림). 이미지는 하드링크(`--copy` 면 복사), 원본 폴더는 건드리지 않는다. 마스크가 빈 프레임도
빈 라벨로 들어간다. manifest 에 source(날짜 폴더)·labeler(파일명의 작업자)·classes·mask_src 를 남긴다. 제품코드는 없으므로 변환 직후에는
제품 필터에 `(없음)` 하나만 보인다 → 아래 `code_by_class.py` 로 클래스별 묶음을 넣는다.

```bash
python scripts/import_mask_dataset.py --out ~/jhw/data/SL_defects/relabeling_20251219_20260106 \
    --names ~/Workspace/AI/labeling_tool/defect.yaml  ~/Workspace/.data/1_SL/RELABELING/{251219/imageSrc_defect,251222/imageSrc_defect,251223,251224,260105,260106}
```

2026-10-16 `SL_defects/relabeling_20251219_20260106`: 4,274장(빈 마스크 1,416), 인스턴스 4,437. 라벨을 다시 그려 원본 마스크와 비교한 IoU 0.98(최소 0.93).
검수 PC 로는 `REVIEW_DATA='~/jhw/data/SL_defects' scripts/review_sync.sh push-bundle <데이터셋>` 으로 보낸다 (검수 PC `~/jhw/data/SL_defects/<이름>`,
dataset.yaml path 자동 갱신). 검수 결과를 가져올 때도 같은 `REVIEW_DATA` 로 `pull-bundle <이름>` 을 쓴다.

### 결함 데이터셋을 클래스별로 모아 보기 (`scripts/code_by_class.py`, 2026-10-19)

제품코드 데이터셋에서 제품 필터로 제품별로 보던 것처럼, 결함 데이터셋은 **manifest.csv 의 `code` 를 프레임의 결함 클래스로 채워** 제품
필터·정렬·내보내기 그룹을 클래스별 묶음으로 쓴다. 클래스가 하나면 그 이름(`dirt`), 둘 이상이면 id 순으로 `+` 로 잇고(`dirt+waterstain`),
라벨이 없으면 `no_defect`. review_state.json 에서 검수자가 고친 code 는 건드리지 않는다. 라벨을 고친 뒤 다시 돌리면 묶음이 갱신된다.

```bash
python scripts/code_by_class.py ~/jhw/data/SL_defects/relabeling_20251219_20260106 [--dry-run]
```

### 결함 데이터셋 → rov 패치 크기 데이터셋 (`scripts/make_defect_patches.py`, 2026-10-19)

현장 rov 의 결함 검출기(robot_tasker `defect_detector_pipeline`: preprocess → masking → crop → detection → merge)는 전체 프레임이
아니라 **제품 패턴 마스크 위를 896×896 패치로 잘라** 검출 모델(입력 448×448)에 넣는다. 전체 프레임(2856×2848) 데이터셋을 그 패치 단위로
다시 만든다 — 로봇 PC `~/rov-deploy/config/tasker/robot_tasker/defect_detector/*.yaml` 과 `rov/src/libs/vision/app/src/block/{masking,crop}_block.cpp`
를 그대로 옮긴 것이다:

1. masking: 프레임을 544×544 letterbox(우/하단 0 패딩, 1/255)로 마스킹 모델 ONNX 에 넣어 패턴 인스턴스 마스크를 얻는다 (conf 0.25, NMS 0.7,
   마스크 임계 0.2). 모델은 `~/Workspace/Modules/rov/.../test/defect_detector/resource/model/masking_model.onnx` — 로봇 PC 배포본과 md5 가 같다
   (`dataset.yaml` 의 `patch.masking_onnx_md5`). CPU onnxruntime 으로 돌아 GPU 가 필요 없다 (4,274장 약 3분).
2. crop: 인스턴스 bbox ± 30px 를 896 창·stride 448 로 타일링해 창 안 마스크 비율 10% 이상인 위치만 남긴다 (`crop_block.cpp FindCropPositions`
   과 같은 규칙: 마지막 열·행은 끝에 붙이고, 영역이 창보다 작으면 창 크기로 늘림). 같은 위치는 한 번만.
3. 라벨 폴리곤은 패치 창으로 잘라 패치 좌표로 다시 쓴다. 마스킹이 아무것도 못 찾은 프레임에 라벨이 있으면 라벨 합집합을 인스턴스로 써서
   자른다(`mask_src=labels`, `--no-fallback` 으로 끔).

패치 이름은 `<프레임 stem>_x<좌상단 x>_y<좌상단 y>.png` (새 파일, 하드링크 아님). manifest 의 `code` 는 `code_by_class.py` 와 같은 클래스 묶음이라
제품 필터로 클래스별로 본다. `frames.csv` 에 프레임별 마스킹 인스턴스 수·패치 수·패치에 못 들어간 라벨 인스턴스(`lost`, 패턴 마스크 밖 결함)를
남긴다. 학습은 이 폴더를 `imgsz=448` 로 쓰면 런타임 입력과 같다.

```bash
python scripts/make_defect_patches.py ~/jhw/data/SL_defects/relabeling_20251219_20260106 \
    --out ~/jhw/data/SL_defects/relabeling_20251219_20260106_patch896 [--dry-run] [--limit N]
```

2026-10-19 `relabeling_20251219_20260106_patch896`: 4,274 프레임 → 27,934 패치(프레임당 6.5, 라벨 있는 패치 10,572, 인스턴스 14,366), 7.5GB.
마스킹 실패 42장·창 미달 9장은 전부 라벨 없는 프레임이라 패치가 없고, 라벨 인스턴스 4,437 중 7개(scratch 6·dirt 1)가 패턴 마스크 밖이라 빠졌다.

### 고정 검수(테스트)셋 분리 (`scripts/subset_dataset.py`, 2026-10-19)

프레임 stem 목록으로 데이터셋의 부분집합(`--exclude` 면 나머지)을 새 폴더로 만든다. 이미지 하드링크, 라벨·manifest 복사, review_state.json 은
해당 stem 만. 패치 데이터셋(manifest `frame` 열)에도 같은 **프레임** 목록을 주면 그 프레임의 패치가 모두 따라간다.

```bash
python scripts/subset_dataset.py DS --stems FRAMES.txt --out OUT             # 목록 프레임만 (고정 검수셋)
python scripts/subset_dataset.py DS --stems FRAMES.txt --out OUT --exclude   # 목록을 뺀 나머지 (학습셋)
python scripts/subset_dataset.py DS --stems PATCHES.txt --out OUT --exclude --by-patch   # 패치 데이터셋에서 패치 stem 단위로 (특정 클래스가 든 패치 빼기 등)
```

`--by-patch` 는 패치 데이터셋에서 목록을 프레임이 아니라 **패치** stem 으로 본다. 2026-10-20 edgecrack 라벨이 든 학습 패치 693장을 뺀
`SL_defects/train_patch896_20251219_20260106_noec` 를 이렇게 만들었다 (목록 `train_patch896_20251219_20260106_edgecrack_patches.txt`).

2026-10-19 `SL_defects/test_fixed_20251222_20251224`(+`_patch896`): NAS `1_DefectDetection/TestDataset/SEGMENTATION_TEST.zip` 의 프레임 1,746장을
고정 검수셋으로 삼았다. 그 프레임은 모두 `relabeling_20251219_20260106` 안에 있어 거기서 분리했고(라벨은 같은 RELABELING 마스크, NAS 패치 라벨과 IoU 0.99),
패치는 rov 방식으로 자른 `relabeling_…_patch896` 에서 같은 프레임만 뽑았다 (NAS zip 의 896 패치는 stride 약 128 의 옛 방식이라 쓰지 않음).

### 전처리(밝기·줄무늬 정규화) 사본 만들기 (`scripts/preprocess_dataset.py`, 2026-10-20)

검수·학습 데이터셋의 이미지에 v5 전처리(국소 z-score + 줄무늬 방향 top-hat/black-hat, 패턴 밖은 hat 없이 약한 정규화)를 적용한 사본 폴더를 만든다.
`--overwrite` 는 기존 출력을 새 파일로 다시 만든다(하드링크로 파생된 폴더는 다시 연결해야 함). 라벨·manifest·dataset.yaml 은
복사하므로 검수 툴에서 그대로 열리고, 고친 라벨 파일은 원본 폴더로 복사해 되돌린다. 이미지는 새 파일(하드링크 아님).

```bash
python scripts/preprocess_dataset.py DS --out OUT                # 흑백 한 장 (육안 검수용): 128 + 40·z + 60·(top-hat − black-hat)
python scripts/preprocess_dataset.py DS --out OUT --mode 3ch     # B=top-hat, G=z-score, R=black-hat (학습 입력용)
```

설계 근거와 수치는 `SL_defects/docs/label_criteria_analysis_20261020.md` §5c(v3). 2026-10-20 `SL_defects/relabeling_20251219_20260106_noec_pp`(프레임)·
`relabeling_20251219_20260106_patch896_noec_pp`(패치) 를 이렇게 만들었다.

v5(2026-10-21): v3 의 임계값 유효마스크(변조 ≥ 잡음 2.5배) + 볼록 껍질을 없애고, 변조 비율(국소 std / 센서잡음)을 `r0`(1.5)→0, `r1`(4)→1 로 편 **연속 패턴 가중 w** 로
바꿨다(패턴에 둘러싸인 구멍은 w=1, σ25 블러). 잡음 바닥은 w 로 `outside_floor`(6σ) ↔ `inside_floor`(2σ) 를 보간하고 hat 에는 w 를 곱한다. 이유: 껍질이 제품 옆 배경을
끌어들여 잡음 알갱이 덩어리와 매끈한 밖 사이에 날카로운 경계가 생기고, 대비가 약한 패치에서는 임계값 때문에 패턴 조각 사이에 "벽"이 남아 검수에서 오탐 원인으로
지적됐다. 표본 300 패치의 출력 알갱이(고주파 절대값 평균)는 v3 안 7.0 / 껍질 보완 7.2 / 밖 1.8 → v5 패턴 6.5 / 밖 3.9. 파라미터는 `PREPROCESS_PARAMS`.

### 모양 기준 4범주 재매핑·범주별 검수 폴더 (`scripts/split_by_category.py`, 2026-10-20)

결함 데이터셋의 7클래스 라벨을 4범주(0 spot = dirt + 작은 blackdot, 1 waterstain, 2 scratch, 3 streak = waterflow + 큰 blackdot; blackdot 은 긴변 `--blackdot-split`
px 기준, 기본 60)로 다시 매긴 **마스터**를 만들고, 마스터를 `0_no_defect / 1_spot / 2_waterstain / 3_scratch / 4_streak / 5_mixed(둘 이상)` 로 겹치지 않게 나눈다.
각 폴더는 검수 툴에서 그대로 열린다(이미지 하드링크, 라벨 복사, manifest `code` = 범주 묶음).

```bash
python scripts/split_by_category.py DS --out MASTER --groups GROUPS            # 재매핑 + 분할
python scripts/split_by_category.py --merge-back GROUPS --out MASTER           # 그룹의 labels_reviewed/·labels_auto/·review_state.json 을 마스터로 (바뀐 것만)
```

2026-10-20 `SL_defects/relabeling_20251219_20260106_patch896_noec_pp_4cat`(마스터)·`…_4cat_groups/` 를 이렇게 만들었다. 구성은 `SL_defects/README.md`.

### 결함 라벨 기준표 적용 (`scripts/apply_label_criteria.py`, 2026-10-21)

4범주 마스터(`…_pp_4cat`)에 기준표 `SL_defects/docs/label_criteria_20261021.md` 를 적용해 새 마스터와 확인용 검수 폴더를 만든다. waterstain 은 육안 라벨을 유지하고,
그 밖은 수치 규칙으로 옮긴다: 길쭉함 ≥ 3 이고 두께 ≤ 18px → scratch, 길쭉함 ≥ 3 이고 두꺼움 → streak, 긴변 > 60px → streak, 나머지 spot. 패턴 밖(v5 패턴 가중
w ≥ 0.1 픽셀이 폴리곤 안에 없음)은 삭제, scratch 조각은 10px 이내면 병합. 두께는 최소 외접 사각형 짧은변과 거리변환 최대 반경×2 중 작은 값(꺾인 가는 선 보호). 개별 지시는
`--override CSV(patch,from,to,note)`, `to=recheck` 면 라벨을 두고 `4_recheck` 로.

```bash
python scripts/apply_label_criteria.py MASTER --orig ORIG_PATCH_DS --out MASTER_v2 [--override overrides.csv] [--thick 18 --elong 3 --big 60 --min-area 0 --gap 10 --w-thresh 0.1]
```

출력: `MASTER_v2/`(images 하드링크, labels/, manifest `changed` 열, `changes.csv`, dataset.yaml `criteria:`)와 `MASTER_v2_review/{1_reassigned,2_merged,3_deleted,4_recheck}`.
`3_deleted` 의 라벨은 삭제 대상 인스턴스만(옛 범주)이라 검수 툴에서 확정(ok)=삭제 동의, 보류=유지로 본다. 기준 수치를 바꾸면 원래 마스터에 다시 돌린다 (v2 제자리 수정 금지).

### 검수 결과 합치기 + 학습/검증 분할 (`scripts/make_defect_trainval.py`, 2026-10-22)

기준 적용 마스터(v2)에 확인 검수 폴더(`…_v2_review`)의 결과를 합쳐 최종 마스터를 만들고, 촬영 묶음(프레임 stem 에서 끝 두 토큰을 뺀 것) 단위로 train/valid(/test) 를 나눈다.
이미지는 `--orig` 의 **원본 패치**를 하드링크하고 라벨은 복사한다. 제외(reject)는 `--reject exclude`(기본, 패치를 분할에서 뺌·`train_exclude=1`) 또는 `revert`(규칙 적용 전 라벨로),
3_deleted 의 제외는 `--deleted-reject agree`(기본, 삭제 그대로) 또는 `exclude`. `--test-frames` 프레임은 `--test exclude`(기본) 면 test 폴더로만 간다.

```bash
python scripts/make_defect_trainval.py V2 --review V2_review --old OLD_MASTER --orig ORIG_PATCH_DS --out-master FINAL --out-root ROOT --name NAME \
    --test-frames test_frames.txt [--val-frac 0.15 --seed 0]
```

### 조건부 재검수 폴더 (`scripts/collect_review_subset.py`, 2026-10-22)

범주·긴변·면적·길쭉함 조건에 맞는 인스턴스가 든 패치만 모아 검수 툴용 폴더를 만든다 (라벨은 패치 전체, 이미지는 `--images-from` 의 하드링크 — 전처리본을 주면 그 이미지로 검수).
검수 뒤 `--apply` 로 `labels_reviewed/` 를 원본 데이터셋의 `labels/` 에 복사하고 review_state 를 합친다.

```bash
python scripts/collect_review_subset.py DS --out OUT --cat spot --min-maxside 40 --images-from PP_DS --tag spot_big
python scripts/collect_review_subset.py DS --apply OUT
```

### 전수 검수 N 인 분담 폴더 (`scripts/split_review_parts.py`, 2026-10-28)

검수 데이터셋 전체를 N 등분한 검수 폴더 `OUT/part1..N` 을 만든다. **프레임 단위**(manifest `frame`)로 나누고, 프레임의 클래스 묶음별로 섞어 패치 수가 가장 적은 부분에
돌아가며 배정하므로 부분마다 패치 수·클래스 구성이 비슷하다. 각 part 는 images(`--images-from` 의 하드링크, 전처리본을 주면 그 이미지로 검수) + labels(복사) +
manifest(`part` 열) + dataset.yaml(names 는 DS 의 것 그대로 — 4범주·5클래스) + 빈 review_state.json 으로, 툴이 그대로 연다. `OUT/parts.csv` 에 stem → part.

```bash
python scripts/split_review_parts.py DS --out OUT --parts 3 [--images-from PP_DS] [--seed 0]
python scripts/split_review_parts.py DS --apply OUT     # part*/labels_reviewed → DS/labels (바뀐 것만), review_state 합침 (collect_review_subset.apply)
```

2026-10-28 `SL_defects/review_fullwin_20261028_parts`: 창 데이터셋(`make_review_windows.py`) 8,459 창 / 7,974 프레임 → 3 × 약 2,820 창 (구성은 `SL_defects/README.md`).

### 전수 검수 부분 폴더 결과를 기준표대로 모으기 (`scripts/merge_review_parts.py`, 2026-11-06, 기준표 12-09 판·5클래스 반영)

`split_review_parts.py` 의 part 폴더들(labels/·labels_reviewed/·review_state.json)을 결함 라벨 기준표(`SL_defects/docs/label_criteria_20261209.md`, 11-23 판에서 최소 면적만 없앤 판)에 맞춰 세 폴더로 모은다.
`split_review_parts.py --apply` 와 달리 전체 폴더를 제자리 수정하지 않고 새 폴더를 만든다.
part 는 같은 형식의 검수 폴더면 된다 (예: `field_nd_review_20261207` 의 6개 폴더). 클래스 이름은 part 의 `dataset.yaml` names 에서 읽는다 — 4범주나 5클래스(4 = `not_defect`)여야 하고, 섞이면 5클래스로 쓴다.

| 출력 | 창 | 하는 일 |
|---|---|---|
| `--out` | 판정 ok·reject | manifest 에 `status`·`train_exclude`(ok 가 아니면 1)·`edited`. ok 창에 수치 규칙: 패턴 밖(`--raw` 원본 프레임으로 w 계산) 삭제(면적 하한은 `--min-area`, 기본 0 = 없음), 긴변 `--ws-min`(기본 20px, 원본 px) 미만 waterstain 은 spot 으로 보고 재배정, spot·scratch 재배정(길쭉함 3·두께 18·긴변 60, 원본 px), 검수자가 다시 그리지 않은 waterstain·streak 에 `--margin`(기본 1.5 창 px) 여유. 바뀐 것은 `changes.csv` |
| `--hold` | 보류·판정 없음 (툴에서 보류로 보임) | 부분 폴더의 labels/·labels_reviewed/·review_state 를 그대로 옮긴 검수 폴더. 학습 제외 |
| `--recheck` | out 의 ok 창 중 눈으로 정할 것 | `code` = `chk_streak_small`(길쭉하지 않고 긴변 60px 이하인 streak: 경계선 위·흐린 덩어리인지, 무늬가 보이는 waterstain 인지, 또렷한 점인지 / 길쭉하고 가는 streak: 경계선 위인지 scratch 인지) / `chk_ws_from_streak`(검수자가 streak→waterstain: 경계선 위인지, 아니면 무늬가 보이는지) / `chk_edge`(streak 이 아닌데 밝은 경계선에 닿은 것: 기준표 §2.1 의 경계선 위인지 — 선 모양이 바뀌었거나 선을 따라 붙어 이어짐, 가로지르는 긁힘은 제외; `--raw` 를 줄 때만, `chk_ws_from_streak` 로 이미 묻는 인스턴스는 제외) / `chk_dup_class`(같은 창 합치기에서 같은 자국의 클래스가 part 마다 다른 것: 남길 창의 클래스로 두었으니 맞는 클래스로 고친다), 메모 = 창 px 위치·질문, 상태 보류. 한 창에 여러 종류면 `code` 는 첫 번째 것 |

검수자가 다시 그렸는지는 원래 라벨을 툴 저장과 같은 방식(마스크 → 폴리곤, eps 0.7)으로 왕복한 것과 IoU ≥ 0.95 인지로 본다.
streak 은 눈으로 정하는 범주(경계선 위 결함, 무늬 없는 흐린 덩어리)가 있어 수치로 바꾸지 않는다.
무늬 판정 하한(`--ws-min`)은 여유를 더하기 전 폴리곤의 긴변으로 잰다. 통합본 라벨에 나중에 적용하면 여유만큼 긴변이 늘어 결과가 달라진다.
`chk_edge` 후보는 `scripts/defect_edge_line.py` 가 고른다 — 원본 창에서 긴 밝은 능선을 찾아 폴리곤이 닿았는지 본다 (창당 약 0.5초). 후보를 고를 뿐 범주를 바꾸지 않는다.
`--raw` 를 줬는데 원본 프레임을 못 읽은 창은 패턴 밖 삭제와 `chk_edge` 를 건너뛰고 끝에 경고로 창 수를 알린다.
재확인에서 고친 라벨은 `--apply-recheck` 때 수치 규칙·여유를 다시 적용하지 않고 그대로 들어간다.
**재확인 폴더를 검수하기 전에는 `--apply-recheck` 를 돌리지 않는다** — 보류로 남은 재확인 창이 전부 `train_exclude=1` 이 된다.

**not_defect** (클래스 4, 5클래스 데이터): 검수자 라벨 그대로 둔다. 수치 규칙·여유·패턴 밖 삭제·재확인 표시를 모두 건너뛴다.

**같은 창 합치기** (2026-12-10): 여러 part 의 ok 창이 manifest `frame,x,y,w,h` 가 같으면(같은 그림을 두 번 검수) 규칙을 적용한 뒤 한 창에 모은다.

| 항목 | 내용 |
|---|---|
| 남길 창 | 최종 라벨이 가장 많은 창 (같으면 `--parts` 순서상 앞) |
| 같은 자국 | 창 px 마스크 IoU ≥ 0.1, 한쪽 무게중심이 다른 쪽 폴리곤 안, 또는 무게중심 거리 ≤ 3 창 px |
| 같은 자국이 있으면 | 남길 창의 라벨을 쓴다. 클래스가 다르면 `changes.csv` 에 `dup_class_conflict`, 재확인 폴더에 `chk_dup_class` |
| 같은 자국이 없으면 | 남길 창에 더한다 (`changes.csv` 의 `dup_add`) |
| 남기지 않은 창 | `--out` 에 넣지 않고 `OUT/dup_windows.csv`(stem, part, dup_of, n_labels, n_added, n_conflict)에 적는다 |

ok 창과 같은 창이 reject·보류에도 있으면 합치지 않고 끝에 알림만 낸다 — 그 보류 폴더를 `make_window_patches.py --hold` 에 주면 그 ok 창의 패치도 버려진다.
고정식처럼 투사 줄무늬가 없는 그림은 `--raw` 없이 따로 모은다 (패턴 밖 삭제와 `chk_edge` 를 하지 않는다).

```bash
python scripts/merge_review_parts.py PARTS_DIR --parts part2 part3 --out OUT --hold HOLD --recheck RECHECK --raw RAW_FRAMES [--ws-min 20]
python scripts/merge_review_parts.py --apply-recheck RECHECK --out OUT   # 재확인 labels_reviewed·상태를 OUT 에 반영, train_exclude 갱신
```

2026-11-06 `SL_defects/review_fullwin_20261028_parts` part2·part3 → `review_fullwin_20261028_{p23,hold,recheck}_20261106` (수치는 `SL_defects/README.md`).
2026-12-10 `SL_defects/field_nd_review_20261207` 6개 폴더(5클래스) → `field_nd_review_20261207_merged_20261210/{op,f}`(+ `_hold`·`_recheck`): 로봇 O·P 는 `--raw` 포함, 고정식 F 는 `--raw` 없이. 같은 창 28쌍을 합쳤다 (수치는 그 폴더 `README.md`).

### 전수 검수 창 → 학습·평가용 타일 데이터셋 (`scripts/make_window_tiles.py`, 2026-11-08)

`merge_review_parts.py` 의 통합 폴더에서 판정 ok(train_exclude=0) 창만 골라 YOLO-seg 타일 데이터셋을 만든다.
창 이미지는 v5 전처리본이지만 모델은 전처리 층(`train_defects.py --pre`)이 원본을 받으므로, 원본 프레임의 창(manifest `frame,x,y,w,h`)을 창 크기(`width,height`, 0.714 배)로 줄여 쓴다.

| 단계 | 내용 |
|---|---|
| 자르기 | 원본 창 → INTER_AREA 로 창 크기 → `--tile`(640) × `--tile`, `--stride`(320). 창이 타일보다 작으면 0 으로 채움. 640 타일 = 896 패치를 640 으로 줄인 것과 같은 배율 |
| 남기기 | 라벨이 있거나 패턴(v5 w ≥ 0.5) 비율 ≥ `--min-pattern`(0.1) 인 타일 |
| 라벨 | 창 마스크를 타일로 잘라 다시 폴리곤으로 (잘린 조각 < `--min-frag` 4 창 px² 은 버림) |
| 분할 | 프레임 단위: `--test-frames` 목록 → test, `--val-manifest` 의 frame → val, 나머지 → train |
| `--drop-spot PART:AREA` | 그 part 의 spot 중 원본 면적 < AREA px² 를 train·val 에서 뺌 (test 는 그대로, 비교 실험용) |

출력은 `OUT/{train,val,test}/{images,labels,manifest.csv,dataset.yaml}` + 학습용 `OUT/data.yaml`. 타일 이름은 `<창>_t<x>_<y>`, manifest 에 window·frame·part·tx·ty·classes·pattern.
이미지는 새로 쓰는 파일이다(임시 파일 → `os.replace`). 평가는 `eval_defects.py OUT/test ... --imgsz 640 --rates` (manifest `frame` 열로 프레임 단위 미검·과검).
클래스 이름(yaml 의 names, manifest 의 classes·code)은 MERGED 의 `dataset.yaml` 에서 읽는다 (4범주 또는 5클래스). not_defect 도 다른 클래스처럼 타일 라벨로 들어간다.
투사 줄무늬가 없는 그림(고정식)은 `--min-pattern 0` 으로 라벨 없는 타일도 버리지 않는다. 프레임 목록은 `split_field_objects.py`(아래)의 `test_frames.txt`·`val_frames.csv` 를 그대로 줄 수 있다.
`--scale S`: 창 크기를 manifest `width,height` 대신 원본 `w,h` 의 각 변 max(32, round(변·S/32)·32) 로 정한다 (창을 만들 때와 같은 32 배수 규칙). 안 주면 manifest 값(0.714 배)이다.
`S=0.714` 면 manifest 값과 같고, `S=1.0` 이면 원본 배율 타일이 된다. 라벨은 창 정규화 좌표라 배율과 무관하다. 주면 `OUT/data.yaml` 에 `scale:` 키가 붙는다.

```bash
python scripts/make_window_tiles.py MERGED --raw RAW_FRAMES --out OUT --test-frames test_frames.txt --val-manifest VALID/manifest.csv [--drop-spot 3:60] [--min-pattern 0] [--scale 1.0]
```

2026-11-08 `review_fullwin_20261028_p23_20261106` → `SL_defects/p23_tile640_20261108`(+ `_drop3spot60_`), 학습·비교는 `SL_defects/docs/defect_model_comparison_p23_20261108.md`.
2026-12-10 `field_nd_review_20261207_merged_20261210/{op,f}` → `SL_defects/p23_fieldnd_tile640_5cls_20261210/{field_op,field_f}` (5클래스, 고정식은 `--min-pattern 0`).
2026-12-11 고정식 창의 0.714 배·1.0 배(`--scale 1.0`) 타일 → `SL_defects/fieldnd_exp_tile640_20261211/{f0714,f10}` (구성은 그 폴더 `README.md`).

### 원본 프레임 패턴 창 → 640 타일 모델 자동 라벨 (`scripts/autolabel_defect_windows.py`, 2026-12-12)

현장 수집 창(`field_collect_*/windows.csv`)을 640 타일 결함 모델(.pt, 5클래스·4클래스)로 자동 라벨링해, 검수 툴로 열 수 있는 폴더와 프레임 좌표 검출 표를 만든다.
입력은 학습 타일과 화소 단위로 같다 (`make_window_tiles.py` 와 같은 창 크기 규칙·INTER_AREA·0 채움·타일 시작점). 추론은 `eval_defects.PtDetector`(평가와 같은 conf 0.001·retina_masks·max_det 50·마스크 > 0.5).

| 단계 | 내용 |
|---|---|
| 창 | `--windows` 표의 창. `--all-instances` 면 프레임마다 마스킹 ONNX(`--masking-robot`, `--masking-fixed`)를 다시 돌려 표에 없는 패턴 인스턴스 창을 더한다 (고정식은 점수 ≥ `--fixed-inst-min` 0.5, 기존 창과 같은 좌표는 건너뜀, stem `new_<frame>_<x>_<y>` — 같은 프레임에 x·y 가 같은 새 창이 또 있으면 `new_<frame>_<x>_<y>_<w>_<h>`) |
| 제품 짝 (`--fixed-poses`, `--fixed-tracking`) | 고정식 새 창에만. rov 추적 단계처럼 task 포즈를 투영해 인스턴스 실루엣까지 거리 ≤ `max_match_distance_mm`(70) × px/mm 인 task 가 없으면 창을 만들지 않는다 (배경 판·레일 반복 검출 방지, 2026-12-14). 아래 "제품 짝" 참고 |
| 배율 | 로봇 `--robot-scale`, 고정식 `--fixed-scale`. **모델이 그 장비를 학습한 배율과 맞춘다** (fmix 계열 고정식 0.714, fmix10 계열 1.0) |
| 타일 | 640, stride 320. 로봇은 패턴 비율 < `--min-pattern-robot`(0.1) 타일을 추론하지 않는다 (학습의 "라벨 있으면 남김" 은 추론에 해당 없음). 고정식은 `--min-pattern-fixed` 0 이라 전부 |
| 창 합치기 | conf ≥ `--conf-keep`(0.05) 타일 검출을 창 좌표로. conf 내림차순, 대표와만 견줘 마스크 IoU ≥ 0.1 또는 교집합 ÷ 작은 쪽 ≥ 0.5 면 같은 자국. 클래스·conf = 대표, 마스크 = 대표 클래스 검출의 합집합, 갈린 클래스는 `cls_votes`. 이어서 묶음끼리 같은 규칙을 **같은 클래스끼리만 1회** 더 (대표가 타일에 잘린 조각이면 반대쪽 조각이 합집합에만 닿아 남기 때문). 이 결과가 labels_auto 와 dets.csv 의 poly·mask (라벨 파일은 떨어진 조각마다 한 줄) |
| 프레임 합치기 | 창 검출을 프레임 px(X = x + u·w/W)로 옮겨, 창이 둘 이상인 프레임만 **서로 다른 창의 검출끼리** 같은 규칙으로 한 번 더 (같은 창 검출은 다시 묶지 않는다) |
| 라벨 | conf ≥ `--conf-label`(0.3) 창 검출 → 창 정규화 YOLO seg, 마스크의 떨어진 조각마다 한 줄 (툴 저장 왕복에서 사라질 작은 것은 검수 그림 px 에서 팽창 → 상자). 클래스 번호는 이름으로 검수 폴더 `dataset.yaml` 에 맞춘다 |

| 출력 (`--out`) | 내용 |
|---|---|
| `tile_dets.csv` | 합치기 전 타일 검출: frame_key, stem, tx, ty, cls_id, cls_name, conf, 타일 px 상자 bx·by·bw·bh, area, tile_edge, pattern |
| `dets.csv` | 프레임에서 합친 검출 1줄 (아래 열) |
| `frames.csv` | 프레임 1줄. n_tiles·max_conf·max_conf_<클래스>·n_det_03·max_conf_nd·n_nd_03 은 `eval_defects.py --dump-frames` 와 같은 열·뜻 (합치기 전 타일 검출 conf ≥ 0.001, not_defect 는 `_nd` 열로). + n_windows, n_new_windows, n_det, n_label |
| `windows_used.csv` | 쓴 창 전부(기존 + 새 창). 입력 표의 열 + infer_w·infer_h(추론 창 크기), n_tiles, n_tiles_skip(패턴 부족), n_det, n_label_auto(모델 라벨 줄 수 = 조각 수. 입력 표의 `n_label` = 처음 라벨 수는 그대로 둔다), score(라벨 평균 conf), diff(1 − 처음 라벨과의 합집합 IoU), reproduced(`--all-instances` 때 마스킹 재실행이 그 창을 다시 냈는가) |
| `review/<folder>/` | images = 원래 창 그림 하드링크, labels = 처음 라벨 복사, labels_auto = 모델 라벨(떨어진 조각마다 한 줄), manifest.csv·dataset.yaml(path 만 고침)·review_state.json(auto 메타 source·score·diff → 툴의 "원본과 차이 큰 순"·"자동 점수 낮은 순" 정렬) |
| `review/extra_windows/` | 새 창 (`--all-instances`). images = 새로 만든 0.714 배 창 그림, labels = 모델 라벨 |
| `skipped_instances.csv` | (`--fixed-poses`) 짝이 없어 창을 만들지 않은 인스턴스: frame_key, device, date, 인스턴스 상자 bx·by·bw·bh, 만들었을 창 win_*, score(마스킹 점수), dist_px·limit_px(실루엣까지 거리·허용), near_task, x_sweep_mm, n_tasks |

`dets.csv` 열: frame_key, kind, folder·stem(대표 검출의 창), det_id(프레임 안 conf 순), cls_id·cls_name(모델 클래스), conf(묶음 최고), x·y·w·h(프레임 px 상자), area(프레임 px 넓이),
n_merged(묶인 타일 검출 수), n_windows(묶인 창 수 — 2 이상이면 mask 는 프레임 합집합, poly 는 대표 창 부분), cls_votes(`클래스:타일 검출 수;…`), tile_edge(묶음의 검출이 모두 타일 경계 2 px 안 = 잘린 조각일 수 있음), label(conf ≥ conf-label),
poly(대표 창 정규화 폴리곤 — YOLO seg 한 줄의 좌표 부분. 프레임 좌표는 `windows_used.csv` 의 그 창 x·y·w·h 로 X = 창x + nx·창w, Y = 창y + ny·창h), mask(프레임 px 상자 크기 packbits base64, `make_field_review_windows.mb_decode(s, w, h)`).
큰 not_defect 의 mask 는 수십만 글자라 파이썬 `csv` 로 읽을 때 `csv.field_size_limit(2**31 - 1)` 이 필요하다 (기본 상한 131,072).
고정식을 1.0 배로 추론해도 라벨은 정규화 좌표라 0.714 배 창 그림에 그대로 맞는다.

결과는 프레임 단위로 흘려 쓴다 (`frames.csv` 한 줄이 마지막). 같은 `--out` 으로 다시 돌리면 끝난 프레임은 건너뛰고, 옵션이 다르면 멈춘다(`run.yaml`). `--limit N` 은 전체에서 고르게 N 프레임.
창 표가 field_collect 형식이 아니면 `folder, stem, frame_key, x, y, w, h, width, height, kind` 열을 가진 표를 만들고 `--src-root` 로 창 그림 폴더의 뿌리를 준다.

```bash
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" ~/jhw/claude-harness/bin/lim.sh -m 8 -- python scripts/autolabel_defect_windows.py \
    --windows FC/windows.csv --frames FC_raw/images --model fmix=RUNS/<run>/weights/last.pt --robot-scale 0.714 --fixed-scale 0.714 --out OUT \
    [--all-instances --masking-robot ~/jhw/rov-deploy/config/tasker/robot_tasker/defect_detector/model/masking_model.onnx \
     --masking-fixed ~/jhw/rov-deploy/config/tasker/fixed_camera_tasker/defect_detector/model/masking_model.onnx \
     [--fixed-poses POSES.csv --fixed-tracking ~/jhw/rov-deploy/config/tasker/fixed_camera_tasker/defect_detector/tracking.yaml]] [--limit 60]
# GPU 로 돌릴 때는 CUDA_VISIBLE_DEVICES="" 를 빼고: lim.sh -m 8 -g 0 -- python scripts/autolabel_defect_windows.py … --device 0
```

**제품 짝 (`--fixed-poses POSES.csv --fixed-tracking tracking.yaml`, `--all-instances` 와 함께)**

- 계산은 rov `tracking_block.cpp` 와 같다: task 포즈(베이스 mm)를 왜곡 포함 투영 → 인스턴스 실루엣까지 거리(실루엣 안 0, 밖은 외곽 윤곽까지 최단 px) → 가장 가까운 task 의 거리 ≤ 70 mm × 그 깊이의 px/mm 이면 짝. 후보(is_candidate) task 도 넣는다 (후보와 짝지어진 마스크도 제품 위).
- rov 와 다른 점: 카메라 외부 파라미터는 그 프레임 촬영 때 값(포즈 표의 cam_*)을 쓴다 (내부 파라미터·허용은 yaml). 포즈 표의 `x_sweep_mm` > 0 프레임은 task 를 벨트 방향 ±x_sweep_mm 옮긴 점까지 보고 하나라도 허용 안이면 짝 — 저장 포즈로 현장 판정이 그대로 재현되지 않는 터널 시기(08-24\~09-02)와 후보 포즈가 없는 DB 묶음 프레임에 쓴다.
- 포즈 표 1줄 = 프레임 × task: frame_key, device, date, source(meta·db), x_sweep_mm, task_id, is_candidate, object_name, x_mm·y_mm·z_mm, cam_x_mm·cam_y_mm·cam_z_mm, cam_qw·cam_qx·cam_qy·cam_qz (카메라 → 베이스). field_collect_20261209 용은 `field_collect_20261209_autolabel_20261212/fixed_task_poses_20261214.csv`.
  이 표에서 터널 시기 301 프레임(task z 가 260\~295 mm 로 저장된 프레임)은 z 를 0(벨트 면)으로 바꿨다. 그대로 두면 task 가 측면 카메라보다 높이 투영되고 허용이 수천 px 이상으로 커져 배경 판·천장 조명도 짝이 된다.
- 포즈 표에 없는 프레임은 지금처럼 창을 만들고 `windows_used.csv` 의 `task_match` 를 `nopose` 로 둔다 (짝 있는 새 창은 `matched`·`matched_sweep`). 로봇 프레임과 입력 표의 기존 창은 건드리지 않는다 (`reproduced` 도 짝 여부와 상관없이 센다).
- 실행 끝에 카메라별 건너뛴 인스턴스 수를 찍고, 목록은 `skipped_instances.csv`. 두 옵션을 주면 `run.yaml` 에 기록되고, 안 주면 출력이 예전과 같다.

라벨 파일은 창마다 따로 쓴다. 겹친 창 둘에 걸친 자국은 두 창의 라벨 파일에 모두 들어가므로 라벨 파일 줄 수 합은 `dets.csv` 의 label=1 줄 수보다 많다.
여러 조각으로 나온 마스크는 라벨 파일에 **조각마다 한 줄**(같은 클래스, 면적 순)로 쓴다. 조각을 선으로 이은 다리 폴리곤은 검수 툴이 1px 선까지 칠하고 저장 때 바깥 윤곽 하나로 다시 써 안쪽이 채워지기 때문이다 (2026-12-14). 툴 저장 왕복에 사라지는 작은 조각은 버리고, 남는 조각이 없으면 검출 전체를 팽창 → 상자로 한 줄. `dets.csv` 의 poly 는 예전처럼 검출 1줄(다리 폴리곤)이다.

2026-12-12 검증(CPU): fieldtest·fixedtest·fixedtest10 의 타일이 학습 test 타일과 목록·픽셀 모두 같고(1,615 · 140 · 286), `frames.csv` 가 평가 덤프(`--dump-frames`)와 프레임별로 같다 (conf 차이 < 1e-2, conf 0.3 경계에 걸린 검출 1건만 갈림).

### 모델 자동 라벨 ↔ field_collect 기존 분류 일치도 (`scripts/compare_autolabel_collect.py`, 2026-12-12)

`autolabel_defect_windows.py` 의 `dets.csv`(모델 여럿)를 field_collect 의 기존 분류(`labels.csv`: 판독 유형 18종 + 물방울, 판정 defect/over/unsure, 처음 5클래스)와 라벨 자리마다 짝지어 표·그림으로 낸다.
기존 라벨은 **검수 전 자동 라벨**이므로 정확도가 아니라 두 자동 분류의 **일치도**로 읽는다 (기존 라벨 누락이 있어 추가 검출 = 과검이 아니고, 로봇 라벨은 모양·존재가 p23 에 기대어 있다).

| 단계 | 내용 |
|---|---|
| 범위 | 모든 모델의 `frames.csv` 에 있는 프레임만 (같은 `--limit N` 실행끼리는 같은 프레임). 그 프레임의 FC 창·라벨 줄 전부 |
| 짝짓기 | FC 라벨 폴리곤(`labels/<stem>.txt` 의 line 번째 줄)을 X = x + nx·w 로 원본 프레임 px 에 칠하고 `dets.csv` mask 와 견준다. 같은 자리 = 마스크 IoU ≥ 0.1 또는 교집합 ÷ 작은 쪽 ≥ 0.5 (autolabel 합치기와 같은 규칙). 라벨 하나에 검출 여럿 → 최고 conf 가 대표 |
| 임계 t (`--conf` 0.3) | 잡힘 = 짝 중 conf ≥ t 가 있음(클래스 무관), 모델 클래스 = 그중 최고 conf 의 클래스. 결함/과검 = 결함 클래스 짝이 있으면 "결함", not_defect 만이면 "not_defect 만", 없으면 "검출 없음". 일치 = defect ↔ 결함, over ↔ nd 만·검출 없음 |
| 판정 나눠 보기 | over 줄은 잡힘이 원래 낮고(일치 = 대개 검출 없음) 큰 라벨·상자 꼴·type_conf high 에 몰려 있어, 판정을 합친 비율은 그 구간의 over 몫을 보여 준다. 그래서 1절 구간표는 "defect 잡힘" 열을 함께 내고, 3·7·8절은 defect→결함 · over→nd·없음 을 따로 낸다 (합친 일치율은 3절 마지막 열만). verdict 빈 값은 "판독 없음" |
| 판단 제외 | `held_units.csv` 중 창이 있는 프레임의 단위 상자(15)와 같은 규칙으로 걸리는 검출은 추가 검출로 세지 않는다 |
| 추가 검출 | 어느 라벨과도 안 걸린 검출. `extra_windows`(`--all-instances` 새 창) 검출은 따로 센다 |
| 창 단위 | 검출은 대표 창 + 마스크 절반 이상이 든 창에 속한다. FC 창 "있음" = 판정 defect 인 결함 라벨이 있음, "없음" = not_defect 아닌 라벨이 없음. 결함 라벨이 unsure·판독 없음뿐인 창은 2×2·κ 에서 빼고 따로 센다 |
| 겹침 (`--flags`) | 학습과 같은 날(`windows.csv` split_unit_lock = train_nd), 같은 제품(`collect_overlap.csv` 제품(object_id)), fixedold 평가셋과 같은 프레임. 구간마다 장비(robot / fixed)별로 나눠 낸다 (클래스 일치·κ 는 판정 defect 인 잡힌 줄만, 판정 열은 defect / over / unsure / 판독 없음). `--flags` 가 없으면 same_day / 그 밖 두 구간만 내고 summary.md 에 적는다 |

| 출력 (`--out`) | 내용 |
|---|---|
| `matches_<모델>.csv` | FC 라벨 1줄당: folder, stem, line, kind, type, subtype, verdict, cls_name, type_conf, shape_src, primary, size_win(창 그림 px²)·size_bin·area_frame, 대표 det_id·det_cls·det_conf·iou·contain·det_n_labels(대표 검출이 걸린 라벨 수), n_det·det_list(짝 전부), caught_t·model_cls_t·result_t, flags |
| `extras_<모델>.csv` | 라벨과 안 걸린 검출 (conf ≥ `--conf-keep` 0.1): 창, 클래스, conf, 넓이, 상자, held(판단 제외), new_window |
| `summary.md`·`summary.json` | 모델을 열로: 1 잡힘 비율(전체·판정×장비·유형·FC 클래스·폴더·shape_src·크기·type_conf, 구간마다 판정별 줄 수·over 몫·defect 잡힘) 2 클래스 5×5(전체·판정별)·일치율·Cohen κ(판정별) 3 결함/과검 표 4 유형 × 모델 결과 5 추가 검출(창당·클래스·장비, t9_clean 결함 창 비율, 새 창) 6 창 단위 2×2·κ 7 겹침 구간 × 장비 8 `--conf-sweep` 요약, 검산(라벨 줄 수·표 합계) |
| `fig/` | `confusion_<모델>.png`, `type_result_<모델>.png`(어두운 배경 히트맵), `examples_<모델>_{match,clsdiff,miss,extra}.png`(창 그림에 FC 라벨 초록·모델 검출 주황, 칸 제목의 라벨·검출은 굵게, 미검 칸은 닿았지만 규칙 미달인 검출을 제목에 적음. 표본은 키 md5 순이라 다시 돌려도 같다) |

```bash
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" ~/jhw/claude-harness/bin/lim.sh -m 8 -- python scripts/compare_autolabel_collect.py \
    --collect FC --dets fmix=OUT_A/dets.csv raw10=OUT_B/dets.csv p23=OUT_C/dets.csv --out CMP \
    [--conf 0.3] [--conf-sweep 0.1 0.2 0.3 0.5] [--flags collect_overlap.csv] [--n-examples 12]
```

- 4클래스 모델(p23)도 넣을 수 있다 — not_defect 열이 비고, over 일치는 "검출 없음" 으로만 난다.
- 모델끼리 처리한 프레임이 하나도 겹치지 않으면 멈춘다 (예: `--limit 60` 실행과 다른 프레임 실행을 함께 넣음).
- 상자 꼴(over) 라벨의 잡힘만 짝짓기 문턱에 민감하다 (모델 not_defect 는 경계를 따르는 띠라 상자와 IoU 가 낮다). 문턱을 IoU 0.05\~0.2 · 포함 0.3\~0.7 로 바꿔도 상자가 아닌 라벨의 잡힘은 거의 같았다 (2026-12-12, 159 프레임). over 는 3절로 읽는다.
- 2026-12-12 시험(FC `--limit 60`, 모델 3개): 표 합계가 라벨 줄 98 과 맞았고, 손으로 고른 10줄의 대표 검출·IoU·포함비가 원본 프레임에서 따로 다시 잰 값과 같았다. 60 프레임에 3모델 5초.

### 현장 검수 통합본을 제품 단위로 train/val/test 분할 (`scripts/split_field_objects.py`, 2026-12-10)

`merge_review_parts.py` 통합본(manifest 에 `object_id`·`captured_at_local`·`set`)을 제품 단위로 나누고, `make_window_tiles.py` 에 줄 프레임 목록을 만든다.
같은 입력·같은 `--salt` 면 결과가 같다. 그림·라벨은 건드리지 않는다.

| 단계 | 내용 |
|---|---|
| 단위 | 같은 자리 묶음: `--spots`(labels.csv 의 object_id, spot_id)에서 spot_id 를 공유하는 제품을 이은 것. 한 묶음은 통째로 한 분할로 간다 |
| 잠금 a (test) | `--lock-test-time START END` 안에 찍힌 창이 있는 제품이 낀 묶음 |
| 잠금 b (train) | `--lock-train-set` 세트(manifest `set`, 없으면 stem 접두) 창이 있는 제품이 낀 묶음 |
| 잠금 c (train) | `--lock-train-objects` 목록(한 줄에 object_id 하나)의 제품이 낀 묶음 |
| 잠금 충돌 | a 와 b·c 가 한 묶음에서 부딪치면 a(test)가 이긴다. `split_objects.csv` 의 `lock_conflict` 에 남는다 |
| 남은 묶음 | 묶음이 가진 클래스 중 전체 인스턴스가 가장 적은 클래스로 층을 나눈다 (라벨 없으면 none, ok 창이 없으면 no_ok). 층 안에서 `md5("<salt>:" + 묶음 키)` 순으로 10개 주기 `val, test, train, train, train, val, train, train, train, train` |

클래스 수는 ok 창(status ok, train_exclude 0)의 최종 라벨로 센다. 보류 폴더처럼 status 열이 없는 창은 잠금과 제품 목록에만 쓴다 (`--merged` 에 보류 폴더도 같이 준다).

| 출력 (`--out`) | 내용 |
|---|---|
| `split_objects.csv` | 제품 1줄: object_id, object_name, group, group_size, sets, n_win(ok 창), 클래스별 인스턴스, lock, lock_conflict, stratum, split. 배정의 기준표 |
| `test_frames.txt` | test 제품의 프레임 → `make_window_tiles.py --test-frames` |
| `val_frames.csv` | val 제품의 프레임(`frame` 열) → `make_window_tiles.py --val-manifest` |
| `objects_<SET>.csv` | `--lock-train-set` 세트 창이 있는 제품 |
| `objects_<NAME>.csv` | `--lock-test-time` 구간 창이 있는 제품 (NAME = `--lock-test-name`) |

표준 출력에 분할별 제품·창·클래스 표와 잠금 충돌을 낸다. 같은 spot_id·object_id·프레임이 두 분할에 걸치면 종료 코드 1 로 끝난다. `split_objects.csv` 가 이미 있으면 멈춘다.

```bash
python scripts/split_field_objects.py --merged MERGED/op MERGED/op_hold MERGED/f MERGED/f_hold \
    --spots field_nd_review_20261207/labels.csv --lock-test-time '2026-12-02 19:00:00' '2026-12-03 10:47:00' --lock-test-name b1202 \
    --lock-train-set F --lock-train-objects lock_train_field_collect_objects.txt [--salt s0] --out OUT/splits
```

2026-12-10 `SL_defects/p23_fieldnd_tile640_5cls_20261210/splits`: 제품 438 → 묶음 366, 현장 ok 창 train 955 · val 219 · test 197 (규칙·수치는 그 폴더 `README.md`).

### 전수 검수 창 → 현장 구형 모델 입력(rov 896 패치) 데이터셋 (`scripts/make_window_patches.py`, 2026-11-09)

`make_window_tiles.py` 와 같은 통합 폴더·분할로, 현장 rov 결함 검출기(`segment_model.onnx`, 입력 1×3×448×448)가 실제로 받는 **896 패치**를 만든다.
형식은 옛 학습셋 `train_896_260601` 과 같다 (896×896 3채널 PNG, `images/{split}`·`labels/{split}`). 학습은 `imgsz 448`.

| 단계 | 내용 |
|---|---|
| 라벨 | 판정 ok 창의 라벨(창 정규화)을 원본 프레임 좌표로 되돌려 프레임 단위로 모음. ok 창이 둘 이상이면 클래스별 합집합 → 연결성분 |
| 패치 위치 | `make_defect_patches.py` 와 같음: 마스킹 모델(rov 재현) → 패턴 인스턴스 bbox±`--mask-margin`(30) 을 `--window`(896)·`--stride`(448) 로 타일링, 마스크 비율 ≥ `--tolerance`(0.1). 마스킹 실패 + 라벨 있음이면 라벨 합집합으로 |
| 버리기 | 같은 프레임의 ok 가 아닌 창(reject, `--hold` manifest 의 보류)과 조금이라도 겹치는 패치 |
| 이미지 | 원본 프레임에서 리샘플 없이 자름, `--channels 3`(기본)이면 흑백을 3채널로 복제. 새 파일(임시 파일 → `os.replace`) |
| 분할 | 프레임 단위, `make_window_tiles.py` 와 같은 규칙 (`--test-frames` → test, `--val-manifest` → val, 나머지 train) |

출력: `OUT/images/{train,val,test}`, `OUT/labels/{train,val,test}`, `OUT/manifest.csv`(split·frame·windows·x·y·mask_src·mask_cov·classes), `OUT/frames.csv`(프레임별 패치 수·버린 패치·못 들어간 인스턴스), `OUT/data.yaml`.
클래스 이름은 MERGED 의 `dataset.yaml` 에서 읽는다 (4범주 또는 5클래스).

```bash
python scripts/make_window_patches.py MERGED --raw RAW_FRAMES --out OUT --test-frames test_frames.txt \
    --val-manifest VALID/manifest.csv --hold HOLD/manifest.csv
```

2026-11-09 `review_fullwin_20261028_p23_20261106` → `SL_defects/p23_patch896_20261109` (수치는 `SL_defects/README.md`).

### 패치 라벨 데이터셋 → 프레임 패턴 창(운영 입력 그대로) 검수 데이터셋 (`scripts/make_review_windows.py`, 2026-10-28)

패치(896) 단위 검수 데이터셋을 **"창 한 번에 추론" 모델 입력과 같은 단위**로 다시 만든다: 프레임 → 마스킹 모델(`make_defect_patches.Masker`) → 패턴 인스턴스 bbox±margin 을 align 배수 창으로
(`fullpass_defects.full_windows` 규칙, 분할·타일 폴백 없음) → `--scale`(640 모델 = 0.714) 배 축소(INTER_AREA) → v5 전처리 흑백(`preprocess_dataset.preprocess_v5`) PNG.
라벨은 패치 라벨(YOLO 폴리곤)을 패치 위치(manifest `frame,x,y` 또는 `locate_old_patches.py` 의 CSV)로 프레임 좌표에 합쳐(클래스별 래스터 합집합 → 연결성분) 창으로 잘라 정규화한다.
겹치는 패치에 걸친 같은 인스턴스는 하나가 된다. 출력 `images/<frame>_x<x>_y<y>.png`(같은 꼭짓점의 창이 둘이면 `_2`, `_3` …), `labels/`, manifest(`source,code,frame,x,y,w,h,scale,n_mask`), `frames.csv`(창 수·라벨 픽셀·창 밖 `lost_px`), dataset.yaml.
소스는 여러 개(`--src NAME:PATCH_DS:FRAMES_DIR[:POS_CSV]`), 같은 프레임은 앞 소스 우선, 이미 있는 프레임은 건너뛰어 이어 돌릴 수 있다.

```bash
python scripts/make_review_windows.py --out OUT --src cat4:MASTER:FRAMES --src old260601:OLD_DS:OLD_FRAMES:OLD_DS/patch_pos.csv [--scale 0.714 --margin 30 --align 32 --workers 8]
```

2026-10-28 `SL_defects/review_fullwin_20261028`: 4범주 마스터 4,171 프레임 + 옛 자동 부여본 3,803 프레임 → 창 8,459 (8 워커 약 14분). 구성·제외는 `SL_defects/README.md`.

### 현장 검출(과검·정탐) → not_defect 검수 창 데이터셋 (`scripts/field_p23_masks.py`, `scripts/make_field_review_windows.py`)

현장 결함 검출 분석 자료(`overdetect_after_filter_*/index.csv`, 검출 한 줄: 세트 O·F·P, 판정 verdict, 유형 type_final, 상자, 프레임 경로)를
위 전수 검수와 같은 "창 그림 한 장 = 프레임 하나" 데이터셋으로 만든다. 클래스는 기존 4범주 뒤에 `4 not_defect` 를 더한 5개다 (GUI 는 그대로 열린다, 키 `5`).

1. `field_p23_masks.py`: P 세트(p23 시기, DB 에 마스크 없음) 프레임에 p23 을 현장 경로대로 다시 돌려 raw 검출(score > 0.1)의 상자 로컬 마스크를 jsonl 로 저장한다.
   현장 재현 도구(`--tools` = `pp_nas/tools`, `nas_pipeline` → harness → vsim)를 import 해 `vsim.decode` 에 마스크 반환만 더한다. 창은 그 도구의 캐시(`wins.jsonl`)를 쓰고, 캐시에 없는 프레임은 건너뛴다.
2. `make_field_review_windows.py`: 프레임 → 마스킹 모델(로봇 O·P 와 고정식 F 를 따로 `--masking-robot`·`--masking-fixed`) → 패턴 창(`make_review_windows.full_window`) → 0.714 배 → 원본 흑백 PNG (`--image raw` 기본, `--image v5` 면 v5 전처리 흑백).
   검출마다 상자와 가장 많이 겹치는 창에 넣고 그 창만 낸다 (패턴 창에 안 걸리면 상자 중심 896 창). 처음 라벨:
   - 모양: O·F 는 DB 모델 마스크(`--db-dets` 의 mask_rle), P 는 재추론 마스크(상자 IoU ≥ 0.5, 없으면 같은 클래스 조각 합집합).
     현장 DB 마스크는 상자 왼쪽 위로 쏠린 것이 많아, 가로·세로 폭이 상자의 `--db-fill-min`(0.75) 미만이거나 정탐인데 결함 영역 윤곽을 `--blob-cover-min`(0.7) 미만으로 덮으면 버린다.
     모델 마스크를 못 쓰면 정탐 → 결함 영역 윤곽(`--blob-contours`, 외접 상자 IoU ≥ `--blob-iou-min` 0.3) → 상자 안 타원, 과검 → 상자.
     같은 프레임·판정·유형에서 상자 IoU ≥ `--dup-iou`(0.3) 인 검출(고정식 DB 중복)은 모양 합집합 한 줄로 묶는다 (`labels.csv` `merged_det_ids`).
     툴 저장에서 폴리곤이 안 되는 1\~2 px 라벨은 창 그림에서 1 px 씩 넓힌다.
   - 클래스: 과검 → not_defect, P 정탐 → p23 클래스, O·F 정탐 → 유형 + 기준표 수치 규칙(코드의 `TYPE_RULE`·`initial_class`, 수치는 최종 모양으로, ring 긴 변은 상자 긴 변과 큰 값).
   - 폴더: 판정(그 세트의 검출에 과검이 있으면 not_defect) × 세트 6개, manifest `code` = 유형. 추적 표 `windows.csv`(창 위치·원본 프레임)·`labels.csv`(라벨별 det_id·출처).
     `--raw-links DIR` 이면 원본 프레임을 `DIR/images/<result_id>.png` 로 하드링크한다.

```bash
lim.sh -m 8 -g 1 -n nd_p23_masks -- python scripts/field_p23_masks.py --index AN/index.csv --tools W/pp_nas/tools --out OUT/p23_masks.jsonl
lim.sh -m 8 -n nd_windows -- python scripts/make_field_review_windows.py --index AN/index.csv --out OUT_DS --db-dets dets.csv --p-masks OUT/p23_masks.jsonl \
    --blob-contours size_contours.json --masking-robot ROBOT_MASKING.onnx --masking-fixed FIXED_MASKING.onnx [--raw-links DIR] [--workers 4] [--limit N] [--overwrite]
```

`--overwrite` 는 산출물(폴더 6개·windows.csv·labels.csv)만 지우고, 검수 결과(`labels_reviewed`·`labels_auto`·비어 있지 않은 `review_state.json`)가 있으면 멈춘다.
결과 예와 검수법은 `SL_defects/field_nd_review_20261207/README.md`. 검수 뒤에는 위 `merge_review_parts.py` → `split_field_objects.py` → `make_window_tiles.py` 로 학습 데이터를 만든다 (모두 5클래스 지원, 순서는 `SL_defects/docs/defect_train_eval_pipeline.md` 의 5클래스 절).

### 옛 896 패치의 프레임 내 위치 찾기 (`scripts/locate_old_patches.py`, 2026-10-28)

이름이 `<프레임>_<NNNN>` 인 옛 패치(위치 정보 없음)가 원본 프레임 어디서 잘렸는지 픽셀 매칭으로 찾아 `stem,frame,x,y,diff` CSV 를 쓴다.
줄무늬 패턴은 주기 간격만큼 어긋난 자리도 비슷해서 1/4 축소 NCC 의 **상위 8 봉우리**마다 원 해상도 ±6px 를 정밀 탐색해 평균 절대차가 가장 작은 곳을 고른다 (대부분 0).
`--max-diff`(기본 1.0)를 넘으면 x,y 를 비운다. 이미 CSV 에 있는 패치는 건너뛴다.

```bash
python scripts/locate_old_patches.py OLD_DS --frames FRAMES_DIR[,DIR2] --out OLD_DS/patch_pos.csv [--workers 8 --max-diff 3]
```

2026-10-28 `train_896_260601_4cat_20261026` 38,170 패치(마스터와 겹치지 않는 프레임만): 정확 일치 37,060 · 3px 이내 1,059 · 못 찾음 51 (`--max-diff 3`, 8 워커 약 10분).

### 전처리를 모델 앞단 레이어로 (`scripts/preprocess_torch.py`, 2026-10-21)

`preprocess_dataset.py` 의 v5 전처리를 고정 torch 레이어 `FringeNormalize` 로 옮긴 것. 학습 파라미터 없음, ONNX opset 17(GridSample)·TensorRT 8.5 이상에서 동작.
입력 (B,1|3,H,W) 0\~255 → 출력 (B,3,H,W) 0\~1. `out='gray'` 는 `--mode gray` PNG 와 같은 값(세 채널 동일), `'bgr'`/`'rgb'` 는 `--mode 3ch` 의 채널.

```python
from scripts.preprocess_torch import FringeNormalize, WithPreprocess
net = WithPreprocess(model, out='gray')        # model 은 0~1 3채널 입력을 받는 네트워크; 학습·ONNX 내보내기 모두 이 래퍼로
y = FringeNormalize(out='gray')(x)             # 레이어만 쓸 때
python scripts/preprocess_torch.py --check DS --n 20 --onnx /tmp/fn.onnx   # numpy 버전과 비교 + ONNX·onnxruntime 검증
```

- numpy 버전과의 차이(ONNX 호환을 위한 근사): 잡음 MAD → 평균 절대편차, 원형 SE → 정사각 max-pool, 구멍 메우기 → 정사각 closing(`hole_close`)만,
  선형 SE → 회전 후 1×line max-pool. 896 패치 20장 기준 gray 출력 평균 절대차 약 6.8/255, 상관 0.95 (v5, 2026-10-21). 전처리본 PNG 로 학습한 모델에 이 레이어를 붙여 원본 입력으로 쓸 때는 이 차이를 감안해
  (가능하면 레이어를 붙인 채로 학습하거나 미세조정) 한다.
- ultralytics 처럼 자체 trainer 를 쓰는 경우: 학습은 전처리본 PNG 로 하고, 내보낼 때 `WithPreprocess(yolo_model)` 로 감싸 ONNX 로 내보내면 현장 rov 는 원본 3채널을 그대로 넣으면 된다.
- TensorRT **FP16** 엔진에서도 넘치지 않게 계산한다 (2026-11-26). TensorRT 10.1 FP16 은 창 전체 축약의 합을 FP16(최대 65504)으로 두어,
  예전 식(창 전체 `sum` ÷ 화소 수, 0\~255 Sobel 제곱)은 768×1088 창에서 inf → 출력 NaN → 검출 0 이 됐다. 지금은 창 전체 통계를
  `_gmean`(8×8·4×4 평균 풀링 뒤 평균, 넣는 값은 1/16·1/32·1/256 로 줄임)으로, `(x−m)²` 은 1/16 로 줄여 제곱, `s` 는 hypot 꼴로 구한다.
  atan2 의 0/0(평평한 창)은 torch 처럼 0 이 되게 막았다. FP32 값은 예전과 같다 (H·W 가 32 의 배수일 때; p23 ONNX 로 실제 창 12장·최대 1280×2048 에서 점수 차 ≤ 2.4e-6).
  **이 날짜 이전 코드로 내보낸 ONNX 는 FP16 엔진에서 깨질 수 있으니 다시 내보낸다** (가중치는 그대로, 재학습 불필요).

### 옛 1클래스 학습셋에 4범주 종류 자동 부여 (`scripts/pseudo_label_4cat.py`, 2026-10-26)

옛 학습셋(`train_896_260601`, 라벨이 `defect` 하나)을 4범주 학습에 합치기 위해 인스턴스마다 종류를 자동으로 정한다. 이미지는 하드링크(train+val 을 한 폴더로), 라벨은 새로 쓴다.

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID python scripts/pseudo_label_4cat.py ~/jhw/data/SL_defects/train_896_260601 --out ~/jhw/data/SL_defects/train_896_260601_4cat_<날짜> \
    --pt RUNS/cat4_y26s_640_fn_dice_20261023/weights/best.pt --imgsz 640 --unet RUNS/cat4_unet_448_fn_skel_20261023/best.pt [--device 0] [--empty-keep 1.0] [--limit N]
```

인스턴스마다 위에서부터 처음 맞는 것(수치는 `apply_label_criteria.py` 기준표와 같음): 패턴 밖(v5 w ≥ 0.1 픽셀 없음) 삭제(면적 하한 `--min-area` 기본 0) → ① 4범주 YOLO 검출(conf ≥ 0.1)과 마스크 IoU ≥ 0.3 또는 GT 덮임 ≥ 0.5 로 맞으면 그 종류 →
② 길쭉함 ≥ 3 → 두께 ≤ 18px 면 scratch 아니면 streak → ③ UNet 확률맵의 마스크 안 전경 비율 ≥ 0.3 이면 전경 다수 클래스(spot 인데 긴변 > 60px 면 streak) → ④ 긴변 ≤ 60px 면 spot →
⑤ 못 정함(긴변 > 60px; edgecrack 둘레·stain 같은 영역 라벨)은 **그 패치를 통째로 뺀다**(라벨 없는 결함을 배경으로 가르치지 않기 위해). 빈 라벨 패치는 `--empty-keep` 비율만큼 넣는다.
출력 `OUT/{images,labels,manifest.csv(excluded 열),changes.csv(인스턴스별 판정·출처),dataset.yaml}`. 합친 학습은 yaml 의 `train:` 에 두 폴더를 나열한다 (`SL_defects/defects_4cat_plus260601_20261026.yaml`).

### 결함 후보 모델 정의 — 전처리 층 포함, UNet 은 YOLO 출력 형식 (`scripts/defect_models.py`, 2026-10-21)

학습 비교 대상 3종(yolo26s-seg 448 · yolo26s-seg 896 · DINOv3-ConvNeXt-T UNet 448, survey §6.3b)에 `FringeNormalize`(= `preprocess_dataset.py` v3 전처리) 를 모델 앞단으로 넣는다.
학습 입력은 **원본 패치**이고 전처리는 모델 안에서 돈다. 내보낸 ONNX 도 원본을 받으므로 rov 는 그대로 쓴다.

```python
from scripts.defect_models import make_yolo_with_preprocess, DefectUNet
y = make_yolo_with_preprocess('yolo26s-seg-fn.yaml', size='s', nc=4, pretrained='yolo26s-seg.pt')   # 0번 층 = FringeNormalizeLayer, 뒤 층 from +1, 가중치 한 칸 밀어 이식
y.train(data=..., imgsz=448 or 896, ...)                                                             # ultralytics 그대로 (.pt 로드 시 defect_models 를 먼저 import)
m = DefectUNet(nc=4)                 # FringeNormalize → ConvNeXt-T UNet → 로짓 (B, nc+1, H, W), 채널 0 = 배경
m.export_mode = True                 # → (outputs [B, 4+nc+32, N], proto [B, 32, H/4, W/4]) : YOLO-seg 와 같은 형식
python scripts/defect_models.py --test                       # 합성 마스크: OpenCV 연결성분과 bbox·클래스 대조 + ONNX/onnxruntime 일치
python scripts/defect_models.py --export-unet OUT.onnx --weights state.pt --hw 448 --nc 4
```

- `SemanticToYoloSeg`: 전경(1−배경확률 ≥ 0.5)을 1/4 해상도로 줄여 3×3 max-pool 전파 100회로 성분 id·bbox·점수·클래스별 최대 확률을 모으고(성분 사이에 배경이 있어 섞이지 않음),
  성분 대표 픽셀을 TopK(300) 로 뽑아 YOLO 검출 행으로 만든다. 마스크 계수는 클래스 원-핫, proto 채널 k = 클래스 k 확률의 로짓 → rov 의 `sigmoid(coeff·proto) > 0.5` 가 곧 클래스 확률 0.5 임계.
  bbox 는 셀 단위(±4px, 반 셀 여유를 더함), 전파 100회 = 1/4 해상도에서 지름 400px(448 기준)까지. 896 입력이면 `iters` 를 200 으로. 후처리 GPU 시간은 이 PC 에서 1 ms/장.
- rov `detection.yaml`: `detection_output_name: outputs`, `proto_output_name: proto`, `seg_channels 32`, `seg_h/w = H/4`, 클래스 수 = nc(4범주). 출력 이름은 YOLO 내보내기(output0/output1)와 다르니 yaml 에서 맞춘다.
- 사전학습 이식: Segment 헤드의 nc 가 다른 텐서만 제외되고 나머지는 모두 옮겨진다(실행 시 개수 출력).

### 결함 모델 학습 → 평가 → 미검·과검 비교 (`scripts/defect_train.sh`, `defect_eval.sh`, `compare_defect_models.py`, 2026-11-12)

옵션·출력 파일·표 읽는 법은 별도 매뉴얼 `docs/defect_model_scripts.md`, 데이터 준비부터의 실행 순서는 `~/jhw/data/SL_defects/docs/defect_train_eval_pipeline.md`.
`--tests` 별칭에 `fieldtest`(`SL_defects/p23_fieldnd_tile640_5cls_20261210/field_op/test`, 현장 로봇 O·P 640 타일)가 더해졌다 (2026-12-10). `defect_train.sh`·`defect_eval.sh` 둘 다 받는다.

2026-12-11 에 더해진 것 (자세한 것은 `docs/defect_model_scripts.md`):

| 대상 | 내용 |
|---|---|
| `defect_train.sh --no-pre` | 전처리 층 없이(raw) 학습. 층 종류는 `-- --pre-layer fn2` 처럼 넘긴다 |
| `defect_train.sh --eval-weights best\|last` | 학습 뒤 평가할 가중치. best(기본) 면 평가 TAG = NAME, last 면 `NAME_last` |
| `defect_eval.sh --dump` | 프레임·인스턴스 덤프 `frames_<test>_<TAG>.csv`·`insts_<test>_<TAG>.csv` 를 더 남긴다 (`eval_defects.py --dump-frames/--dump-insts`) |
| `RUNS` 환경변수 | 두 셸 스크립트의 결과 폴더 (기본 `SL_defects/runs`) |
| `scripts/defect_exp_summary.py` | 구성 × seed 평가를 한 md 로: seed 평균, 운영점 맞춤, 프레임 짝 부트스트랩 95% 구간 (덤프를 읽음) |
| `scripts/defect_exp_queue.py` | 작업 목록(TSV)을 GPU 마다 순서대로 학습 → last·best 평가(덤프)까지 돌리는 실험 큐. 이어 가기·상태 표·멈추기 |

### 결함 인스턴스 특징 군집도 (`scripts/defect_feature_cluster.py`, 2026-12-10, 2026-12-12 확장)

검수 확정 라벨(ok 창)의 결함 인스턴스마다 모델의 neck 특징을 뽑아 클래스별 2차원 군집도(t-SNE·UMAP)를 그린다. 클래스가 모델 특징에서 얼마나 갈리는지 보는 분석용이다.

| 하위 명령 | 하는 일 | 출력 |
|---|---|---|
| `extract` | 인스턴스 → 모델 입력 크롭 → 헤드 직전 neck 특징(P3/P4/P5, 자국 마스크 가중 평균, 스케일별 L2 정규화) → 이어서 `embed` 까지 | `--out` 에 `features.npz` + `embed` 출력 |
| `embed` | `features.npz` → 표준화 → PCA(최대 50) → t-SNE·UMAP, seed·perplexity·색 열만 바꿔 다시 그릴 때. `annotate` 로 붙인 열은 옮긴다 | `embed.csv`, `metrics.csv`, `cluster_tsne.png`, `cluster_umap.png` |
| `annotate` | `embed.csv` 에 열 붙이기: `--meta CSV`(유형 등), `--split-yaml 학습.yaml`(train/val/unseen) | 그 run 의 `embed.csv` (제자리) |
| `metrics` | `--subset 열=값` 마다 그 부분집합만으로 다시 센 수치 (이웃도 부분집합 안에서) | `metrics_<열>_<값>.csv` |
| `html` | 여러 run 의 `embed.csv` → 한 화면 비교 (격자, 버튼으로 t-SNE/UMAP 전환, 색 열 선택, 인터넷 없이 열림) | `cluster.html` |
| `summary` | 여러 run 의 `metrics*.csv` → 모델 × 클래스 표 (n·knn_same·knn_same_xobj·silhouette, 부분집합 표 포함) | md |

입력·모델

- `--src [이름=]경로`(여러 개): 검수 폴더. manifest 에 `status` 열이 있으면 그것, 없으면 `review_state.json` 으로 ok 창만 쓴다. 라벨은 `labels_reviewed/` 있으면 그것, 없으면 `labels/`.
  `also_in` 으로 짝지은 같은 창(O·P)은 한쪽만(P 쪽이 ok 면 P).
  - 이름 없이 주면 출처(`src`) = 폴더 이름, 세트(`set`) = stem 첫 글자(O/F/P). `lab=경로` 처럼 이름을 주면 `src`·`set` 이 그 이름이 된다 (stem 이 O_/F_/P_ 가 아닌 lab·현장 수집 폴더용).
  - `--any-status`: 판정과 관계없이 모든 창의 라벨 (검수 전 자동 라벨 폴더 — `review_state.json` 이 `{}` — 용). `--limit N`: 앞에서 N 개만 (시험용, 폴더 순 → stem 순 → 줄 순). 인스턴스가 t-SNE perplexity(기본 30) 이하면 perplexity 를 (n−1)/3 로 낮추고 알린다 (5개 미만은 멈춤).
  - `features.npz`·`embed.csv` 에 `folder`(폴더 이름)·`frame`·`object_id`(manifest 에 있으면)를 같이 둔다.
- 모델 `--model 이름=경로`: `.pt` 는 창 그림에서 학습 타일 규칙대로 640 크롭(전처리 층 포함, `--device` 로 GPU/cpu). `.onnx` 는 `--raw` 원본 프레임에서 896 크롭 → 448 축소(현장 rov 방식, CPU)이고, 헤드 직전 텐서를 출력에 더한 사본을 `--work` 에 저장해 돌린다.
- `--src-scale 이름=S --raw 프레임폴더` (`.pt`): 그 출처의 창을 `images/<stem>.png`(0.714 배) 대신 원본 프레임의 x·y·w·h 를 `make_window_tiles.py --scale` 규칙(각 변 max(32, round(변·S/32)·32), INTER_AREA)으로 만든다.
  고정식을 1.0 배로 학습한 모델(`fmix10`·`ffix10` 계열)에 F 인스턴스를 학습 배율로 넣을 때 (`--src M/op F=M/f --src-scale F=1.0`). 2026-12-12 `X/f10` 학습 타일 1,045장과 픽셀까지 같음을 확인.

수치·열

- `metrics.csv`: 클래스별 PCA 공간 k=10 최근접 이웃 중 같은 클래스 비율(`knn_same`)과 기대값, t-SNE·UMAP 평면의 같은 값, 실루엣,
  같은 창·같은 물체(`object_id` 가 있을 때)의 인스턴스를 이웃에서 뺀 `knn_same_xobj` (같은 물체의 이웃 프레임이 끼워 주는 몫을 뺀 값).
  같은 물체는 `object_id` 와 `object_name` 이 모두 같은 것이다 (현장 수집 옛 고정식의 짧은 일련번호 `object_id` 는 다른 날·다른 제품에 다시 쓰였다). `--overlay DIR` 은 크롭 위에 폴리곤을 겹친 확인 그림 12장.
- `annotate --meta CSV --key folder stem line --cols 열…`: CSV 의 열을 `(folder, stem, line)` 으로 붙인다 (열쇠·열 이름이 다르면 `csv열=embed열`, `csv열=새이름`). 대응 안 되는 줄 수를 출력한다.
  현장 수집 `field_collect_20261209/labels.csv` 의 `type subtype verdict cls_name type_conf` (에이전트 판독 유형)를 붙이는 용도.
- `annotate --split-yaml 학습.yaml`: yaml 의 train/val/test 이미지 폴더 옆 `manifest.csv` 의 `window` 열로 인스턴스의 창이 train / val / unseen(그 밖, test 포함) 중 어디인지 `split` 열에 채운다.
  학습 yaml 마다 값이 다르므로 run 마다 그 모델의 학습 yaml 로 붙인다. 예) `fmix.yaml`: 로봇 train 1,121 · val 278 · unseen 223, F train 137 · unseen 32, lab 전부 unseen.
- `metrics --subset split=train split=unseen …`: 하나마다 `metrics_<열>_<값>.csv`. 값을 쉼표로 여럿 주면 그중 하나(`split=val,unseen`). PCA 공간은 전체로 맞춘 그대로, 좌표는 `embed.csv` 그대로이고 이웃·기대값·실루엣만 부분집합 안에서 센다.
- `summary RUN… --out 표.md [--group-seeds]`: RUN 은 폴더 또는 `이름=폴더`. `--group-seeds` 는 이름이 `_s0_`/`_s1_` … 로만 다른 run 을 묶어 묶음마다 평균 줄을 붙인다.

그림

- PNG(`embed`): 왼쪽 = 라벨 클래스(색·모양), 오른쪽 = `--color 열`(기본 `set`) 색.
- html: 판 = run 하나, 판 제목 = 폴더 이름(또는 `이름=폴더` 의 이름). `--cols N` 줄당 판 수(기본 run 수 = 한 줄, 판 수 제한 없음), `--color 열`(기본 `class` = 클래스 색·모양; `set`·`split`·`type` 등 `embed.csv` 의 어느 열이든 범주 색, 24색을 넘으면 나머지는 '기타'),
  `--subset 열=값`(그 점만 그림, 좌표는 전체로 만든 그대로, 여러 개면 모두 맞는 점), `--title 문구`. 범례를 누르면 그 값을 모든 판에서 같이 숨긴다. 마우스 설명에 붙인 열 값이 나온다.
  `embed --out 다른폴더` 처럼 `features.npz` 가 없는 폴더도 넣을 수 있다 (클래스 순서는 기본 목록, 부제의 입력 조건은 빠진다).
- UMAP 은 `umap-learn` 이 필요하다 (`docs/install.md`).

```bash
M=SL_defects/field_nd_review_20261207_merged_20261210   # 통합본 (op = 로봇 O·P, f = 고정식)
lim.sh -m 8 -- python scripts/defect_feature_cluster.py extract --src $M/op $M/f --raw F_raw/images --model rov13=segment_model.onnx --work SCRATCH --out OUT/rov13
lim.sh -m 8 -g 1 -- python scripts/defect_feature_cluster.py extract --src $M/op $M/f --model p23=RUNS/cat4_y26s_640_fn_dice_p23_20261108/weights/best.pt --device 0 --out OUT/p23
lim.sh -m 8 -g 1 -- python scripts/defect_feature_cluster.py extract --src $M/op F=$M/f lab=SL_defects/review_fullwin_20261028_p23_20261106 \
    --src-scale F=1.0 --raw F_raw/images --model raw_fmix10_s0=RUNS/cls5_y26s_640_raw_dice_fmix10_s0_20261211/weights/last.pt --device 0 --out OUT/raw_fmix10_s0
lim.sh -m 8 -- python scripts/defect_feature_cluster.py extract --src FC/t1_robot_defect --any-status --limit 200 --model ... --device cpu --out OUT/fc_test
python scripts/defect_feature_cluster.py annotate OUT/raw_fmix10_s0 --split-yaml SL_defects/fieldnd_exp_tile640_20261211/fmix10.yaml
python scripts/defect_feature_cluster.py annotate OUT/fc_test --meta FC/labels.csv --cols type subtype verdict cls_name type_conf
python scripts/defect_feature_cluster.py metrics OUT/raw_fmix10_s0 --subset split=train split=unseen
python scripts/defect_feature_cluster.py embed OUT/p23 --seed 1 --out OUT/p23_seed1
python scripts/defect_feature_cluster.py html OUT/rov13 OUT/p23 --out OUT/cluster.html
python scripts/defect_feature_cluster.py html OUT/*_fmix* --cols 4 --color split --out OUT/split.html
python scripts/defect_feature_cluster.py summary OUT/*_fmix* --group-seeds --out OUT/summary.md
```

2026-12-10 통합본 `field_nd_review_20261207_merged_20261210` 의 `op`·`f` 1,791 인스턴스(원본 검수 6개 폴더를 합친 것), rov 1.3 현장 ONNX · p23 → `SL_defects/analysis/feature_cluster_field_nd_20261210` (명령·수치는 그 폴더 `README.md`).

### 최종 검수 데이터셋으로 비교 모델 3종 일괄 학습 (`scripts/train_cat4_all.sh`, 2026-10-22)

```bash
scripts/train_cat4_all.sh ~/jhw/data/SL_defects/<최종 4범주 마스터> [TAG] [--dry-run]
```

마스터(패치 데이터셋, manifest 에 `frame`·`train_exclude`, dataset.yaml names 4개)를 받아 ① val = 고정 검수셋 프레임 패치 / train = 나머지 − `train_exclude=1`
(`subset_dataset.py`, 하드링크) ② `SL_defects/defects_4cat_<TAG>.yaml` ③ yolo26s 448(GPU1)·yolo26s 896(GPU0)·DINOv3-ConvNeXt-T UNet 448(GPU0) 학습을
nohup 으로 시작한다(로그 `runs/<name>.log`). `--dry-run` 은 분할·yaml 만 만들고 학습 명령을 출력만 한다. 다른 세션의 재검수가 끝나 마스터가 확정되면 이 한 줄로 시작한다.

### 4범주 결함 학습 — 전처리 층 포함 (`scripts/train_defects.py --pre`, `scripts/train_unet_defects.py`, 2026-10-22)

```bash
# YOLO: FringeNormalize(v5) 를 0번 층으로 넣고 yolo26s-seg.pt 를 한 칸 밀어 이식한 init.pt 에서 학습 (학습 입력은 원본 패치, 0~1 스케일은 ultralytics 가 맞춤)
CUDA_DEVICE_ORDER=PCI_BUS_ID python scripts/train_defects.py DATA.yaml --pre --base yolo26s-seg.pt --name NAME --imgsz 448 --batch 32 --device 1
# UNet: DefectUNet(FringeNormalize → DINOv3-ConvNeXt-T UNet), CE+Dice, 빈 패치 샘플링 가중 0.3, mIoU 최고 저장
CUDA_DEVICE_ORDER=PCI_BUS_ID python scripts/train_unet_defects.py DATA.yaml --name NAME --img 448 --batch 16 --device 0
python scripts/defect_models.py --export-unet OUT.onnx --weights RUNS/NAME/best.pt --hw 448 --nc 4     # YOLO-seg 형식 ONNX
```

- `--pre` 는 run 폴더에 `yolo26{size}-seg-fn.yaml`·`…-fn-init.pt` 를 만든 뒤 그 .pt 로 학습한다 (yaml 로 만든 모델로 `train()` 하면 trainer 가 다시 만들어 이식 가중치가 사라진다).
  학습된 .pt 를 열 때는 `from scripts.defect_models import register_ultralytics; register_ultralytics()` 를 먼저 호출한다 (yaml 의 `FringeNormalizeLayer`).
- 2026-10-22 `SL_defects/runs/cat4_{y26s_448,y26s_896,unet_448}_fn_20261022` 를 `defects_4cat_20261022.yaml` 로 시작했다 (구성은 `SL_defects/README.md`).
- 층 종류 `--pre-layer {fn,fn2,zn}` (`--pre` 와 함께, 2026-12-11). 층 파일 이름은 `yolo26<size>-seg-<층>.yaml`·`yolo26<size>-seg-<층>-init.pt` 가 된다.

  | 층 | 클래스 | 내용 | `--pre-out` |
  |---|---|---|---|
  | `fn` (기본) | `FringeNormalize` | 지금까지의 v5 층 | `bgr`(기본)·`gray`·`rgb` |
  | `fn2` | `FringeNormalize2` | 줄무늬 방향 선형 연산의 회전 방향(부호)을 고친 판. 화소 좌표로 돌리고, 대각선 크기 캔버스에서 계산해 모서리가 잘리지 않는다 | `bgr`(기본)·`gray`·`rgb` |
  | `zn` | `ZNormalize` | 국소 z 정규화만 (회전·top-hat/black-hat 없음). 출력 (z+3)/6 3채널 | `z3` 만 |

  - `--pre` 없이 `--pre-layer`·`--pre-out` 을 주면 인자 오류로 멈춘다. 층에 맞지 않는 `--pre-out`(예: zn 에 bgr)도 인자 오류다.
  - **fn2 는 동적 H×W ONNX 내보내기가 안 된다** (캔버스 크기를 정수로 굳힘). fn2 의 ONNX·TensorRT 동작은 검증하지 않았다.
- `--seed N`(기본 0): ultralytics train 의 seed. 층이 있는 run(`--pre`)은 init.pt 를 만들 때 새로 생기는 헤드의 초기값도 이 seed 로 고정한다.

### 결함 패치 학습·평가 (`scripts/train_defects.py`, `scripts/eval_defects.py`, 2026-10-19)

학습은 rov 입력과 같은 **imgsz 448**(896 패치를 절반으로 축소)로 한다. 증강은 공통 규칙(강건성 증강 + mosaic 0)이고, 결함은 방향이 없으므로
제품코드 학습과 달리 fliplr·flipud 0.5. 데이터 yaml 은 `SL_defects/defects_patch896.yaml`(train = 검수셋 프레임을 뺀 `train_patch896_…`, val = 고정 검수셋).

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID python scripts/train_defects.py ~/jhw/data/SL_defects/defects_patch896.yaml --base yolo26x-seg.pt --name defects_y26x_20261019 --device 0
```

평가는 `.pt`(ultralytics predict)와 현장 rov 의 `.onnx`(onnxruntime + `detection_block` 후처리 재현: conf 0.3·NMS 0.5·마스크 0.5·최소 30px)를
**같은 평가기**로 돌린다. 마스크 IoU 기준 클래스별 AP50·AP50-95(conf 0.001 이상, COCO 101점), 운영 임계(conf 0.3, IoU 0.5)의 P/R/F1,
패치 단위 결함 유무 정확도(patch_acc), 패치당 추론 시간. 모델에 없는 클래스는 AP 0. 모델 인자는 `이름=경로`. 1클래스(defect) 모델과 견줄 때는
`--agnostic`(정답·검출의 클래스를 전부 하나로) 으로 돌린다.

**미검율·과검율** (`--rates OUT.csv`, 2026-10-26): mAP 와 별개로 현장 판정 단위의 놓침·오경보를 센다. 단위는 **패치**(현장 검출기 입력)와
**프레임**(제품 양·불 판정; `manifest.csv` 의 `frame` 열로 패치를 묶고, 없으면 stem 의 `_x####_y####` 을 뗀다). 클래스별·ALL 에 대해
conf 0.05\~0.95 스윕(0.05 간격) + 운영 임계 행을 CSV 로 낸다 (`fullpass_defects.py --rates` 도 같은 형식, 타일·한 번에 추론 둘 다).
- `miss` = 결함 있는 단위 중 그 클래스 검출이 0건인 비율 (ALL 은 클래스 무관 "결함 검출 0건"). 인스턴스 단위 미검(1−R)과 달리 마스크가 어긋나도 잡았으면 미검이 아니다.
- `over` = **결함이 전혀 없는 단위** 중 (그 클래스) 검출 ≥ 1건인 비율, `fp_per_neg` = 결함 없는 단위당 검출 건수(오경보 빈도).
- `confuse` = 다른 클래스 결함만 있는 단위(`n_other`) 중 그 클래스 검출 ≥ 1건인 비율 — **클래스 혼동**. 과검에는 넣지 않는다 (2026-10-27; 그 전에는 과검에 섞여 있었다). ALL 행은 0.
  다른 클래스로 잡은 것은 그 클래스의 미검 + 잡힌 클래스의 혼동으로 센다.
- `--rates-anyclass` 를 주면 클래스별 행에서도 검출 클래스를 묻지 않는다 (1클래스 모델을 4범주 GT 로 나눠 볼 때, 또는 두 수치의 차이로 클래스 혼동을 미검 쪽에서 볼 때;
  이때 클래스별 과검·혼동은 뜻이 없고 ALL 만 본다).

**not_defect 제외** (2026-12-10): 이름이 `not_defect` 인 클래스(모델이 결함이 아니라고 배우는 과검 형상)는 평가 전에 정답과 검출에서 빼고, 클래스 목록·표·CSV 에서도 뺀다.
그래서 5클래스 모델·test 도 4범주 기준 수치가 나오고, 4범주 모델·test 의 수치는 그대로다. `--agnostic` 에서도 defect 로 합치지 않는다.

| 대상 | not_defect 를 찾는 곳 |
|---|---|
| 정답 | test 폴더 `dataset.yaml` 의 names |
| 검출 (.pt 등 이름이 있는 모델) | 모델의 names |
| 검출 (.onnx, 이름 없음) | `--nd-id N` 으로 준 클래스 id (안 주면 not_defect 없음으로 본다) |

- 뺀 수는 모델마다 로그 한 줄로 남는다: `not_defect 제외: 정답 N개 (id …) · 검출 M개 (id …, conf ≥ 0.3 는 K개)`.
- `--keep-not-defect` 를 주면 빼지 않고 일반 클래스로 평가한다 (not_defect 자체의 AP 를 볼 때).
- `defect_eval.sh` 는 이 두 옵션을 넘기지 않는다. `.onnx` 5클래스 모델이나 `--keep-not-defect` 평가는 `eval_defects.py` 를 직접 돌린다.

**프레임·인스턴스 덤프** (2026-12-11): 임계값을 나중에 바꿔 다시 세거나 프레임 짝 부트스트랩을 하려고 남기는 CSV. `defect_exp_summary.py` 가 읽고, `defect_eval.sh --dump` 가 이 두 옵션을 붙인다.

| 옵션 | 한 줄 단위 | 주요 열 |
|---|---|---|
| `--dump-frames OUT.csv` | 프레임 (모델이 여럿이면 `model` 열로 구분) | `has_defect`(not_defect 를 뺀 정답 유무), `n_gt_<클래스>`, `max_conf`(결함 검출 최고 conf, conf ≥ 0.001 전부, not_defect 제외), `max_conf_<클래스>`, `n_det_03`, `max_conf_nd`·`n_nd_03` |
| `--dump-insts OUT.csv` | 정답 인스턴스 (not_defect 제외) | `cls`, `area_px`, `matched_conf`(같은 클래스 매칭), `matched_conf_any`(클래스 무관 매칭), `nd_conf`(겹친 not_defect 검출) |

- conf t 의 프레임 미검 = `has_defect=1` 이고 `max_conf < t`, 과검 = `has_defect=0` 이고 `max_conf ≥ t`. `--rates` 의 frame·ALL 행과 모든 conf 에서 건수가 같다.
- 인스턴스는 `matched_conf ≥ t` 면 conf t 에서 tp 다 (`--csv` 의 클래스별 tp 와 같다).
- 1클래스 test(정답이 `defect` 하나, 예: 옛 고정식 사람 라벨)를 여러 클래스 모델로 `--agnostic` 없이 돌리면 클래스 일치 값(`max_conf_defect`, `matched_conf`, `--csv` 의 클래스·ALL 행)은 뜻이 없다. `max_conf`·`has_defect`·`matched_conf_any` 만 쓴다.

학습 옵션 `--seed`·`--pre-layer`·`--pre-out` 은 위 "4범주 결함 학습 — 전처리 층 포함" 절에 있다.

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID python scripts/eval_defects.py ~/jhw/data/SL_defects/test_fixed_20251222_20251224_patch896 \
    field=~/Workspace/Modules/rov/src/modules/vision/app/test/defect_detector/resource/model/segment_model.onnx \
    y26s=~/jhw/data/SL_defects/runs/defects_y26s_20261019/weights/best.pt --csv ~/jhw/data/SL_defects/runs/eval_20261019.csv
```

결과 정리는 `SL_defects/docs/defect_model_comparison_<날짜>.md`.

### UNet 계열 비교 모델: QTSeg (`qtseg/`, 2026-10-19)

YOLO-seg 와 견주기 위한 semantic 분할 모델. 모델 코드는 [QTSeg](https://github.com/tpnam0901/QTSeg)(FPN 인코더 + 쿼리 토큰 디코더,
토큰↔특징 교차 주의만 있어 896 입력 가능)를 `~/jhw/third_party/QTSeg` 에 클론해 그대로 쓰고(`QTSEG_SRC` 환경변수로 위치 지정, `docs/install.md`),
학습·데이터·손실·추론은 `qtseg/common.py`·`qtseg/train_qtseg.py` 가 PyTorch 로 따로 구현한다 (QTSeg 의 mlflow·imgaug 학습 코드는 쓰지 않음).

- 데이터: YOLO 학습 yaml 그대로. 라벨 폴리곤을 클래스 맵(배경 0, 클래스 k → k+1)으로 래스터라이즈, 1채널 패치를 3채널·[-1,1] 고정 스케일.
- 학습: 입력 896(축소 없음), CE + 배치 Dice, AdamW + cosine, bf16, 증강은 반전·90° 회전·작은 affine·밝기/대비·노이즈·블러.
  매 epoch 고정 검수셋 픽셀 IoU/Dice·패치 결함 유무 정확도를 재고 전경 평균 IoU 최고를 `best.pt` 로 저장 (`results.csv`, `train.log`).
- 평가: `eval_defects.py` 에 `이름=qtseg:RUNS/<name>/best.pt` 로 넣으면 클래스 맵의 연결성분을 인스턴스(score = 평균 확률, 30px 미만 버림)로 만들어
  YOLO·현장 ONNX 와 같은 지표로 비교한다. 사전학습 인코더 `fpn-nano.pth`(QTSeg 릴리스) 는 자동으로 읽고 없으면 처음부터 학습.

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID python qtseg/train_qtseg.py ~/jhw/data/SL_defects/defects_patch896.yaml --name qtseg_896_20261019 --img 896 --batch 16 --device 0
```

### 클래스 = 12자리 제품코드, CAP 제외 (`scripts/convert_dataset_classes.py`, 2026-09-23)

새로 들어오는 검수 데이터셋의 인스턴스 클래스는 대분류 5클래스가 아니라 **12자리 제품코드(322 클래스,
`yolo26_dataset/codes_20260921/codes_nocap_20260923.yaml`)** 다. 328 코드 목록(`holes_all_r3_20260923.yaml`)에서 현장에서 검사하지 않는
**CAP 대분류 6종을 뺀 것**이고, 뺀 코드는 yaml 의 `dropped_names` 에 있다. `gather_datasets.py` 가 끝에 자동으로 변환한다
(`--no-codes` 로 끔, `--codes-yaml` 로 목록 지정). 이미 있는 데이터셋은 `python scripts/convert_dataset_classes.py DATASET`.
- 5클래스 데이터셋은 라벨의 모든 인스턴스를 **그 프레임의 코드**(재지정 코드 > 파일명) id 로 바꾼다. 이미 코드 체계인 데이터셋은 인스턴스의
  **클래스 이름**으로 새 id 를 찾아 모델 추정 코드를 보존한다(`--by-code` 로 프레임 코드 재배정). 목록에 없는 코드(`gate`, `none`, 신규 제품)는
  목록 뒤에 덧붙이고, `dropped_names`(cap) 인스턴스는 버린다. 이전 names 는 dataset.yaml 의 `names_prev` 에 남는다.
- 그 뒤 `relabel_with_model.py DATASET --keep-sam2`(기본 모델 = `retrain/autolabel_current.pt`, 328 코드 yolo26x, `--map-codes` 없이)
  를 돌리면 **모델이 추정한 코드가 인스턴스 클래스**로 들어간다(모델 클래스 이름 → 데이터셋 id; 데이터셋에 없는 cap 검출은 버림).
  현장 코드(파일명)와 다르면 툴의 `제품코드 변경…` 에 모델 추정 코드가 보이므로 검수자가 확인해 확정한다 — 자동으로 코드를 바꾸지는 않는다.
  09-23 `field_new_20260923` 에서 확인한 사례: 현장 코드 10T031000NT9(흰 캡)로 들어온 프레임이 실제로는 10K082000NT9(회색 스컬캡) 모양이었고
  모델이 60장 중 59장을 그렇게 찍었다.
- 학습 내보내기는 그대로다: `remap_field_codes.py` 가 확정 프레임의 **state 코드**로 클래스를 다시 쓰므로, 검수자가 확정한 코드가 학습된다.
  학습되지 않은 코드(학습셋에 없음)는 모델이 다른 코드로 찍으므로 검수자가 코드 변경으로 바로잡는다. cap 코드 프레임은 `skip_dropped_class`.

**CAP 학습 제외 (2026-09-23)** — cap 은 현장에서 검사하지 않으므로 학습에서 완전히 뺀다. 데이터셋의 `dropped_names`(5클래스면 자동으로 `cap`)가
기준이고, 내보내기(Ctrl+E, `export --drop-classes`, 기본)는 그 인스턴스를 버리고 names 에서도 빼 id 를 당긴다 → 5클래스 내보내기는
**4클래스(0 b_cvr, 1 h_cvr, 2 hsg, 3 scalp)** 가 된다. `train_round.py` 는 기준 모델(5클래스)에서 cap 만 빠진 목록이면 그대로 학습한다(분류 헤드
재초기화). SLIA 런타임(`yolo_seg_cls_map`)은 클래스 이름으로 동작해 4클래스 모델을 코드 수정 없이 쓴다. 현장 수집(`field_autolabel.py`)은 CAP
프레임과 CAP 코드(newcodes)를 받지 않는다. 검수 데이터셋(`field_data_hole_all_20260921` 등)의 names 는 손대지 않는다(검수 중 id 변경 방지).

### 제품코드 내보내기 → 대분류 5클래스 (`scripts/codes_to_sort5.py`, 2026-09-28)

제품코드 클래스 데이터셋(field_new_* 등)의 내보내기 폴더를 대분류 5클래스(b_cvr, cap, h_cvr, hsg, scalp) 폴더로 바꾼다. 프레임은 같고(하드링크)
라벨 첫 열만 그 프레임 코드(export_manifest.csv)의 대분류 id 로 바뀐다. 대분류는 obj 이름에서 얻는다 (`--map-codes` 와 같은 표).
제품코드 클래스 학습 폴더는 이 5클래스 폴더를 `remap_field_codes.py --names <코드 목록>` 에 주어 만든다.

```bash
python -m mask_reviewer export DATASET OUT_codes --status ok --val 0.1 --mode hardlink --round <라운드>
python scripts/codes_to_sort5.py OUT_codes OUT_sort5
python scripts/remap_field_codes.py --names CODES.yaml --out OUT_merged <기존 5클래스 내보내기> OUT_sort5
```

### 고정 검증용 데이터셋 (`scripts/build_valid_set.py`, 2026-09-28)

제품코드(클래스)마다 확정 프레임 1\~5장을 모아 `valid_class<N>/`(N = 모인 제품코드 수)을 만든다. ★ 대표를 먼저 넣고, 남는 자리는
학습에 안 쓴 프레임(val 분할 → 정제 제외) → 학습에 쓴 프레임 순으로 채운다 (seed 고정). 정제 제외 프레임도 쓴다.
같은 프레임으로 제품코드 클래스(`valid_class<N>/dataset.yaml`)와 대분류 5클래스(`valid_class<N>/sort5/dataset.yaml`) 두 벌이 나온다.
`manifest.csv` 의 `pick`·`train_split` 으로 어떤 프레임이 학습에 쓰였는지 볼 수 있다. 한 제품에 대표가 5장보다 많으면 5장만 들어간다.

```bash
python scripts/build_valid_set.py --names CODES.yaml --out-root ~/jhw/data/SL/yolo26_dataset DATASET [DATASET ...]
yolo segment val model=<모델.pt> data=<valid_class<N>/dataset.yaml> split=val
```

### 검증셋에 검수 결과 반영·평가 (`scripts/update_valid_set.py`, `scripts/eval_valid.py`, 2026-09-29)

학습 폴더를 검수 툴로 검수하면 같은 원본 프레임이 검증셋에도 들어 있을 수 있다. `update_valid_set.py` 는 검수한 학습 폴더의 코드 재지정·편집본·
제외·★ 대표를 검증셋의 같은 프레임에 반영해 새 `valid_class<N>/` 을 만든다 (기존 폴더는 건드리지 않으므로 이름이 같으면 먼저 옮겨 둔다).
겹치지 않는 프레임은 그대로 두고 `manifest.csv` 의 `reviewed` 열로 구별한다. 코드 재지정으로 5장을 넘는 코드는 ★ 대표 → 검수된 프레임 순으로 남긴다.

```bash
python scripts/update_valid_set.py VALID --review <검수한 학습 폴더> --map <검증 태그>=<학습 태그> ... --out-root ~/jhw/data/SL/yolo26_dataset
python scripts/eval_valid.py ~/jhw/data/SL/yolo26_dataset/valid_class130 <모델.pt> [<모델.pt> ...]   # 마스크 mAP·P/R, top-1, 미검출, ms
```

`eval_valid.py` 는 모델 클래스 수로 5클래스(`sort5/`)·제품코드 폴더를 고르고, 클래스 목록이 다른 옛 모델도 이름으로 맞춰 평가한다.

구멍 성능은 mAP 에 거의 안 잡히므로 `scripts/eval_holes.py VALID 모델.pt …` 로 따로 잰다 (2026-10-08): 정답 인스턴스와 예측 마스크를 IoU 0.5 로 짝지은 뒤
정답 구멍(내부 윤곽)마다 예측 마스크에 그 자리가 비어 있는지(50% 이상) 세어 **등가 지름 구간별 재현율**, 예측 구멍의 정밀도, 구멍 합집합 IoU 를 낸다.
`--imgsz` 로 추론 해상도만 바꿔 볼 수 있다. 결과는 `train_results.md` 의 구멍 표에 적는다.
작은 구멍은 1/4 프로토타입 해상도가 병목이라 `exp/train_sort5_aug.py … [imgsz] [scale]` 로 학습 해상도와 scale 범위를 바꿔 학습한다
(r14 = imgsz 1024, scale `0.8,1.7` = 축소는 0.8 까지만·확대는 1.7 유지, jhw 2026-10-08). 1024 로 학습한 모델은 640 추론이 안 되므로 평가·투입 모두 imgsz 를 맞춘다.

수집 현황표는 `scripts/training_data_status.py` 로 만든다 (2026-10-12): 제품코드 324종(CAP 제외)마다 학습(최신 `train_class<N>`)·부족분(60 상한)·현장 수집 누적(`SL_under_predict_auto` 비제외)·검증·검수 대기(최신 `field_new_*`)
·★ 대표 수를 코드순 표로, 대표 프레임은 라벨 윤곽선을 그린 썸네일 갤러리(base64 내장, 클릭 확대)로 단일 HTML(검색·상태·대분류·범위 필터, 열 정렬 포함, 약 8 MB)에 기본 출력 `~/jhw/SL_Inspection_Automation/docs/training_data_status.html` 에 쓴다. 데이터가 바뀌면 다시 돌려 덮어쓴다.
같은 조건의 다른 크기는 `exp/train_sort5_aug.py … 1024 0.8,1.7 <시작 가중치> <batch>`(26x 는 batch 8, 26m 은 GPU 1 에서 batch 4), 제품코드 모델은
`train_codes.py DATA.yaml --base yolo26x-seg.pt --imgsz 1024 --scale 0.8,1.7 --batch 8` 로 돌린다 (r14 비교: 26s·26m·26x 5클래스 + 26x 제품코드).

### none 클래스 프레임 추가 (`scripts/add_none_frames.py`, 2026-09-29)

대분류 5클래스의 1번은 cap 이 아니라 **none**(제품이 아닌 물체: 게이트 조각·상자 등)이다. 제품이 아닌 물체에 제품 마스크가 나오는 것을 줄이려고
검수에서 제품코드를 `gate`·`none` 으로 바꿔 제외한 프레임을 none 으로 학습에 넣는다. 현장 nodet 캡처의 새 사유 `nonecls`(검출이 전부 none 클래스라 버려진 프레임, SLIA §71 2026-10-08)도 같은 "제품 아님" 코드로 다룬다 (`codes_to_sort5.NONE_CODES`).

- 후보가 `--n`(300)보다 많으면 프레임 전체의 DINOv2 임베딩으로 외형이 고르게 남도록 고른다. 10장마다 1장이 val.
- 검수 라벨은 물체 일부에만 있는 경우가 많다. 모델(`--model`, 기본 운영 5클래스 모델)이 찾은 마스크 중 기존 라벨과 안 겹치는 것도 none 으로 넣는다.
  그래도 빠지는 물체가 있으므로 결과 폴더를 검수 툴로 열어 상태 `보류`(메모 "none 자동 라벨")인 프레임을 확인한다.
- 결과는 새 `train_class<N>/` (N 은 none 을 포함한 클래스 수). 제품코드 클래스 목록 맨 뒤에 `none` 이 붙는다 (`codes_none_20260929.yaml`, 325).

```bash
python scripts/add_none_frames.py ~/jhw/data/SL/yolo26_dataset/train_class136 --out-root ~/jhw/data/SL/yolo26_dataset --n 300 \
    --sources ~/jhw/data/SL/field_new_20260923 ~/jhw/data/SL/field_data_hole_all_20260921 \
    --pools ~/jhw/data/SL_under_predict_auto ~/jhw/data/SL_under_predict ~/jhw/data/SL_under_predict_yolo1
```

검수가 끝나면 none 프레임 일부를 고정 검증셋으로 옮기고, 학습 폴더는 검수를 반영해 다시 만든다 (제외 프레임과 옮긴 프레임이 빠진다).

```bash
python scripts/move_none_to_valid.py ~/jhw/data/SL/yolo26_dataset/valid_class143 --train <검수한 학습 폴더> --out-root ~/jhw/data/SL/yolo26_dataset --n 10
python scripts/cap_per_code.py <검수한 학습 폴더> --out-root ~/jhw/data/SL/yolo26_dataset --exclude-stems <새 검증 폴더>/moved_from_train.txt
```

학습에만 있고 검증에 없는 제품코드는 `move_codes_to_valid.py` 로 검증에 넣는다 (2026-10-15). 코드마다 학습 프레임이 6장 이상이면 5장을
학습에서 빼서 옮기고(★ 대표는 학습에 남기고 DINOv2 다양성으로 선택), **5장 이하면 빼지 않고 검증에 중복으로 넣는다** (jhw). 옮긴 stem 은
`moved_from_train.txt`(→ `cap_per_code.py --exclude-stems`), 중복 stem 은 `dup_in_train.txt`(→ `set_train_val.py --allow-overlap`) 에 남고
코드별 내역은 `move_report.csv` 다.

```bash
python scripts/move_codes_to_valid.py <검증 폴더> --train <검수한 학습 폴더(상한 전 전체본)> --out-root ~/jhw/data/SL/yolo26_dataset   # --codes auto
python scripts/cap_per_code.py <검수한 학습 폴더> --out-root ~/jhw/data/SL/yolo26_dataset --exclude-stems <새 검증 폴더>/moved_from_train.txt
python scripts/set_train_val.py <새 학습 폴더> --valid <새 검증 폴더> --allow-overlap <새 검증 폴더>/dup_in_train.txt
```

### 고정 검증셋을 학습과 분리하고 학습의 val 로 쓰기 (`rebuild_valid_disjoint.py`, `set_train_val.py`, 2026-10-01)

고정 검증셋은 학습 폴더(train)와 겹치지 않아야 한다. ★ 대표는 학습에 남기므로 검증셋에서는 뺀다.

- `rebuild_valid_disjoint.py VALID --train TRAIN --cands <상한 전 학습 폴더> --sources <검수 데이터셋> --pools <이미지 폴더>` —
  VALID 에서 TRAIN 에 있는 프레임을 빼고, 뺀 만큼 코드당 최대 5장을 비학습 프레임으로 채운다 (① 상한에서 빠진 검수 프레임 → ② 정제 제외 확정 프레임).
  새로 넣은 프레임은 보류 + 메모로 표시되므로 검수 PC 에서 확인한다. 후보가 없는 코드는 빠진다.
- `edge_gate_autolabel.py DATASET` — 라벨 없는 가장자리 조각을 현재 5클래스 모델로 검출해 같은 규칙에 통과시킨다 (10% 미만 → none 추가,
  10% 이상 → 추가 안 함). 이미지 가장자리(`--border-px` 3)에 닿은 조각은 크기와 관계없이 none 으로 추가한다 (10-06, `--no-border-all` 로 끔). 학습·검증 폴더 양쪽에 돌리고 `edge_gate_report.csv` 가 남는다. 새 폴더를 만들 때마다 다시 돌린다.
- 학습·검증 생성 스크립트는 가장자리 제품 규칙을 적용한다: 인스턴스가 둘 이상이면 중심에 가장 가까운 인스턴스가 가운데 제품이고, 나머지 중 면적이
  가운데 제품의 10% 미만이면 none 으로 바꾼다 (`codes_to_sort5.edge_none_rule`, 10-01 밤 30%→10%).
- 검증셋 생성·반영 스크립트는 프레임 코드와 같은 코드의 인스턴스가 둘 이상이면 가장 넓은 것만 남긴다 (`codes_to_sort5.drop_same_code_dups`, 가장자리에 잘린
  같은 제품은 평가에서 뺌). 다른 코드·none 인스턴스는 그대로 둔다.
- `set_train_val.py TRAIN --valid VALID` — 학습 폴더의 val 분할을 train 에 합치고 dataset.yaml 의 val 을 검증 폴더로 돌린다. 겹치는 프레임이 있으면 멈춘다.
  이후 학습(train_codes.py·exp/train_sort5_aug.py)은 이 dataset.yaml 을 그대로 쓰면 되고, 학습 중 val 수치가 곧 고정 검증 수치다.

```bash
python scripts/rebuild_valid_disjoint.py ~/jhw/data/SL/yolo26_dataset/valid_class144 --train ~/jhw/data/SL/yolo26_dataset/train_class137 \
    --cands ~/jhw/data/SL/yolo26_dataset/train_class139 --sources ~/jhw/data/SL/field_new_20260923 ~/jhw/data/SL/field_data_hole_all_20260921 \
    --pools ~/jhw/data/SL_under_predict_auto ~/jhw/data/SL_under_predict ~/jhw/data/SL_under_predict_yolo1 --out-root ~/jhw/data/SL/yolo26_dataset
python scripts/set_train_val.py ~/jhw/data/SL/yolo26_dataset/train_class137 --valid ~/jhw/data/SL/yolo26_dataset/valid_class130
```

### 제품코드별 장수 상한 (`scripts/cap_per_code.py`, 2026-09-29)

클래스 균형을 위해 학습 폴더에서 제품코드마다 상한(기본 60장)까지만 남긴 새 폴더 `train_class<N>/` 을 만든다. 원본 폴더는 건드리지 않는다.

- 검수 반영: 검수 툴로 학습 폴더를 열어 고친 것(제외·편집본·코드 재지정)을 먼저 반영한다. 제외 프레임은 빠진다.
- 고르는 법: 상한을 train/val 비율대로 나누고(val 이 있으면 최소 1장), ★ 대표 → 사람이 고친 프레임 → 나머지 순으로 채운다. 자리가 모자란
  단계에서는 물체 크롭의 DINOv2 임베딩을 남은 자리 수만큼 k-means 로 묶어 묶음마다 중심에 가장 가까운 한 장을 고른다. 비슷한 프레임이 몰린 곳은 줄고 드문 외형은 남는다.
- ★ 대표는 `--exemplars <TAG>=<원본 검수 데이터셋>` 으로 원본의 `review_state.json` 에서 가져온다 (학습 폴더 stem 이 `<TAG>__<원본 stem>`).
  결과 폴더의 `review_state.json` 에 대표·확정으로 적혀 검수 툴 목록의 ★ 와 `대표` 필터로 볼 수 있다.
- 상한 이하인 코드는 전부 남긴다. none 프레임에는 상한을 걸지 않는다. `--exclude-stems <파일>` 의 stem 은 뺀다 (검증셋으로 옮긴 프레임). `cap_report.csv` 에 전 프레임의 남김 여부와 사유(`exemplar`, `human`, `diverse`, `over_cap`, `under_cap`, `reject`)가 남는다.

```bash
python scripts/cap_per_code.py ~/jhw/data/SL/yolo26_dataset/train_class139 --out-root ~/jhw/data/SL/yolo26_dataset --cap 60 \
    --exemplars field_new_export_20260928=~/jhw/data/SL/field_new_20260923 holes_all_export_r3=~/jhw/data/SL/field_data_hole_all_20260921
```

## 순환 라벨링 (대표 1장 → 자동 라벨 → 검수 → 재학습)

제품마다 잘 맞는 라벨 한 장만 사람이 만들고, 나머지는 자동으로 채운 뒤 검수만 하는 흐름이다.

1. **대표 지정** — 제품별로 마스크가 정확한 이미지를 골라(필요하면 SAM2·브러시로 고쳐서) `R` 로 ★ 대표 지정.
   현재 라벨이 편집본으로 저장되고 확정된다. 자세가 다른 장이 있으면 제품당 2\~3장 지정해도 된다.
2. **SAM2 대표 전파** (`자동 → SAM2 대표 전파…`, Ctrl+P) — 대표 마스크를 같은 제품의 보류 이미지로 전파해
   `labels_auto/` 에 쓴다 (장당 약 0.3초, GPU). 대표가 여럿이면 각각 전파해 객체 점수가 가장 높은 결과를 쓴다.
   대표 1장 + 대상 1장을 두 프레임 영상으로 넣는 쌍 전파라서, 여러 장을 한 줄로 전파할 때 생기는 메모리 표류가 없다.
   원본 의사 라벨이 잘린 부위(밝은 캡 등)도 대표 모양을 따라 채워진다.
   대상은 "보류이고 편집본·대표가 아닌 이미지"다. 대화상자의 범위 항목은 `보류 N장 중 대상 M장` 으로 보여 주고, 빠진 장은
   이유(편집본·자동 라벨 있음)를 같이 적는다. 대상이 0이면 전파를 시작하지 않고 이유를 알린다 — 흔한 경우는 (a) 현재 제품에 ★ 대표가
   없음(`제품코드 변경…` 으로 코드를 바꾼 이미지는 **바뀐 코드**의 대표를 쓴다. 바꾼 뒤 그 코드에 R 로 대표를 지정해야 한다),
   (b) 보류 이미지에 편집본이 있음. 편집본은 자동 라벨보다 우선하므로 기본 대상에서 빠지는데, 대화상자의
   **"편집본이 있는 보류 이미지도 포함 — 그 편집본은 삭제하고 전파 결과로 대체"** 를 켜면 편집본이 있는 보류 이미지(인스턴스를 모두 지운 뒤
   넘어가 남은 **빈 편집본** 포함)에도 다시 전파한다. 사람이 고친 마스크가 지워지므로 다시 전파할 이미지만 보류로 두고 실행한다.
   빈 편집본만 있으면 기본으로 켜져 있고, 사람이 고친 편집본이 하나라도 있으면 꺼져 있다 (2026-10-15; 전에는 빈 편집본만 넣을 수 있었다).
   CLI 는 `--include-edited`.
3. **검수** — 목록 필터 `자동 라벨`, 정렬 `원본과 차이 큰 순` 으로 두고 위에서부터 확인. 자동 라벨마다 원본 의사 라벨과의
   차이(1−IoU)가 기록되며, SAM2 가 원본을 크게 고친 장(잘린 부위를 채웠거나, 잘못 잡았거나)이 앞에 온다. 원본과 거의 같은 장은
   화면에서도 달라 보이지 않는 것이 정상이다. SAM2 객체 점수는 거의 항상 0.99 이상이라 정렬 기준으로는 쓸모가 적다.
   맞으면 `Space`(자동 라벨이 그대로 확정), 틀리면 고친 뒤 `Space`(편집본이 자동 라벨을 덮음). 잘 고친 장은 `R` 로 대표에
   추가해 2 를 다시 돌린다. `자동 → 현재 이미지 자동 라벨 삭제` 로 원본으로 되돌릴 수 있다.
   이 기능이 들어가기 전에 만든 자동 라벨은 툴을 닫고 `python3 -m mask_reviewer rescore DATASET` 으로 차이를 소급 계산한다
   (툴이 열려 있으면 `review_state.json` 을 서로 덮어쓴다).
4. **내보내기** (Ctrl+E, 확정만, val 비율 0.1 이상) → **재학습** (같은 환경, install.md §3):
   ```bash
   conda activate yolo_mask_reviewer
   python scripts/train_round.py OUT_DIR                       # 기준: SL_Inspection_Automation/models/yolo26s_best_20261007_aug3.pt
   python scripts/train_round.py OUT_DIR --extra-data /path/원본학습셋/data.yaml --epochs 30   # 원본 학습셋과 함께 (권장)
   ```
   결과는 `runs/round_<일시>/<기준 모델 이름>_round_<날짜>.pt`. 검수분만으로 학습하면 다른 제품을 잊을 수 있어
   백본 10개 층을 동결하고 lr 을 낮춰 두었지만, 원본 학습셋이 있는 PC 에서는 `--extra-data` 로 함께 학습한다.
   클래스 이름·순서가 기준 모델(b_cvr, cap, h_cvr, hsg, scalp)과 다르면 중단한다.
5. **재추론** — 새 모델로 아직 보류인 이미지의 자동 라벨을 갱신하고 3 으로 돌아간다:
   ```bash
   CUDA_DEVICE_ORDER=PCI_BUS_ID python scripts/relabel_with_model.py DATASET --keep-sam2   # 기본 --model retrain/autolabel_current.pt, --device 1 (4070 Ti)
   ```
   다른 모델은 `--model` 로. 5클래스 데이터셋에 제품코드 모델을 쓰려면 `--map-codes`. SAM2 전파 결과를 남기려면 `--keep-sam2`. 점수는 검출 conf 평균, 원본 대비 차이도 함께 기록되며 툴에서 `⟳` 와 `yolo:<모델>` 로 표시된다.
6. 라운드를 반복하다 검수 통과율이 충분해지면 round 가중치를 `SL_Inspection_Automation/models/` 에 넣고
   운영 코드의 `yolo_base_model` 을 바꾼다 (스크립트가 자동으로 복사하지 않는다).

## 내보내기 (Ctrl+E)

```
OUT/
  images/train, images/val     (val 비율 0 이면 images/ 평면 — 학습 서버에서 분할)
  labels/train, labels/val     편집본은 마스크→폴리곤(단순화 eps 0.7px, 면적 하한 없음), 미편집은 원본 그대로
  dataset.yaml                 path/train/val/names (원본 names 에서 학습 제외 클래스 dropped_names·cap 을 뺀 목록, id 당김; 2026-09-23)
  export_manifest.csv          stem, code, split, status, edited, label_src(reviewed/auto/original), n_inst, source
```

- 포함 상태 기본 = 확정만. 라벨은 편집본 > 자동 > 원본 순으로 유효한 것을 쓴다. val 분할은 제품코드별 층화(seed 고정).
  이미지는 복사/하드링크/심볼릭링크 선택.
- 떨어진 조각이 여럿인 마스크는 ultralytics 방식으로 한 폴리곤에 잇는다(구멍은 무시).
- `dataset.yaml` 의 `path` 는 이 PC 절대경로다. 다른 PC 로 옮기면 경로를 고친다 ([install.md](install.md) §5).

## 원본 학습셋이 없을 때 — 의사 라벨 리허설 + 보수적 파인튜닝 (B+C, 2026-09-18)

운영 모델(당시 `yolo11s_best_20260326.pt`, 2026-09-29 삭제)의 원본 학습셋(`large_sort_seg.yaml`)이 없으면 검수분만으로 학습했을 때 다른 제품·클래스를 잊는다.
대신 현장 성공 프레임을 기준 모델로 의사 라벨링해 "지금 잘하는 것" 을 함께 학습시키고(자기 증류), 게이트로 잊음을 잰다.

```bash
~/jhw/data/SL/scripts/fetch_field_data.sh 20260918          # 현장 PC 하루치 회수 (json → 로그 → raw → overlay, 재실행 시 이어받기)
conda activate yolo_mask_reviewer
python scripts/build_rehearsal_set.py ~/jhw/data/SL/field/20260918 --out ~/jhw/data/SL/rehearsal_20260918   # 리허설 + 게이트셋
FIELD=... REH=... REV=~/jhw/data/SL/reviewed_20260918 TAG=20260918 scripts/round_bc.sh                          # 학습 2종 + 게이트
```

- `build_rehearsal_set.py`: 성공 프레임(raw+json)을 제품별 시간 균등으로 `--per-code`(기본 60)장 뽑아 ROI 크롭·기준 모델 추론.
  top-1 conf < 0.2 이거나 json `large_sort` 와 클래스가 다른 프레임은 **제외**(빈 라벨은 배경 학습이 되므로 쓰지 않음),
  top-1 외 인스턴스는 conf ≥ 0.3 이고 겹치지 않을 때만. 두 톤 실패 제품(§21-bt)은 성공 프레임에도 누락 편향이 있어 기본 제외(`--exclude-codes`).
  `gate/` 는 학습에 쓰지 않는 제품별 `--gate-per-code`(기본 15)장 — 보존 게이트용.
- `train_round.py`: `--optimizer AdamW` 기본. ultralytics `auto` 는 lr0 를 무시하고 0.0011 로 바꾸므로 lr0 ≤ 1e-4 를 지키려면 명시해야 한다.
  `warmup_bias_lr` 0 (기본 0.1 은 사전학습 bias 를 흔든다).
- `eval_gates.py` → `gate_report_<TAG>.md`: ① 보존 = 게이트셋에서 새 모델 top-1 이 기준 모델과 IoU ≥ 0.95 인 비율(목표 99%)·클래스 일치,
  ② 회복 = 검수 val(사람 라벨) GT 인스턴스별 IoU(기준 vs 새), ③ 클래스별 mAP50(M) (리허설 val·검수 val, 하락 0.5pt 이내 목표).
- 한계: 현장에 **cap 제품이 없어 cap 은 리허설·게이트 모두 불가**. freeze·저 lr 로 드리프트를 줄일 뿐 cap 보존은 측정하지 못한다.

## 현장 상시 회수 → 자동 제외 → SAM2 대표 전파 오토라벨 (field_autolabel, 2026-09-19)

운영 모델이 웬만한 것은 잡는 단계에서, 현장 실패 프레임만 계속 가져와 사람 손 없이 학습 폴더까지 만드는 파이프라인이다.
`scripts/field_autolabel.py` (env `yolo_mask_reviewer`, install.md §2\~3 — SAM2 의 pip 이름은 `SAM-2` 다).

```bash
scripts/field_autolabel.sh                      # 한 사이클 (어제·오늘). flock 으로 중복 실행 방지, 로그 ~/jhw/data/SL/autolabel/logs/<날짜>.log
python scripts/field_autolabel.py run 20260919  # 날짜 지정 / fetch·collect·exclude·propagate·export·status·refit 단계별 실행
*/30 * * * * ~/jhw/yolo_mask_reviewer/scripts/field_autolabel.sh   # crontab (30분 주기)
```

1. **fetch** — 현장 PC `save_pose_debug/<날짜>/` 에서 실패 프레임만(코드 raw 인데 json 없음 = fitfail, `nodet_*` = 검출 없음, 사유 `none`·`nonecls`·`gate`) rsync. 인식기가 `<stem>_skip.json` 으로 표시한 프레임(언로딩 오류·CAP, SLIA §21-cc)은 받지 않는다.
   2분 이내 파일은 건너뛰고(처리 중), 받은 것은 다시 받지 않는다. 성공 프레임·overlay 는 받지 않는다 (하루 51GB → 실패분 약 5GB).
2. **collect** — `collect_yolo_hard_cases.py` 를 이 PC 에서 돌려(현장 GPU 를 쓰지 않음) 누적 데이터셋 `~/jhw/data/SL_under_predict_auto/` 에 추가.
   검수 PC 에서 이미 본 stem(`SL_under_predict/`·`field/SL_under_predict_field/` manifest)은 뺀다. 사이클당 제품별 `--max-per-code`(기본 30) + (날짜, 제품) 누적 상한 `AL_DAILY_CAP`(60, 시간 균등) — 시간 균등 샘플이 사이클마다 달라져 무한히 늘지 않게.
3. **exclude** — 검수 PC 판정(`~/jhw/data/SL_under_predict/review_state.json` 의 ok 2,179 / reject 177)으로 학습한 로지스틱 분류기.
   특징은 **DINOv2 ViT-S/14 임베딩(전체 이미지 384 + 가장 큰 인스턴스 크롭 384)** + n_det·conf·fill·가장자리 걸침 — 현장 YOLO 임베딩은 뒤집힌 제품·상자를 거의 못 갈랐다
   (코드 있는 reject 재현율 0.19 → 0.81). 5-fold 교차검증에서 reject 정밀도 ≥ 0.9 가 되는 임계값(0.50)만 자동 제외: `none`(가장자리 잘림·빈 벨트) 97/99,
   `gate` 21/21, 코드 있는 fitfail(뒤집힘·상자·다른 부품) 46/57. 나머지는 보류로 사람에게. 보고 `autolabel/exclude_clf_report.md`, 재학습 `refit`.
   **뒤집힌 제품은 자세 추정·인식 결과를 오염시키므로 학습에서 뺀다** (2026-09-19 지시) — reject 기준에 포함돼 있다.
4. **propagate** — 대표 GT = 검수자가 ★ 로 지정한 프레임(편집본 우선) + ★ 없는 제품은 확정 export 에서 보충 → `~/jhw/data/SL/exemplars/`.
   잘못 지정된 ★(뒤집힌 제품 2장, 캡 gate 프레임 2장)은 `AL_EXEMPLAR_DROP` 로 뺀다(검수 PC 에서 ★ 를 고치면 비운다).
   **대표 선택은 코드가 아니라 외형(DINOv2 전체 이미지 코사인 유사도)으로 한다** — 현장 코드는 언로딩 방향·오인식으로 섞여 있어(10H23x/24x 6종, 10J311/312 등) 믿을 수 없다.
   같은 6자리 코드 대표와 유사도 ≥ 0.5 이면 그중 상위 3장, 아니면 전체 대표에서 상위 3장. 다른 코드 대표가 같은 코드 최고보다 0.1 이상 더 비슷하면 `code-mismatch(<코드>)` 로 표시(라벨은 닮은 대표의 클래스로 — 프레임에 실제로 있는 물체 기준).
   인스턴스 수가 비슷한 순으로 SAM2 쌍 전파해 객체 점수 최고를 채택. 확정 조건: 점수 ≥ 0.9, 후보 YOLO(`retrain/current.pt`) 와 클래스 무관 합집합 IoU ≥ 0.6(검출 없으면 생략), 대표 인스턴스 대비 면적 비율 0.4\~2.5(캡 인스턴스가 하우징에 얹히는 표류 방지).
   클래스는 사람이 만든 대표를 믿는다(후보 YOLO 클래스와 교차 확인하면 실패 프레임의 정상 마스크가 대거 보류됨). 대표·검출 모두 없으면 pending(auto-none).
5. **export** — ok 만 `~/jhw/data/SL_under_predict_auto_yolo/` 로 (하드링크, 제품 층화 val 0.1, 매번 새로). 학습은 `train_round.py ... --extra-data` 로 섞는다.

- 누적 데이터셋은 이 툴 형식 그대로라 GUI 로 열어 자동 판정을 뒤집을 수 있다 (메모 `auto-ok …`/`auto-exclude p=…`/`auto-pending …`).
  사람이 정한 상태·편집본은 다음 사이클에서 건드리지 않는다 (상태 없는 새 이미지만 판정).
- 사이클 요약 `autolabel/cycles.csv`, 현황 `python scripts/field_autolabel.py status`. 규칙·분류기·대표를 바꾼 뒤에는 `redo` 로 파이프라인 판정분(사람 판정 제외)을 전부 다시 판정한다.
- **재검수 묶음** `scripts/make_review_bundle.py` → `~/jhw/data/SL/for_review_<날짜>/` (툴 형식): A 코드 혼동 제품군의 확정 프레임·★, B 뺀 ★, C 코드불일치 표본(쌍당 6장)·코드 있는 자동 제외·보류.
  검수 PC 와는 `scripts/review_sync.sh` 로 학습 PC 에서 직접 주고받는다(SSH 별칭 `REVIEW_PC`, 2026-09-20): `push-bundle <묶음>` → 검수 PC 에서 `./run.sh` 로 ★ 재지정·판정 →
  `pull-bundle <이름>` → `scripts/apply_review_bundle.py <묶음>`(검수셋·자동셋에 반영) → `exemplars/` 삭제 → `refit` → `redo` → `push-ref`(검수 PC 원본을 이 PC 상태로 맞춤).
- 한계: 대표 1장에 인스턴스 1개면 화면 가장자리의 두 번째 물체는 라벨되지 않는다(배경 학습). 제외 분류기는 `none` 유형 외에는 보수적이라 보류가 쌓이면 GUI 로 정리한다.

### 제품코드별 상한 채우기 (`newcodes`, 2026-09-22)

`run` 은 fetch 다음에 `newcodes` 를 돈다: 현장 `save_pose_debug/<날짜>/` 의 **인식 성공 프레임**(json 있음, 인식기가 `_skip.json` 으로
수집 제외 표시한 프레임은 뺌) 파일명에서 12자리 코드를 뽑아, 코드마다 보유 수 — **학습 데이터 최신본**(`AL_COUNT_DS`, 기본
`yolo26_dataset/` 의 가장 최근 `train_class<N>`; 옛 `train_current` 링크는 10-16 에 없앰)의 프레임에 그 뒤(학습 데이터의 가장 늦은 촬영일 다음 날부터) 새로 모은 DS 프레임을
더한 것, 재지정 코드 기준·reject 제외 (2026-09-29; 그전에는 `AL_KNOWN_DS` 전체를 세어 정제·검수에서 빠진 프레임까지 보유로 쳤다) — 가 **`AL_NEWCODE_CAP`(60) 미만이면 부족분만큼** 시간 균등으로 raw+json 을 회수한다. 미수집 코드(보유 0)와 60장 미만
코드를 같은 규칙으로 채우므로, 이미 모은 코드도 60장이 될 때까지 계속 모인다. json 의 런타임 마스크(`mask_rle`)를 ROI 로 잘라
라벨(대분류 = json `large_sort`)로 써서 DS 에 넣는다 (reason `newcode`, 보류, 메모 "★ 대표 필요"). 검수 PC 에서 이 프레임들로 ★ 대표를
만들면 이후 전파에 쓰인다. 누적 수집 수는 `$AL_STATE/newcodes.json`(코드별 n·first·last).
`python scripts/field_autolabel.py newcodes [날짜...]` 로 단독 실행할 수 있다.
기준 데이터셋에 `images/` 가 없어도(2026-09-29 정리: 라벨·검수 상태만 보관) `manifest.csv` 와 `review_state.json` 만으로 센다.

**원래 코드 → 재지정 코드 대응표(code_alias, 2026-09-23)**: 현장 json 의 코드가 틀린 제품(예 10K091 → 검수에서 10K081)은 현장에서
계속 원래 코드로 나오므로, 검수된 기준 데이터셋(`AL_KNOWN_DS`)에서 사람이 바꾼 코드를 집계해 대응표를 만든다 — 원래 코드의 전체
프레임(제외 제외) 중 80% 이상이 같은 코드로 바뀌었고 3장 이상이면 채택, 서로 맞바꾼 쌍(LH/RH 개별 교정)은 제외. `newcodes` 는
현장 코드를 대응표로 바꿔 세고 저장하며(state code + 메모 "현장 코드 A → 대응표 B"), `run` 은 collector 로 들어온 실패 프레임에도
적용한다(사람이 바꾼 코드는 그대로). 표는 `$AL_STATE/code_alias.json`, 손으로 고치려면 `code_alias_manual.json`({원래: 재지정})이 우선.
`python scripts/field_autolabel.py codes [--apply-alias]` 로 표를 보고 DS 에 적용한다.

주기: 현장 PC 의 `save_pose_debug` 는 50GB 상한에서 오래된 파일부터 지워지는데 2026-09-22 실측으로 시간당 raw 약 1,400\~1,600장
(프레임당 raw+png+json 약 6.4MB)이라 **보존 창이 약 6시간**이다. 30분 cron(사이클 약 2분)이면 한 사이클을 건너뛰어도 사라지기 전에
본다. 보존 창이 30분 근처로 줄면(촬영량 증가·상한 축소) cron 간격을 줄여야 한다.

### 수집 ROI 가 바뀌었을 때 다시 자르기 (`scripts/recrop_roi.py`, 2026-10-12)

현장 `detector_process_roi` 는 SL Pose Monitor 의 [ROI 설정] 으로 바뀌어 `cam_intrinsics/SL/roi_ui.yaml` 에 저장된다 (2026-09-23 부터
`628,191,686,686`). 수집 파이프라인의 `AL_ROI` 기본값(`605,190,685,685`)으로 잘린 검수 데이터셋은 이 스크립트로 새 ROI 에 맞춘다.

```bash
python scripts/recrop_roi.py DS --dry      # 대상·누락만 센다
python scripts/recrop_roi.py DS            # 기본 --old 605,190,685,685 --new 628,191,686,686 --raw-root ~/jhw/data/SL/field
CUDA_DEVICE_ORDER=PCI_BUS_ID python scripts/relabel_with_model.py DS --model <오토라벨 모델> --device 1   # 보류 프레임 labels_auto 재추론
```

- 원본 FHD raw(`field/<날짜>/save_pose_debug/<실행>/<idx>_<코드>_raw.png`, stem 의 `…__` 접두는 무시)에서 새 ROI 로 다시 자른다.
  **지금 이미지가 raw 의 옛 ROI 자리와 픽셀 단위로 같을 때만** 바꾸고, 다르거나 raw 가 없으면 건너뛰어 `recrop_skipped.csv` 에 남긴다.
- `labels/`·`labels_auto/`·`labels_reviewed/` 의 폴리곤은 마스크로 그려 옛/새 ROI 차이만큼 옮긴 뒤 다시 폴리곤으로 쓴다 (구멍 유지).
  새 ROI 밖으로 나간 인스턴스는 사라지고, 새 ROI 에만 들어오는 띠(오른쪽 23px)는 라벨이 없으므로 보류 프레임은 `relabel_with_model.py` 로
  labels_auto 를 다시 만든다. 확정·편집본은 옮긴 라벨 그대로다.
- 끝나면 `dataset.yaml` 머리에 기록이 붙는다. 검수 PC 에 올라가 있는 데이터셋이면 `review_sync.sh pull-ref` 로 상태를 먼저 가져온 뒤
  재크롭하고 `push-bundle` 로 통째로 보낸다 (검수 PC 의 `.thumb_cache/` 는 지워야 섬네일이 새 크롭으로 바뀐다).

## 자동 재학습 (auto_retrain, 4시간 cron, 2026-09-19)

field_autolabel 이 모은 ok 데이터로 직전 기준 모델에서 이어 파인튜닝하고, 게이트를 통과하면 다음 기준 모델로 승격한다 (`scripts/auto_retrain.py`, env `yolo_mask_reviewer`).

```bash
scripts/auto_retrain.sh                    # 한 번 (새 ok 데이터가 20장 미만이면 건너뜀)
python scripts/auto_retrain.py --force     # 데이터 변화 없어도 학습
python scripts/auto_retrain.py --status    # current.pt 와 이력
0 */4 * * * ~/jhw/yolo_mask_reviewer/scripts/auto_retrain.sh    # crontab
```

1. **스냅샷** — `SL_under_predict_auto_yolo/` 를 field_autolabel 잠금(flock) 아래 하드링크 복사해 학습 중 덮어쓰기를 막는다. stem 목록 해시가 직전과 같으면 건너뜀.
2. **학습** — `train_round.py`: 검수 확정 `SL_under_predict_yolo1` + 리허설(18일·신규 제품) + 스냅샷, base = `~/jhw/data/SL/retrain/current.pt`
   (처음엔 `models/yolo26s_best_20261007_aug3.pt`), freeze 0 · AdamW lr0 1e-4 · 15 epoch. 결과 `runs/auto_<TAG>/`.
3. **게이트** — `eval_gates.py` base = current.pt 대비: ① 18일 게이트셋 보존(top-1 IoU≥0.95 비율) ≥ 0.90, ② 19일 신규 val 87장 평균 IoU 가 base 보다 0.01 이상 안 떨어짐.
4. **승격** — 통과하면 `current.pt` 심볼릭링크를 새 best.pt 로 바꾼다. 다음 재학습의 base 이자 field_autolabel 의 후보 YOLO(`AL_CAND_MODEL` 기본)가 된다.
   실패하면 유지. **현장 적용(models/ 등록, main() 교체)은 자동으로 하지 않는다** — `retrain/history.csv` 와 `gate_<TAG>.md` 를 보고 사람이 결정.

- 이력 `~/jhw/data/SL/retrain/history.csv` (tag, base, 자동 라벨 수, 게이트 값, promoted), 학습 로그 `train_<TAG>.out`, 래퍼 로그 `retrain/logs/<날짜>.log`.
- 리허설 세트는 고정(18일 + 19일 신규 제품)이다. 제품군이 크게 바뀌면 `build_rehearsal_set.py` 로 새 리허설을 만들고 `RT_REH` 에 추가한다.
- 임계값·경로는 환경변수(`RT_GATE1_MIN`, `RT_GATE2_DROP`, `RT_MIN_NEW`, `RT_REH`, `RT_INIT_BASE` …)로 바꾼다.
