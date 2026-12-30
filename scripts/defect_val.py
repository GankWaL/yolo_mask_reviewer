#!/usr/bin/env python3
"""학습 중 검증(val)의 마스크 채점을 입력 해상도로 한다 (2026-12-29).

ultralytics SegmentationValidator 는 예측·정답 마스크를 proto 해상도(입력의 1/4)로 줄여 IoU 를 잰다. 긴 변 11px 인 spot 은 3px 가 되어
위치가 맞아도 IoU 0.5 를 넘지 못한다. dataset_ring_20261228 seed 1 last.pt: spot 마스크 AP50 0.381(1/4) → 0.874(입력 해상도), 상자 0.873.
save_json 을 켜면 원해상도로 채점하지만 예측 전체를 JSON 으로 모으므로, 채점 함수만 바꾼다. 학습 손실·가중치 갱신에는 영향이 없고
results.csv 의 (M) 지표와 best.pt 선택만 달라진다. 이 옵션 전후 run 의 (M) 지표는 서로 비교하지 않는다.
"""


def install_native_mask_val():
    from ultralytics.models.yolo.segment.val import SegmentationValidator
    from ultralytics.utils import ops
    if getattr(SegmentationValidator, '_native_mask_val', False):
        return
    orig = SegmentationValidator.init_metrics

    def init_metrics(self, model):
        orig(self, model)
        self.process = ops.process_mask_native   # 정답 마스크도 _prepare_batch 가 입력 크기로 맞춘다

    SegmentationValidator.init_metrics = init_metrics
    SegmentationValidator._native_mask_val = True
