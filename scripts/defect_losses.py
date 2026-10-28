#!/usr/bin/env python3
"""yolo26-seg 결함 학습용 손실 변형 — 인스턴스 마스크 BCE 에 Dice 를 섞는다 (2026-10-23).

ultralytics 의 v8SegmentationLoss.single_mask_loss 는 인스턴스마다 "bbox 안 BCE 평균 ÷ bbox 면적" 만 쓴다. 면적으로 나눠 작은 인스턴스는
키워 주지만 큰 얼룩(streak)은 가중이 작아지고, 가는 선은 픽셀 BCE 가 거의 0 이어도 모양이 끊길 수 있다. 여기서는 같은 bbox 크롭 안에서
인스턴스별 soft Dice(1 − (2·Σp·g + 1)/(Σp + Σg + 1)) 를 더해 `seg = Σ(BCE/면적) + dice_weight·Σ Dice` 로 만든다 (그 뒤 ÷ 양성 anchor 수, × hyp.box 는 원본 그대로).
결과 CSV 의 seg_loss 열에 Dice 가 포함된다 (열은 늘지 않음).

쓰는 법 — 학습 프로세스 안에서 ultralytics 의 SegmentationModel.init_criterion 을 바꿔 끼운다 (체크포인트에는 손실이 저장되지 않으므로 best.pt 는 보통 모델):
    from defect_losses import install_dice_seg_loss
    install_dice_seg_loss(dice_weight=1.0)
    YOLO(...).train(...)
클래스 가중(cls BCE)은 ultralytics 기본 인자 `cls_pw`(0~1, 역빈도^cls_pw 를 평균 1 로 정규화) 로 켠다 — 별도 코드 없음.
"""
import torch
import torch.nn.functional as F

from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils.loss import E2ELoss, v8SegmentationLoss
from ultralytics.utils.ops import crop_mask


class DiceSegLoss(v8SegmentationLoss):
    """v8SegmentationLoss + 인스턴스 Dice. dice_weight 는 클래스 속성 (install_dice_seg_loss 가 설정)."""
    dice_weight = 1.0
    smooth = 1.0

    def single_mask_loss(self, gt_mask, pred, proto, xyxy, area):
        pred_mask = torch.einsum("in,nhw->ihw", pred, proto)                      # (n, H, W) 로짓
        bce = F.binary_cross_entropy_with_logits(pred_mask, gt_mask, reduction="none")
        loss = (crop_mask(bce, xyxy).mean(dim=(1, 2)) / area).sum()               # 원본 항
        if self.dice_weight > 0:
            box = crop_mask(torch.ones_like(gt_mask), xyxy)                        # crop_mask 는 제자리 연산이라 sigmoid 출력에 직접 쓰지 않는다
            p = pred_mask.sigmoid() * box
            g = gt_mask * box
            inter = (p * g).sum(dim=(1, 2))
            denom = p.sum(dim=(1, 2)) + g.sum(dim=(1, 2))
            dice = 1.0 - (2.0 * inter + self.smooth) / (denom + self.smooth)
            loss = loss + self.dice_weight * dice.sum()
        return loss


def _init_criterion(self):
    """SegmentationModel.init_criterion 대체: E2E(one2many+one2one) 면 E2ELoss 로 감싼다 (원본과 같은 분기)."""
    return E2ELoss(self, DiceSegLoss) if getattr(self.model[-1], "one2one_cv2", None) is not None else DiceSegLoss(self)


def install_dice_seg_loss(dice_weight=1.0, smooth=1.0):
    """현재 프로세스의 ultralytics SegmentationModel 이 DiceSegLoss 를 쓰게 한다. 단일 GPU 학습(같은 프로세스)에서만 유효 — DDP 는 서브프로세스라 적용되지 않는다."""
    DiceSegLoss.dice_weight = float(dice_weight)
    DiceSegLoss.smooth = float(smooth)
    SegmentationModel.init_criterion = _init_criterion
    return DiceSegLoss


if __name__ == '__main__':
    # 합성 검사: dice_weight 0 이면 원본과 같은 값, >0 이면 커지고, 완벽 예측에서 Dice 항 ≈ 0
    torch.manual_seed(0)
    n, k, h, w = 3, 32, 56, 56
    proto = torch.randn(k, h, w); coef = torch.randn(n, k)
    gt = (torch.rand(n, h, w) > 0.7).float()
    xyxy = torch.tensor([[0, 0, 56, 56]] * n, dtype=torch.float); area = torch.full((n,), 1.0)
    base = v8SegmentationLoss.single_mask_loss(gt, coef, proto, xyxy, area)
    obj = DiceSegLoss.__new__(DiceSegLoss); obj.dice_weight = 0.0; obj.smooth = 1.0
    l0 = obj.single_mask_loss(gt, coef, proto, xyxy, area)
    obj.dice_weight = 1.0
    l1 = obj.single_mask_loss(gt, coef, proto, xyxy, area)
    print(f'base {base:.4f} dice0 {l0:.4f} dice1 {l1:.4f} (dice 항 {l1 - l0:.4f}, 인스턴스 {n}개)')
    assert torch.allclose(base, l0) and l1 > l0
    # 완벽 예측: proto 를 gt 의 큰 로짓으로
    proto2 = torch.cat([gt * 40 - 20, torch.zeros(k - n, h, w)]); coef2 = torch.eye(n, k)
    l_perfect = obj.single_mask_loss(gt, coef2, proto2, xyxy, area)
    print(f'완벽 예측 {l_perfect:.6f}')
    assert l_perfect < 1e-2
    print('ok')
