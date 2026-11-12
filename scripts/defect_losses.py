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

cls(신뢰도) 손실 변형 (2026-11-12, `cls_loss`): yolo26 은 objectness 가 없고 conf = 클래스 로짓 sigmoid 다. 원본은 요소별 BCE(정답값 = TAL 정렬 점수,
0\~1 소프트값)를 Σ ÷ target_scores_sum. 여기서는 그 요소별 함수(self.bce)만 바꿔 끼우므로 cls_pw 가중·정규화·E2E 두 분기(one2many·one2one)에 그대로 적용된다.
  - 'focal': BCE × |t − σ|^γ (Quality Focal Loss 형태 — 정답값이 0/1 이면 표준 Focal 과 같고, 소프트 정답값에서는 σ = t 에서 0). γ 기본 1.5.
  - 'ce'   : 로짓 0 인 배경 클래스를 덧붙인 softmax CE. −Σ_c t_c·log p_c − (1 − Σt)·log p_bg, p = softmax([z_1..z_nc, 0]).
             클래스가 1개면 BCE 와 정확히 같다. 추론은 그대로 채널별 sigmoid(z_c) 이고 순위는 같은 로짓을 따른다 (softmax 확률보다 값이 약간 크다).
             배경 항은 채널 수로 나눠 각 채널에 나눠 담는다 (원본처럼 (bs, anchors, nc) 모양을 지켜 class_weights 를 그대로 곱하기 위해).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils.loss import E2ELoss, v8SegmentationLoss
from ultralytics.utils.ops import crop_mask


class SoftFocalLoss(nn.Module):
    """요소별 BCE × |t − σ|^γ (reduction 없음, fp32)."""

    def __init__(self, gamma=1.5):
        super().__init__()
        self.gamma = float(gamma)

    def forward(self, logits, target):
        z, t = logits.float(), target.float()
        return F.binary_cross_entropy_with_logits(z, t, reduction="none") * (t - z.sigmoid()).abs().pow(self.gamma)


class SoftmaxBgCELoss(nn.Module):
    """배경(로짓 0) 클래스를 덧붙인 softmax CE, 소프트 정답값. 반환 모양은 입력과 같은 (…, nc) — 채널 c 에 −t_c·log p_c, 배경 항은 nc 로 나눠 각 채널에."""

    def forward(self, logits, target):
        z, t = logits.float(), target.float()
        lse = torch.logsumexp(F.pad(z, (0, 1)), dim=-1, keepdim=True)          # log(1 + Σ e^z)
        t_bg = (1.0 - t.sum(-1, keepdim=True)).clamp(min=0.0)
        return -t * (z - lse) + t_bg * lse / z.shape[-1]


CLS_LOSSES = ('bce', 'focal', 'ce')


class DiceSegLoss(v8SegmentationLoss):
    """v8SegmentationLoss + 인스턴스 Dice (+ cls 손실 교체). 설정은 클래스 속성 (install_dice_seg_loss 가 설정)."""
    dice_weight = 1.0
    smooth = 1.0
    cls_loss = 'bce'
    focal_gamma = 1.5

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.cls_loss == 'focal':
            self.bce = SoftFocalLoss(self.focal_gamma)
        elif self.cls_loss == 'ce':
            self.bce = SoftmaxBgCELoss()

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


def install_dice_seg_loss(dice_weight=1.0, smooth=1.0, cls_loss='bce', focal_gamma=1.5):
    """현재 프로세스의 ultralytics SegmentationModel 이 DiceSegLoss 를 쓰게 한다. 단일 GPU 학습(같은 프로세스)에서만 유효 — DDP 는 서브프로세스라 적용되지 않는다.
    dice_weight 0 이면 마스크 손실은 원본과 같고, cls_loss 'bce' 면 cls 손실은 원본과 같다."""
    if cls_loss not in CLS_LOSSES:
        raise ValueError(f'cls_loss 는 {CLS_LOSSES} 중 하나: {cls_loss}')
    DiceSegLoss.dice_weight = float(dice_weight)
    DiceSegLoss.smooth = float(smooth)
    DiceSegLoss.cls_loss = cls_loss
    DiceSegLoss.focal_gamma = float(focal_gamma)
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
    # cls 손실: focal γ=0 → BCE, CE 1클래스 → BCE, CE 다클래스 배경 항은 채널 합으로 log(1+Σe^z), 소프트 정답값에서 σ=t 면 focal 0
    zl = torch.randn(2, 50, 4) * 3
    tl = torch.zeros(2, 50, 4); tl[0, :5, 1] = torch.rand(5); tl[1, :3, 3] = 1.0
    bce = F.binary_cross_entropy_with_logits(zl, tl, reduction='none')
    assert torch.allclose(SoftFocalLoss(0.0)(zl, tl), bce, atol=1e-6)
    assert (SoftFocalLoss(1.5)(zl, tl) <= bce + 1e-6).all()
    z1, t1 = zl[..., :1], tl[..., 1:2]
    assert torch.allclose(SoftmaxBgCELoss()(z1, t1), F.binary_cross_entropy_with_logits(z1, t1, reduction='none'), atol=1e-5)
    ce = SoftmaxBgCELoss()(zl, tl).sum(-1)
    neg = tl.sum(-1) == 0
    assert torch.allclose(ce[neg], torch.log1p(zl.exp().sum(-1))[neg], atol=1e-5)
    tq = torch.full((3, 4), 0.0); tq[:, 2] = 0.7; zq = torch.zeros(3, 4); zq[:, 2] = torch.logit(torch.tensor(0.7))
    assert SoftFocalLoss(1.5)(zq, tq)[:, 2].abs().max() < 1e-6
    # CE 기울기: 정답 클래스 로짓은 올리고 다른 클래스·배경 앵커 로짓은 내린다
    zg = torch.zeros(1, 2, 4, requires_grad=True); tg = torch.zeros(1, 2, 4); tg[0, 0, 1] = 0.8
    SoftmaxBgCELoss()(zg, tg).sum().backward()
    assert zg.grad[0, 0, 1] < 0 and (zg.grad[0, 0, [0, 2, 3]] > 0).all() and (zg.grad[0, 1] > 0).all()
    print('cls 손실 검사 ok')
    print('ok')
