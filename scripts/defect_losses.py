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

결함(인스턴스) 단위 클래스 가중 (2026-12-29, `set_instance_weights`): 클래스 c 정답에 배정된 앵커의 손실(cls 한 줄·box·l1·마스크 BCE·Dice)에 w_c 를 곱하고
배경 앵커는 1 로 둔다. ultralytics cls_pw 는 cls 손실의 클래스 열 전체에 곱해 "결함이다" 와 "배경이다" 항이 같은 비율로 커지고 box·마스크에는 안 걸린다.
semantic 보조 손실에는 걸지 않는다. 가중은 학습 시작 때 정하고(콜백) 매 배치 클래스 속성에서 읽는다.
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


def auto_class_weights(counts, power=0.5):
    """역빈도^power 를 인스턴스 가중 평균 Σ n_c·w_c / Σ n_c = 1 로 맞춘 가중 (전체 손실 크기는 그대로 두고 클래스 사이 몫만 바꾼다). 정답이 없는 클래스는 1."""
    n = torch.as_tensor(counts, dtype=torch.float)
    w = torch.where(n > 0, n.clamp(min=1) ** -float(power), torch.zeros_like(n))
    w = w * n.sum() / (n * w).sum().clamp(min=1e-9)
    return torch.where(n > 0, w, torch.ones_like(w))


def _anchor_weights(target_scores, w):
    """(…, nc) 정답 점수 → 앵커별 가중 (…,): 배정된 클래스의 w_c, 배경은 1."""
    t = target_scores.float()
    s = t.sum(-1)
    return torch.where(s > 0, (t * w.to(t.device)).sum(-1) / s.clamp(min=1e-9), torch.ones_like(s))


class DiceSegLoss(v8SegmentationLoss):
    """v8SegmentationLoss + 인스턴스 Dice (+ cls 손실 교체). 설정은 클래스 속성 (install_dice_seg_loss 가 설정)."""
    dice_weight = 1.0
    smooth = 1.0
    cls_loss = 'bce'
    focal_gamma = 1.5
    inst_weights = None      # (nc,) 텐서 또는 None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.cls_loss == 'focal':
            self.bce = SoftFocalLoss(self.focal_gamma)
        elif self.cls_loss == 'ce':
            self.bce = SoftmaxBgCELoss()
        # 원본 get_assigned_targets_and_loss 를 복사하지 않고 그 안에서 부르는 두 손실만 감싼다
        self._mask_w = None
        bce, box = self.bce, self.bbox_loss

        def weighted_bce(logits, target):
            loss = bce(logits, target)
            w = self.inst_weights
            return loss if w is None else loss * _anchor_weights(target, w).unsqueeze(-1).to(loss.dtype)

        def weighted_box(pred_dist, pred_bboxes, anchors, target_bboxes, target_scores, *rest):
            w = self.inst_weights
            self._anchor_w = None if w is None else _anchor_weights(target_scores, w)
            if w is not None:                                                     # 박스 손실의 앵커 가중이 target_scores 합이다
                target_scores = target_scores * self._anchor_w.unsqueeze(-1).to(target_scores.dtype)
            return box(pred_dist, pred_bboxes, anchors, target_bboxes, target_scores, *rest)

        self.bce, self.bbox_loss = weighted_bce, weighted_box

    def calculate_segmentation_loss(self, fg_mask, *args, **kwargs):
        # 원본은 양성 앵커가 있는 이미지마다 single_mask_loss 를 순서대로 부른다 → 그 순서로 가중을 넘긴다
        w = getattr(self, '_anchor_w', None)
        self._mask_w = None if w is None else iter([w[i][m] for i, m in enumerate(fg_mask) if m.any()])
        try:
            return super().calculate_segmentation_loss(fg_mask, *args, **kwargs)
        finally:
            self._mask_w = None

    def single_mask_loss(self, gt_mask, pred, proto, xyxy, area):
        pred_mask = torch.einsum("in,nhw->ihw", pred, proto)                      # (n, H, W) 로짓
        bce = F.binary_cross_entropy_with_logits(pred_mask, gt_mask, reduction="none")
        mw = getattr(self, '_mask_w', None)
        w = 1.0 if mw is None else next(mw)                                       # 인스턴스(앵커)별 클래스 가중
        loss = (crop_mask(bce, xyxy).mean(dim=(1, 2)) / area * w).sum()           # 원본 항
        if self.dice_weight > 0:
            box = crop_mask(torch.ones_like(gt_mask), xyxy)                        # crop_mask 는 제자리 연산이라 sigmoid 출력에 직접 쓰지 않는다
            p = pred_mask.sigmoid() * box
            g = gt_mask * box
            inter = (p * g).sum(dim=(1, 2))
            denom = p.sum(dim=(1, 2)) + g.sum(dim=(1, 2))
            dice = 1.0 - (2.0 * inter + self.smooth) / (denom + self.smooth)
            loss = loss + self.dice_weight * (dice * w).sum()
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


def set_instance_weights(weights):
    """결함 단위 클래스 가중 (nc 개 값, None 이면 끔). install_dice_seg_loss 뒤, 학습 중 아무 때나 부를 수 있다."""
    DiceSegLoss.inst_weights = None if weights is None else torch.as_tensor(weights, dtype=torch.float)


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
    # 결함 단위 가중: 인스턴스 가중 평균 1, 배경 앵커는 1
    n_c = [13852, 7484, 3122, 1788, 7275]
    wa = auto_class_weights(n_c)
    assert abs(float((wa * torch.tensor(n_c, dtype=torch.float)).sum()) / sum(n_c) - 1) < 1e-5 and wa[3] > wa[2] > wa[1] > wa[0]
    assert auto_class_weights([5, 0, 5])[1] == 1
    ta = torch.zeros(3, 5); ta[0, 3] = 0.4; ta[1, 0] = 0.9
    assert torch.allclose(_anchor_weights(ta, wa), torch.stack([wa[3], wa[0], torch.tensor(1.0)]))
    print('결함 단위 가중 (auto):', [round(float(x), 2) for x in wa])
    print('ok')
