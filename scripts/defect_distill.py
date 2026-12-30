#!/usr/bin/env python3
"""결함 YOLO-seg 학생에 파운데이션 모델(timm) 교사의 특징을 증류한다 (2026-12-16).

ultralytics 8.4 내장 증류(`train(distill_model=교사.pt, dis=…)`)는 교사가 같은 층 번호를 가진 YOLO 여야 한다.
여기서는 그 DistillationModel 을 상속해 교사 자리에 timm 백본(기본 DINOv3 ConvNeXt-T)을 넣는다.
  train_defects.py … --distill timm:convnext_tiny.dinov3_lvd1689m [--dis 2]
배포 학생 구조는 그대로다 (학습 때만 교사·프로젝터가 붙고, 저장되는 가중치는 학생 SegmentationModel).

증류 방식
- 학생 넥 특징 P3·P4·P5 (Segment 헤드 입력 층, stride 8·16·32) ↔ 교사 stage 1·2·3 출력 (ConvNeXt stride 8·16·32).
  학생 쪽에 1×1 Conv-ReLU-1×1 Conv 프로젝터(내장 증류와 같은 꼴)를 붙여 교사 채널 수로 바꾼다. 크기가 다르면 교사를 보간한다.
- 손실은 위치별 (1 − 코사인 유사도). 결함이 작아 배경 칸이 대부분이므로 GT 상자(한 칸 넓힘) 안 칸의 평균과 밖 칸의 평균을
  반씩 더한다 (GT 가 없는 배치는 밖 평균만). 층 3개 합 × dis.
- 교사 입력: batch['img'](0\~1 RGB) 를 ImageNet 평균·표준편차로 정규화. 교사는 고정(eval, no_grad).

install_foundation_distill() 은 ultralytics 트레이너가 감쌀 때 쓰는 DistillationModel 이름을 이 클래스로 바꾼다.
교사가 timm: 일 때만 부른다 (train_defects.py). YOLO 교사(.pt)는 부르지 않고 내장 증류를 그대로 쓴다 — 바꾼 이름은 트레이너의
isinstance 검사(재개 경로)에도 쓰이기 때문이다.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ultralytics.nn.distill_model import DistillationModel, FeatureHook
from ultralytics.utils.torch_utils import copy_attr

TIMM_PREFIX = 'timm:'
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class FoundationTeacher(nn.Module):
    """timm 백본 features_only — stride 8·16·32 특징 3개를 낸다."""

    def __init__(self, name: str, out_indices=(1, 2, 3)):
        super().__init__()
        import timm
        self.name = name
        self.body = timm.create_model(name, pretrained=True, features_only=True, out_indices=out_indices)
        self.channels = self.body.feature_info.channels()
        self.strides = self.body.feature_info.reduction()
        self.register_buffer('mean', torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, img):
        return self.body((img - self.mean) / self.std)


class FoundationDistillationModel(DistillationModel):
    """DistillationModel 과 속성 이름(student_model·teacher_model·projector·feats_idx·dis)을 맞춰 EMA·저장·strip 이 그대로 돈다."""

    def __init__(self, teacher_model, student_model: nn.Module):
        nn.Module.__init__(self)
        device = next(student_model.parameters()).device
        if isinstance(teacher_model, str):
            teacher_model = FoundationTeacher(teacher_model[len(TIMM_PREFIX):])
        self.teacher_model = teacher_model.to(device)
        self.teacher_name = teacher_model.name
        self.teacher_channels = list(teacher_model.channels)
        self._freeze_teacher()
        self.student_model = student_model
        self.feats_idx = self.get_distill_layers(student_model)   # [P3, P4, P5 층, 헤드]
        self._teacher_feats, self._student_feats = {}, {}
        self._teacher_hooks, self._student_hooks = [], []
        self._register_feature_hooks()

        ch = student_model.yaml.get('channels', 3)
        imgsz = student_model.args.imgsz
        student_model.eval()
        with torch.no_grad():
            im = torch.zeros(2, ch, imgsz, imgsz, device=device)
            t_out = self.teacher_model(im)
            student_model(im)
        student_model.train()
        s_out = [self._student_feats[i] for i in self.feats_idx[:-1]]
        assert len(s_out) == len(t_out), f'학생 넥 {len(s_out)}개 ≠ 교사 특징 {len(t_out)}개'
        copy_attr(self, student_model)
        self.dis = student_model.args.dis
        self.projector = nn.ModuleList(
            nn.Sequential(nn.Conv2d(s.shape[1], t.shape[1], 1), nn.ReLU(inplace=True), nn.Conv2d(t.shape[1], t.shape[1], 1))
            for s, t in zip(s_out, t_out)).to(device)
        self.level_shapes = [(tuple(s.shape[1:]), tuple(t.shape[1:])) for s, t in zip(s_out, t_out)]

    def _register_feature_hooks(self) -> None:
        """학생 넥에만 훅을 건다 (교사는 직접 호출해 특징 목록을 받는다)."""
        self._remove_feature_hooks()
        for idx in self.feats_idx:
            self._clear_feature_hooks(self.student_model.model[idx])
            self._student_hooks.append(self.student_model.model[idx].register_forward_hook(FeatureHook(self._student_feats, idx)))

    def _remove_feature_hooks(self) -> None:
        for h in self._student_hooks:
            h.remove()
        self._student_hooks.clear()
        self._teacher_hooks.clear()

    @staticmethod
    def _fg_masks(batch, shapes, device):
        """GT 상자(한 칸 넓힘) 안 = 1 인 (B,H,W) 마스크를 층마다."""
        B = batch['img'].shape[0]
        bi = batch['batch_idx'].view(-1).long().to(device)
        xywh = batch['bboxes'].to(device).float().view(-1, 4)
        out = []
        for H, W in shapes:
            m = torch.zeros(B, H, W, device=device)
            if xywh.numel():
                x0 = ((xywh[:, 0] - xywh[:, 2] / 2) * W).floor().long() - 1
                x1 = ((xywh[:, 0] + xywh[:, 2] / 2) * W).ceil().long() + 1
                y0 = ((xywh[:, 1] - xywh[:, 3] / 2) * H).floor().long() - 1
                y1 = ((xywh[:, 1] + xywh[:, 3] / 2) * H).ceil().long() + 1
                for b, a, c, d, e in zip(bi.tolist(), x0.clamp(0, W).tolist(), x1.clamp(0, W).tolist(),
                                         y0.clamp(0, H).tolist(), y1.clamp(0, H).tolist()):
                    m[b, d:e, a:c] = 1.0
            out.append(m)
        return out

    def loss(self, batch, preds=None):
        loss_distill = torch.zeros(1, device=batch['img'].device)
        if not self.training:
            if preds is None:
                preds = self.student_model(batch['img'])
            regular_loss, loss_items = self.student_model.loss(batch, preds)
            loss_items['dis_loss'] = loss_distill.detach()
            return torch.cat([regular_loss, loss_distill]), loss_items

        self._student_feats.clear()
        with torch.no_grad():
            t_feats = self.teacher_model(batch['img'])
        preds = self.student_model(batch['img'])
        regular_loss, loss_items = self.student_model.loss(batch, preds)
        s_feats = [self._student_feats[i] for i in self.feats_idx[:-1]]
        fgs = self._fg_masks(batch, [f.shape[-2:] for f in s_feats], batch['img'].device)
        for i, (s, t, fg) in enumerate(zip(s_feats, t_feats, fgs)):
            s = self.projector[i](s).float()
            t = t.float()
            if t.shape[-2:] != s.shape[-2:]:
                t = F.interpolate(t, size=s.shape[-2:], mode='bilinear', align_corners=False)
            d = 1.0 - F.cosine_similarity(s, t, dim=1, eps=1e-6)        # (B,H,W)
            bg = 1.0 - fg
            l_bg = (d * bg).sum() / bg.sum().clamp(min=1.0)
            n_fg = fg.sum()
            l = 0.5 * (d * fg).sum() / n_fg + 0.5 * l_bg if n_fg > 0 else l_bg
            loss_distill = loss_distill + l * self.dis
        loss_items['dis_loss'] = loss_distill.detach()
        return torch.cat([regular_loss, loss_distill * batch['img'].shape[0]]), loss_items


def install_foundation_distill():
    """트레이너가 감쌀 때 쓰는 DistillationModel 을 이 클래스로 (timm: 교사일 때만 부른다)."""
    import ultralytics.engine.trainer as tr
    tr.DistillationModel = FoundationDistillationModel


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='교사 특징 모양 확인')
    ap.add_argument('--teacher', default='convnext_tiny.dinov3_lvd1689m')
    ap.add_argument('--imgsz', type=int, default=640)
    a = ap.parse_args()
    t = FoundationTeacher(a.teacher).eval()
    with torch.no_grad():
        fs = t(torch.rand(1, 3, a.imgsz, a.imgsz))
    print(a.teacher, 'channels', t.channels, 'strides', t.strides, [tuple(f.shape) for f in fs])
