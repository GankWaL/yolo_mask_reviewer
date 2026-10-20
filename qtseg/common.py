"""QTSeg 결함 분할 공통 코드: 모델 생성, 패치 데이터셋(YOLO-seg 폴리곤 → 클래스 맵), 손실, 추론·인스턴스 변환 (2026-10-19).

모델 코드는 https://github.com/tpnam0901/QTSeg 의 src/ 를 그대로 쓴다 (환경변수 QTSEG_SRC, 기본 ~/jhw/third_party/QTSeg/src).
  git clone --depth 1 https://github.com/tpnam0901/QTSeg.git ~/jhw/third_party/QTSeg
  curl -L -o ~/jhw/third_party/QTSeg/src/networks/pretrained/fpn-nano.pth https://github.com/tpnam0901/QTSeg/releases/download/assets/fpn-nano.pth

구조: FPN 인코더(YOLOv8n 식 C2f, stride 8/16/32) → MLFD 브리지 → 쿼리 토큰 마스크 디코더(클래스마다 토큰 1개, 토큰↔특징 교차 주의만 있어
해상도에 선형) → 입력의 1/2 해상도 마스크 → bilinear 로 입력 크기. 어텐션에 이미지 self-attention 이 없어 896 입력도 된다.

라벨: 배경 0, 데이터셋 클래스 id k → k+1 (names 가 7개면 num_classes 8). 입력: 1채널 PNG → 3채널 복제, x/255*2-1 (QTSeg 원본의
이미지별 min-max 대신 고정 스케일 — 배포 시 전처리를 고정하기 위함).
"""
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

QTSEG_SRC = os.environ.get('QTSEG_SRC', os.path.expanduser('~/jhw/third_party/QTSeg/src'))
if QTSEG_SRC not in sys.path:
    sys.path.insert(0, QTSEG_SRC)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from mask_reviewer import maskops  # noqa: E402


# ---------------------------------------------------------------- 모델
def build_model(num_classes, img_size=896, n_channel=16, encoder_pretrained='auto', mask_depths=(1, 2, 3)):
    """QTSeg 모델. num_classes 는 배경 포함. encoder_pretrained='auto' 면 QTSEG_SRC/networks/pretrained/fpn-nano.pth."""
    from configs.base import Config  # noqa: E402  (QTSeg)
    from networks import models as qt_models  # noqa: E402
    cfg = Config()
    cfg.img_size = img_size
    cfg.image_embedding_size = (img_size // 16, img_size // 16)
    cfg.n_channel = n_channel
    cfg.encoder_out_features = [n_channel * 4, n_channel * 8, n_channel * 16]
    cfg.num_classes = num_classes
    cfg.mask_depths = list(mask_depths)
    if encoder_pretrained == 'auto':
        encoder_pretrained = os.path.join(QTSEG_SRC, 'networks', 'pretrained', 'fpn-nano.pth')
        if not os.path.exists(encoder_pretrained):
            print(f'[qtseg] 사전학습 인코더 없음, 처음부터 학습: {encoder_pretrained}')
            encoder_pretrained = ''
    cfg.encoder_pretrained = encoder_pretrained or ''
    cfg.decoder_pretrained = ''
    model = qt_models.QTSeg(cfg)
    model.qt_cfg = {'img_size': img_size, 'n_channel': n_channel, 'num_classes': num_classes, 'mask_depths': list(mask_depths)}
    return model


def save_checkpoint(path, model, names, extra=None):
    ck = {'model': model.state_dict(), 'qt_cfg': model.qt_cfg, 'names': names}
    if extra:
        ck.update(extra)
    torch.save(ck, path)


def load_model(path, device='cpu'):
    """학습 체크포인트 → (model.eval(), names)."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    c = ck['qt_cfg']
    model = build_model(c['num_classes'], c['img_size'], c['n_channel'], encoder_pretrained='', mask_depths=c.get('mask_depths', (1, 2, 3)))
    model.load_state_dict(ck['model'])
    model.to(device).eval()
    return model, ck['names']


# ---------------------------------------------------------------- 전처리
def to_input(gray, img_size):
    """1채널 u8 (H,W) → float32 (3,S,S), [-1,1]. 크기가 다르면 S 로 축소/확대."""
    if gray.shape[0] != img_size or gray.shape[1] != img_size:
        gray = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA if gray.shape[0] > img_size else cv2.INTER_LINEAR)
    x = gray.astype(np.float32) * (2.0 / 255.0) - 1.0
    return np.repeat(x[None], 3, axis=0)


def read_label_map(lbl_path, w, h, offset=1):
    """YOLO-seg 라벨 → (H,W) int64 클래스 맵 (배경 0, 클래스 k → k+offset). 겹치면 뒤 인스턴스가 덮는다."""
    y = np.zeros((h, w), np.uint8)
    if os.path.exists(lbl_path):
        with open(lbl_path, encoding='utf-8') as f:
            for line in f:
                p = maskops.parse_yolo_line(line, w, h)
                if p:
                    cv2.fillPoly(y, [np.round(p[1]).astype(np.int32)], int(p[0]) + offset)
    return y


class PatchSegDataset(Dataset):
    """images/*.png + labels/*.txt 폴더(들) → (x (3,S,S) float, y (S,S) long, stem)."""

    def __init__(self, dirs, img_size=896, augment=False, limit=0):
        self.items = []
        for d in dirs:
            d = os.path.expanduser(d)
            img_dir = d if os.path.basename(d) == 'images' else os.path.join(d, 'images')
            lbl_dir = os.path.join(os.path.dirname(img_dir), 'labels')
            for f in sorted(os.listdir(img_dir)):
                if f.lower().endswith('.png'):
                    s = f[:-4]
                    self.items.append((os.path.join(img_dir, f), os.path.join(lbl_dir, s + '.txt'), s))
        if limit:
            self.items = self.items[:limit]
        self.img_size = img_size
        self.aug = None
        if augment:
            import albumentations as A
            self.aug = A.Compose([
                A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5),
                A.Affine(scale=(0.8, 1.2), translate_percent=(-0.1, 0.1), rotate=(-10, 10), p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
                A.GaussNoise(p=0.2), A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img_path, lbl_path, stem = self.items[i]
        g = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        h, w = g.shape[:2]
        y = read_label_map(lbl_path, w, h)
        if self.aug is not None:
            r = self.aug(image=g, mask=y)
            g, y = r['image'], r['mask']
        if (h, w) != (self.img_size, self.img_size):
            y = cv2.resize(y, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        x = to_input(g, self.img_size)
        return torch.from_numpy(x), torch.from_numpy(y.astype(np.int64)), stem


# ---------------------------------------------------------------- 손실
class SegLoss(nn.Module):
    """CrossEntropy + 전경 클래스 배치 Dice (희소 클래스를 위해 배치 전체 합으로 계산). logits (B,C,H,W), target (B,H,W)."""

    def __init__(self, num_classes, ce_weight=1.0, dice_weight=1.0, class_weights=None, smooth=1.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights)
        self.nc, self.wc, self.wd, self.smooth = num_classes, ce_weight, dice_weight, smooth

    def forward(self, logits, target):
        ce = self.ce(logits, target)
        p = torch.softmax(logits.float(), 1)[:, 1:]                       # 전경 확률 (B,C-1,H,W)
        oh = F.one_hot(target, self.nc)[..., 1:].permute(0, 3, 1, 2).float()
        inter = (p * oh).sum(dim=(0, 2, 3))
        union = p.sum(dim=(0, 2, 3)) + oh.sum(dim=(0, 2, 3))
        present = oh.sum(dim=(0, 2, 3)) > 0                               # 배치에 있는 클래스만
        dice = 1 - (2 * inter + self.smooth) / (union + self.smooth)
        dice = dice[present].mean() if present.any() else dice.sum() * 0
        return self.wc * ce + self.wd * dice, ce.detach(), dice.detach()


# ---------------------------------------------------------------- 추론
@torch.no_grad()
def predict_probs(model, gray, img_size, device, amp=True):
    """1채널 패치 → softmax 확률 (C,H,W) float32, 원본 패치 크기."""
    x = torch.from_numpy(to_input(gray, img_size))[None].to(device)
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=amp and device != 'cpu'):
        logits = model(x)[0]
    p = torch.softmax(logits.float(), 1)
    if p.shape[-2:] != gray.shape[:2]:
        p = F.interpolate(p, size=gray.shape[:2], mode='bilinear', align_corners=False)
    return p[0].cpu().numpy()


def probs_to_instances(probs, min_area=30, offset=1):
    """확률 맵 → [(cls(데이터셋 id), score, mask bool)]: argmax 로 클래스 맵을 만들고 클래스별 8-연결 성분이 인스턴스. score = 성분 안 평균 확률."""
    lab = probs.argmax(0)
    out = []
    for c in range(1, probs.shape[0]):
        m = (lab == c).astype(np.uint8)
        if not m.any():
            continue
        n, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                continue
            mk = cc == i
            out.append((c - offset, float(probs[c][mk].mean()), mk))
    return out
