#!/usr/bin/env python3
"""결함 검출 후보 3종에 전처리 레이어(FringeNormalize)를 붙이고, UNet 은 YOLO-seg 와 같은 출력 형식으로 내는 모델 정의 (2026-10-21).

후보 (docs/defect_model_survey_20261020.md §6.3b): yolo26s-seg 448 · yolo26s-seg 896 · DINOv3-ConvNeXt-T UNet 448

1) YOLO: `make_yolo_with_preprocess()` — ultralytics 모델 yaml 의 0번 층에 FringeNormalize 를 넣고(뒤 층의 from 인덱스 +1), 사전학습 가중치를 한 칸 밀어 로드.
   반환은 ultralytics `YOLO` 객체라 train/export 를 그대로 쓴다 (학습 입력은 원본 패치; 전처리는 모델 안에서).
2) UNet: `DefectUNet(nc)` = FringeNormalize → ConvNeXt-T(DINOv3) UNet → (export 모드) `SemanticToYoloSeg`
   - 학습: `model(x)` → 로짓 (B, nc+1, H, W) (채널 0 = 배경). CE/Dice 등으로 학습.
   - 내보내기: `model.export_mode = True` → `(outputs, proto)`; outputs = [B, 4 + nc + 32, N] (cx,cy,w,h 픽셀, 클래스 점수, 마스크 계수),
     proto = [B, 32, H/4, W/4]. rov detection_block 이 YOLO 와 똑같이 읽는다 (yaml: detection_output_name=outputs, proto_output_name=proto,
     seg_channels 32, seg_h/w = H/4). 마스크 계수는 클래스 원-핫, proto 채널 k = 클래스 k 확률의 로짓 → sigmoid(coeff·proto) = 클래스 확률, 0.5 임계 그대로.
3) `SemanticToYoloSeg`: 연결성분을 ONNX/TensorRT 호환 연산만으로 — 전경 마스크를 1/cc_scale(기본 4) 로 줄여 3×3 max-pool 전파(iters 회, 기본 100)로 성분 id·bbox·점수를 모으고,
   성분 대표 픽셀을 TopK 로 뽑아 고정 길이 N(max_det) 검출로 만든다. 성분 사이에는 배경이 있어 전파가 섞이지 않는다 (8-연결).

python scripts/defect_models.py --test            # 합성 마스크로 OpenCV 연결성분과 대조 + ONNX 내보내기·onnxruntime 일치 확인
python scripts/defect_models.py --export-unet OUT.onnx [--hw 448] [--nc 4]
python scripts/defect_models.py --make-yolo OUT.yaml [--size s] [--nc 4]   # 전처리 층이 든 yaml 생성 + 가중치 이식 확인
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess_torch import FringeNormalize, FringeNormalize2, ZNormalize  # noqa: E402


class FringeNormalizeLayer(FringeNormalize):
    """ultralytics yaml 용: 인자를 위치 인자로 넘기므로 첫 인자를 out 으로 받는다. `[-1, 1, FringeNormalizeLayer, ['bgr']]`"""
    def __init__(self, out='bgr', scale=255.0):
        super().__init__(out=out, scale=scale)


class FringeNormalize2Layer(FringeNormalize2):
    """회전을 고친 층 (fn2). `[-1, 1, FringeNormalize2Layer, ['bgr', 1.0]]`"""
    def __init__(self, out='bgr', scale=255.0):
        super().__init__(out=out, scale=scale)


class ZNormalizeLayer(ZNormalize):
    """z 정규화만 하는 층 (zn). `[-1, 1, ZNormalizeLayer, ['z3', 1.0]]`"""
    def __init__(self, out='z3', scale=255.0):
        super().__init__(out=out, scale=scale)


# train_defects.py --pre-layer 이름 → (yaml 층 이름, 파일 이름 꼬리표, 기본 출력)
PRE_LAYERS = {
    'fn': ('FringeNormalizeLayer', 'fn', 'bgr'),
    'fn2': ('FringeNormalize2Layer', 'fn2', 'bgr'),
    'zn': ('ZNormalizeLayer', 'zn', 'z3'),
}


# ----------------------------------------------------------------------------------------------
# UNet (DINOv3 ConvNeXt-T 인코더 + smp 식 디코더)
# ----------------------------------------------------------------------------------------------
class ConvBlock(nn.Sequential):
    def __init__(self, i, o):
        super().__init__(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class ConvNeXtUNet(nn.Module):
    """3채널 입력 (B,3,H,W) → 로짓 (B,n_out,H,W). 인코더 stride 4/8/16/32, 디코더 256·128·64·32·16."""
    def __init__(self, n_out, encoder='convnext_tiny.dinov3_lvd1689m', pretrained=True):
        super().__init__()
        import timm
        self.enc = timm.create_model(encoder, pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3))
        ch = self.enc.feature_info.channels()
        dec = [256, 128, 64, 32, 16]
        self.d1 = ConvBlock(ch[3] + ch[2], dec[0])
        self.d2 = ConvBlock(dec[0] + ch[1], dec[1])
        self.d3 = ConvBlock(dec[1] + ch[0], dec[2])
        self.d4 = ConvBlock(dec[2], dec[3])
        self.d5 = ConvBlock(dec[3], dec[4])
        self.head = nn.Conv2d(dec[4], n_out, 1)

    def forward(self, x):
        f = self.enc(x)
        up = lambda t: F.interpolate(t, scale_factor=2, mode='nearest')  # noqa: E731
        y = self.d1(torch.cat([up(f[3]), f[2]], 1))
        y = self.d2(torch.cat([up(y), f[1]], 1))
        y = self.d3(torch.cat([up(y), f[0]], 1))
        y = self.d4(up(y))
        y = self.d5(up(y))
        return self.head(y)


# ----------------------------------------------------------------------------------------------
# 시맨틱 로짓 → YOLO-seg 출력
# ----------------------------------------------------------------------------------------------
class SemanticToYoloSeg(nn.Module):
    def __init__(self, nc, bg_channel=0, cc_scale=4, iters=100, max_det=300, min_area=4.0, fg_thresh=0.5,
                 proto_channels=32, proto_stride=4):
        # cc_scale 4·iters 100: 448 입력에서 112² 맵, 성분 지름 400px(448 기준)까지. bbox 는 ±cc_scale px 여유 (마스크 crop 용이라 충분)
        super().__init__()
        self.nc, self.bg, self.s, self.iters, self.max_det = nc, bg_channel, int(cc_scale), int(iters), int(max_det)
        self.min_area, self.fg_thresh, self.pc, self.ps = float(min_area), float(fg_thresh), int(proto_channels), int(proto_stride)
        assert nc <= proto_channels

    def forward(self, logits):
        B, C, H, W = logits.shape
        prob = torch.softmax(logits, dim=1)
        cls_prob = torch.cat([prob[:, :self.bg], prob[:, self.bg + 1:]], dim=1)           # (B,nc,H,W)
        fg = 1.0 - prob[:, self.bg:self.bg + 1]                                               # (B,1,H,W)
        s = self.s
        fgm = (F.max_pool2d(fg, s, s) >= self.fg_thresh).float()                             # (B,1,h,w)
        h, w = fgm.shape[2], fgm.shape[3]
        score = F.max_pool2d(fg, s, s) * fgm
        cls_ds = F.max_pool2d(cls_prob, s, s) * fgm                                           # (B,nc,h,w)
        ys = torch.arange(h, device=logits.device, dtype=logits.dtype).view(1, 1, h, 1).expand(B, 1, h, w)
        xs = torch.arange(w, device=logits.device, dtype=logits.dtype).view(1, 1, 1, w).expand(B, 1, h, w)
        idx = (ys * w + xs + 1.0) * fgm
        M = torch.cat([idx, xs * fgm, ys * fgm, (w - 1 - xs) * fgm, (h - 1 - ys) * fgm, score, cls_ds], dim=1)  # (B,6+nc,h,w)
        for _ in range(self.iters):
            M = F.max_pool2d(M, 3, 1, 1) * fgm
        comp_id, xmax, ymax, xmin_n, ymin_n, smax = M[:, 0:1], M[:, 1:2], M[:, 2:3], M[:, 3:4], M[:, 4:5], M[:, 5:6]
        cls_max = M[:, 6:6 + self.nc]
        rep = ((comp_id == idx) & (fgm > 0)).float()                                          # 성분당 대표 픽셀 1개
        flat = lambda t: t.flatten(2)                                                          # noqa: E731 (B,k,h*w)
        rep_score = flat(smax * rep)[:, 0]                                                     # (B,h*w)
        k = min(self.max_det, rep_score.shape[1])
        topv, topi = torch.topk(rep_score, k, dim=1)                                           # (B,k)
        g = lambda t: torch.gather(flat(t)[:, 0], 1, topi)                                     # noqa: E731
        x0 = (w - 1) - g(xmin_n)
        y0 = (h - 1) - g(ymin_n)
        x1, y1 = g(xmax), g(ymax)
        # 저해상 셀 경계 때문에 작게 잡히지 않도록 양쪽에 반 셀씩 여유 (마스크 crop 상자라 커도 무방)
        bw, bh = (x1 - x0 + 1.0) * s + s, (y1 - y0 + 1.0) * s + s
        cx, cy = (x0 + x1 + 1.0) * 0.5 * s, (y0 + y1 + 1.0) * 0.5 * s
        valid = ((topv > 0) & (bw * bh >= self.min_area)).to(logits.dtype)
        cls_scores = torch.stack([torch.gather(flat(cls_max)[:, c], 1, topi) for c in range(self.nc)], dim=1) * valid.unsqueeze(1)  # (B,nc,k)
        cls_arg = cls_scores.argmax(dim=1)                                                     # (B,k)
        coeff = F.one_hot(cls_arg, self.pc).to(logits.dtype).permute(0, 2, 1) * valid.unsqueeze(1)  # (B,32,k)
        boxes = torch.stack([cx, cy, bw, bh], dim=1) * valid.unsqueeze(1)                     # (B,4,k)
        outputs = torch.cat([boxes, cls_scores, coeff], dim=1)                                  # (B,4+nc+32,k)
        # proto: 클래스 확률의 로짓 (1/proto_stride), 32 채널로 패딩
        p = F.avg_pool2d(cls_prob, self.ps, self.ps).clamp(1e-6, 1 - 1e-6)
        proto = torch.log(p / (1 - p))
        if self.pc > self.nc:
            proto = torch.cat([proto, torch.zeros(B, self.pc - self.nc, proto.shape[2], proto.shape[3], device=logits.device, dtype=logits.dtype)], dim=1)
        return outputs, proto


class DefectUNet(nn.Module):
    """FringeNormalize → ConvNeXt-T UNet → (export_mode) SemanticToYoloSeg. 입력 (B,1|3,H,W) 0~255."""
    def __init__(self, nc=4, pre_out='bgr', pretrained=True, **post_kw):
        super().__init__()
        self.pre = FringeNormalize(out=pre_out)
        self.unet = ConvNeXtUNet(nc + 1, pretrained=pretrained)
        self.post = SemanticToYoloSeg(nc, bg_channel=0, **post_kw)
        self.export_mode = False

    def forward(self, x):
        logits = self.unet(self.pre(x))
        return self.post(logits) if self.export_mode else logits


# ----------------------------------------------------------------------------------------------
# YOLO: 전처리 층을 0번에 넣은 yaml + 가중치 이식
# ----------------------------------------------------------------------------------------------
def register_ultralytics():
    """ultralytics parse_model 이 yaml 의 전처리 층(PRE_LAYERS)을 찾을 수 있게 등록 (학습·로드 전에 한 번 호출)."""
    import ultralytics.nn.tasks as tasks
    tasks.FringeNormalizeLayer = FringeNormalizeLayer
    tasks.FringeNormalize2Layer = FringeNormalize2Layer
    tasks.ZNormalizeLayer = ZNormalizeLayer


def make_yolo_with_preprocess(out_yaml, size='s', nc=4, pre_out='bgr', pretrained=None, scale=1.0, save_pt=None, layer='FringeNormalizeLayer'):
    """ultralytics yolo26{size}-seg.yaml 에 전처리 층 layer(기본 FringeNormalize) 를 0번 층으로 넣은 yaml 을 쓰고, YOLO 객체를 돌려준다.
    pretrained(.pt) 를 주면 층 인덱스를 +1 밀어 이식한다 (Segment 헤드의 nc 가 다르면 그 층은 빼고).
    scale: ultralytics 는 이미지를 0~1 로 넣으므로 기본 1.0 (ONNX 입력도 0~1 — rov preprocess 와 같음).
    save_pt: 이식한 가중치를 ultralytics 형식 .pt 로 저장 — **학습은 이 .pt 로 시작해야 이식 가중치가 유지된다**
    (yaml 로 만든 모델로 train() 하면 trainer 가 yaml 에서 다시 만들어 가중치가 사라진다)."""
    import yaml
    from ultralytics import YOLO
    register_ultralytics()
    from ultralytics.nn.tasks import yaml_model_load
    d = yaml_model_load(f'yolo26{size}-seg.yaml')
    def shift(f):
        if isinstance(f, int):
            return f + 1 if f >= 0 else f
        return [shift(v) for v in f]
    for sec in ('backbone', 'head'):
        d[sec] = [[shift(l[0])] + list(l[1:]) for l in d[sec]]
    d['backbone'] = [[-1, 1, layer, [pre_out, float(scale)]]] + d['backbone']
    d['nc'] = nc
    # ultralytics 는 파일 이름의 글자(yolo26s…)로 scale 을 정하므로, 이름과 무관하게 size 의 depth/width/max_channels 를 yaml 에 박아 둔다
    if 'scales' in d:
        dm, wm, mc = d['scales'][size][:3]
        d['depth_multiple'], d['width_multiple'], d['max_channels'] = dm, wm, mc
        d.pop('scales'); d.pop('scale', None)
    with open(out_yaml, 'w') as f:
        yaml.safe_dump(d, f, sort_keys=False)
    model = YOLO(out_yaml, task='segment')
    if pretrained:
        sd = torch.load(pretrained, map_location='cpu', weights_only=False)
        src = (sd.get('model') or sd.get('ema')).float().state_dict()
        shifted = {}
        for k, v in src.items():
            if k.startswith('model.'):
                i, rest = k[6:].split('.', 1)
                shifted[f'model.{int(i) + 1}.{rest}'] = v
        dst = model.model.state_dict()
        ok = {k: v for k, v in shifted.items() if k in dst and dst[k].shape == v.shape}
        model.model.load_state_dict(ok, strict=False)
        print(f'pretrained 이식: {len(ok)}/{len(dst)} 텐서 (모양 다른 {len(shifted) - len(ok)}개 제외, 대부분 nc 다른 헤드)')
    if save_pt:
        import copy
        from ultralytics.utils import DEFAULT_CFG_DICT
        m = copy.deepcopy(model.model).half()
        m.args = {k: v for k, v in DEFAULT_CFG_DICT.items()}
        torch.save({'model': m, 'ema': None, 'epoch': -1, 'train_args': {'task': 'segment', 'imgsz': 448}, 'date': __import__('datetime').datetime.now().isoformat()}, save_pt)
        print('saved', save_pt)
    return model


# ----------------------------------------------------------------------------------------------
def _test():
    import numpy as np, cv2
    torch.manual_seed(0)
    H = W = 448; nc = 4
    # 합성: 배경 + 블롭 여러 개(클래스 섞어서), 3px 선 포함
    lab = np.zeros((H, W), np.int32)
    rng = np.random.default_rng(1)
    for _ in range(12):
        c = int(rng.integers(1, nc + 1)); x, y = rng.integers(20, W - 40, 2); r = int(rng.integers(3, 25))
        cv2.circle(lab, (int(x), int(y)), r, c, -1)
    cv2.line(lab, (50, 400), (300, 380), 3, 3)
    logits = torch.full((1, nc + 1, H, W), -4.0); logits[0, 0] = 4.0
    for c in range(1, nc + 1):
        m = torch.from_numpy((lab == c).copy()); logits[0, c][m] = 6.0; logits[0, 0][m] = -6.0
    post = SemanticToYoloSeg(nc).eval()
    with torch.no_grad():
        out, proto = post(logits)
    det = out[0].T.numpy(); det = det[det[:, 4:4 + nc].max(1) > 0.3]
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats((lab > 0).astype(np.uint8), connectivity=8)
    print(f'합성 테스트: OpenCV 성분 {n_cc - 1}개, 어댑터 검출 {len(det)}개; outputs {tuple(out.shape)} proto {tuple(proto.shape)}')
    # bbox 대조 (중심 가까운 것끼리)
    err = []
    for st in stats[1:]:
        x, y, w, h = st[:4]; cx, cy = x + w / 2, y + h / 2
        j = np.argmin((det[:, 0] - cx) ** 2 + (det[:, 1] - cy) ** 2); err.append((abs(det[j, 2] - w), abs(det[j, 3] - h)))
    err = np.array(err); print(f'  bbox 폭·높이 오차 평균 {err.mean(0).round(2)} px, 최대 {err.max(0)} px (cc_scale {post.s} → 최대 {post.s}px 기대)')
    if torch.cuda.is_available():
        import time
        pg = post.to('cuda:0'); lg = logits.to('cuda:0')
        with torch.no_grad():
            for _ in range(5): pg(lg)
            torch.cuda.synchronize(); t = time.time()
            for _ in range(20): pg(lg)
            torch.cuda.synchronize(); print(f'  후처리 GPU 시간 {(time.time() - t) / 20 * 1000:.2f} ms/장 (448, 이 PC)')
        post.to('cpu')
    cls_ok = sum(int(det[np.argmin((det[:, 0] - (st[0] + st[2] / 2)) ** 2 + (det[:, 1] - (st[1] + st[3] / 2)) ** 2), 4:4 + nc].argmax() + 1 == lab[st[1] + st[3] // 2, st[0] + st[2] // 2]) for st in stats[1:] if lab[st[1] + st[3] // 2, st[0] + st[2] // 2] > 0)
    print(f'  클래스 일치 {cls_ok}/{n_cc - 1}')
    # 전체 모델 ONNX
    m = DefectUNet(nc=nc, pretrained=False).eval(); m.export_mode = True
    x = torch.rand(1, 3, H, W) * 255
    path = '/tmp/claude-1000/-home-dxr-core-desktop-jhw/cf3ac299-bda7-41a3-986d-de9d0489a7e5/scratchpad/defect_unet_yolo.onnx'
    torch.onnx.export(m, x, path, input_names=['images'], output_names=['outputs', 'proto'], opset_version=17, dynamo=False, dynamic_axes={'images': {0: 'batch'}, 'outputs': {0: 'batch'}, 'proto': {0: 'batch'}})
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    with torch.no_grad():
        yt = m(x)
    yo = sess.run(None, {'images': x.numpy()})
    print(f'ONNX: outputs {yo[0].shape} proto {yo[1].shape}; torch 와 최대 차이 outputs {np.abs(yo[0] - yt[0].numpy()).max():.4f} proto {np.abs(yo[1] - yt[1].numpy()).max():.4f}; 파일 {os.path.getsize(path) / 1e6:.0f} MB')


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--test', action='store_true')
    ap.add_argument('--export-unet', metavar='OUT.onnx')
    ap.add_argument('--make-yolo', metavar='OUT.yaml')
    ap.add_argument('--size', default='s')
    ap.add_argument('--nc', type=int, default=4)
    ap.add_argument('--hw', type=int, default=448)
    ap.add_argument('--weights', help='UNet: 학습된 state_dict(.pt); YOLO: 이식할 사전학습 .pt')
    a = ap.parse_args()
    if a.test:
        _test()
    if a.export_unet:
        m = DefectUNet(nc=a.nc, pretrained=False).eval()
        if a.weights:
            m.load_state_dict(torch.load(a.weights, map_location='cpu'))
        m.export_mode = True
        torch.onnx.export(m, torch.rand(1, 3, a.hw, a.hw) * 255, a.export_unet, input_names=['images'], output_names=['outputs', 'proto'], opset_version=17, dynamo=False,
                          dynamic_axes={'images': {0: 'batch'}, 'outputs': {0: 'batch'}, 'proto': {0: 'batch'}})
        print('exported', a.export_unet)
    if a.make_yolo:
        y = make_yolo_with_preprocess(a.make_yolo, size=a.size, nc=a.nc, pretrained=a.weights)
        print(y.model.model[0], '| layers', len(y.model.model))
