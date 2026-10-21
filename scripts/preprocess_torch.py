#!/usr/bin/env python3
"""밝기·줄무늬 정규화 전처리(v5, scripts/preprocess_dataset.py)를 torch 레이어로 옮긴 것 — 모델 앞단에 붙여 학습·ONNX 내보내기용 (2026-10-21).

FringeNormalize(x) : x = (B,1|3,H,W) float, 값 범위 0~255 (기본) 또는 0~1(scale=1.0). 3채널이면 평균해 그레이로.
                     → (B,3,H,W) float 0~1
   out='gray' : 세 채널 모두  (128 + 40·z + 60·(top-hat − black-hat)) / 255   — preprocess_dataset.py --mode gray 의 PNG 와 같은 값
   out='bgr'  : [top-hat/4, (z+3)/6, black-hat/4]                              — --mode 3ch 의 PNG 를 cv2 로 읽은 순서
   out='rgb'  : 위를 뒤집은 것 (ultralytics 처럼 RGB 로 읽는 학습 코드용)

numpy 버전과 다른 점 (ONNX/TensorRT 에서 되는 연산만 쓰기 위해):
  - 센서 잡음 σ_n: 고주파 잔차의 MAD(중앙값) 대신 유효 영역 평균 절대편차 × 1.2533
  - m_ref: 유효 영역 국소 평균의 중앙값 대신 평균
  - 25px 원형 열림·닫힘, 41px 원형 opening/closing: 정사각 max-pool
  - 패턴 가중 w 의 구멍 메우기(101px 닫힘 + 둘러싸인 구멍): 정사각 closing(hole_close px) 만, 그 결과로 w 를 올림 (구멍 메우기는 생략)
  - 줄무늬 방향 선형 SE: 영상을 줄무늬가 가로가 되게 회전(grid_sample, 양선형)한 뒤 1×line max-pool, 되돌림
학습 파라미터는 없다(고정 레이어). ONNX opset 17 이상 (GridSample), TensorRT 8.5 이상.

python scripts/preprocess_torch.py --check DS [--n 20] [--onnx OUT.onnx]   # numpy 버전과 비교 + ONNX 내보내기·onnxruntime 검증
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gauss1d(sigma):
    r = int(math.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    return k / k.sum()


class FringeNormalize(nn.Module):
    def __init__(self, sigma=25.0, line=61, disk=41, denoise=1.2, valid_mean=12.0, r0=1.5, r1=4.0, outside_floor=6.0, inside_floor=2.0,
                 hole_close=101, w_sigma=25.0, scale=255.0, out='gray'):
        super().__init__()
        assert out in ('gray', 'bgr', 'rgb')
        self.sigma, self.line, self.disk, self.denoise = sigma, int(line), int(disk), denoise
        self.valid_mean, self.r0, self.r1, self.outside_floor, self.inside_floor = valid_mean, r0, r1, outside_floor, inside_floor
        self.hole_close, self.scale, self.out = int(hole_close), scale, out
        self.register_buffer('k_sigma', _gauss1d(sigma))
        self.register_buffer('k_w', _gauss1d(w_sigma))
        self.register_buffer('k_hp', _gauss1d(1.5))
        self.register_buffer('k_den', _gauss1d(denoise))
        sob = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        self.register_buffer('sobel_x', sob.view(1, 1, 3, 3))
        self.register_buffer('sobel_y', sob.t().contiguous().view(1, 1, 3, 3))

    # --- 기본 연산 ---------------------------------------------------------------------------
    def _blur(self, x, k):
        r = (k.numel() - 1) // 2
        kx = k.view(1, 1, 1, -1)
        ky = k.view(1, 1, -1, 1)
        x = F.pad(x, (r, r, 0, 0), mode='reflect')
        x = F.conv2d(x, kx)
        x = F.pad(x, (0, 0, r, r), mode='reflect')
        return F.conv2d(x, ky)

    @staticmethod
    def _dilate(x, kh, kw):
        return F.max_pool2d(x, (kh, kw), stride=1, padding=(kh // 2, kw // 2))

    @classmethod
    def _erode(cls, x, kh, kw):
        return -cls._dilate(-x, kh, kw)

    def _open(self, x, kh, kw):
        return self._dilate(self._erode(x, kh, kw), kh, kw)

    def _close(self, x, kh, kw):
        return self._erode(self._dilate(x, kh, kw), kh, kw)

    def _stripe_angle(self, x):
        """줄무늬 진행 방향(라디안). 구조 텐서의 지배 gradient 방향 + 90°."""
        gx = F.conv2d(F.pad(x, (1, 1, 1, 1), mode='reflect'), self.sobel_x)
        gy = F.conv2d(F.pad(x, (1, 1, 1, 1), mode='reflect'), self.sobel_y)
        jxx = (gx * gx).sum(dim=(1, 2, 3))
        jyy = (gy * gy).sum(dim=(1, 2, 3))
        jxy = (gx * gy).sum(dim=(1, 2, 3))
        return 0.5 * torch.atan2(2 * jxy, jxx - jyy) + math.pi / 2

    @staticmethod
    def _rotate(x, ang):
        """각 배치를 ang(라디안)만큼 회전. 바깥은 반사 채움. (affine_grid 대신 격자를 직접 만들어 ONNX opset 16+ 에서 GridSample 만 쓰게 함)"""
        B, _, H, W = x.shape
        ys = torch.linspace(-1 + 1.0 / H, 1 - 1.0 / H, H, device=x.device, dtype=x.dtype)
        xs = torch.linspace(-1 + 1.0 / W, 1 - 1.0 / W, W, device=x.device, dtype=x.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing='ij')
        c = torch.cos(ang).view(B, 1, 1)
        s = torch.sin(ang).view(B, 1, 1)
        u = c * gx - s * gy
        v = s * gx + c * gy
        grid = torch.stack([u, v], dim=-1)                                    # (B,H,W,2)
        return F.grid_sample(x, grid, mode='bilinear', padding_mode='reflection', align_corners=False)

    # --- 본체 ---------------------------------------------------------------------------------
    def forward(self, x):
        if x.shape[1] == 3:
            x = x.mean(dim=1, keepdim=True)
        x = x.float() * (255.0 / self.scale)                        # 0~255 로 맞춤
        m = self._blur(x, self.k_sigma)
        v = self._blur((x - m) ** 2, self.k_sigma)
        valid0 = (m > self.valid_mean).float()
        # 센서 잡음: 고주파 잔차의 유효 영역 평균 절대편차 (MAD 대체), 밝기 비례 바닥
        hp = x - self._blur(x, self.k_hp)
        cnt = valid0.sum(dim=(1, 2, 3), keepdim=True).clamp_min(1.0)
        hp_mean = (hp * valid0).sum(dim=(1, 2, 3), keepdim=True) / cnt
        sn = 1.2533 * ((hp - hp_mean).abs() * valid0).sum(dim=(1, 2, 3), keepdim=True) / cnt + 0.5
        mref = ((m * valid0).sum(dim=(1, 2, 3), keepdim=True) / cnt).clamp_min(1.0)
        sn_loc = sn * torch.sqrt(m.clamp_min(1.0) / mref)
        # 패턴 가중 w: 변조 비율 r0→0, r1→1, 어두운 곳 0; 큰 닫힘으로 둘러싸인 구멍을 패턴으로; σ_w 블러
        w = ((torch.sqrt(v) / sn_loc - self.r0) / (self.r1 - self.r0)).clamp(0, 1) * ((m - self.valid_mean) / self.valid_mean).clamp(0, 1)
        w = torch.maximum(w, self._close((w > 0.5).float(), self.hole_close, self.hole_close))
        w = self._blur(w, self.k_w)
        floor = self.outside_floor + (self.inside_floor - self.outside_floor) * w
        s = torch.sqrt(v + (floor * sn_loc) ** 2)
        z = ((x - m) / s).clamp(-3, 3)
        # 줄무늬 방향 선형 opening/closing (회전 → 가로 max-pool → 되돌림) 과 정사각 opening/closing
        d = self._blur(x, self.k_den)
        ang = self._stripe_angle(x)
        dr = self._rotate(d, -ang)
        op_l = self._rotate(self._open(dr, 1, self.line), ang)
        cl_l = self._rotate(self._close(dr, 1, self.line), ang)
        op = torch.maximum(op_l, self._open(d, self.disk, self.disk))
        cl = torch.minimum(cl_l, self._close(d, self.disk, self.disk))
        wh = ((d - op) / s).clamp(0, 4) * w
        bh = ((cl - d) / s).clamp(0, 4) * w
        if self.out == 'gray':
            g = ((128 + 40 * z + 60 * (wh - bh)).clamp(0, 255) / 255.0)
            return g.expand(-1, 3, -1, -1).contiguous()
        chans = [wh / 4, (z + 3) / 6, bh / 4]                     # bgr: [top-hat, z, black-hat]
        if self.out == 'rgb':
            chans = chans[::-1]
        return torch.cat(chans, dim=1)


class WithPreprocess(nn.Module):
    """FringeNormalize 를 모델 앞에 붙인 래퍼 (ONNX 내보내기·학습 공용). model 은 (B,3,H,W) 0~1 입력을 받는 것으로 가정."""
    def __init__(self, model, **kw):
        super().__init__()
        self.pre = FringeNormalize(**kw)
        self.model = model

    def forward(self, x):
        return self.model(self.pre(x))


def _check(args):
    import os, random, sys, time
    import cv2
    import numpy as np
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from preprocess_dataset import preprocess_v5, to_gray
    random.seed(0)
    names = sorted(f for f in os.listdir(os.path.join(args.check, 'images')) if f.endswith('.png'))
    names = random.sample(names, min(args.n, len(names)))
    dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    mod = FringeNormalize(out='gray').to(dev).eval()
    maes, cors, ts = [], [], []
    for f in names:
        im = cv2.imread(os.path.join(args.check, 'images', f), 0)
        z, wh, bh, _ = preprocess_v5(im)
        ref = to_gray(z, wh, bh).astype(np.float32) / 255
        x = torch.from_numpy(im).float()[None, None].to(dev)
        torch.cuda.synchronize() if dev != 'cpu' else None
        t = time.time()
        with torch.no_grad():
            y = mod(x)[0, 0].cpu().numpy()
        torch.cuda.synchronize() if dev != 'cpu' else None
        ts.append(time.time() - t)
        maes.append(np.abs(y - ref).mean() * 255)
        cors.append(np.corrcoef(y.ravel(), ref.ravel())[0, 1])
    print(f'numpy 버전과 비교 ({len(names)}장, gray): 평균 절대차 {np.mean(maes):.1f} (0~255), 상관 {np.mean(cors):.3f}, torch {np.median(ts) * 1000:.0f} ms/장 ({dev})')
    if args.onnx:
        import onnxruntime as ort
        x = torch.randn(1, 3, 896, 896, device=dev) * 40 + 60
        torch.onnx.export(mod, x, args.onnx, input_names=['images'], output_names=['normalized'], opset_version=17, dynamo=False,
                          dynamic_axes={'images': {0: 'batch'}, 'normalized': {0: 'batch'}})
        sess = ort.InferenceSession(args.onnx, providers=['CPUExecutionProvider'])
        im = cv2.imread(os.path.join(args.check, 'images', names[0]), 0)
        inp = np.repeat(im[None, None].astype(np.float32), 3, 1)
        with torch.no_grad():
            yt = mod(torch.from_numpy(inp).to(dev))[0, 0].cpu().numpy()
        yo = sess.run(None, {'images': inp})[0][0, 0]
        print(f'ONNX {args.onnx}: onnxruntime 와 torch 차이 최대 {np.abs(yo - yt).max() * 255:.2f} (0~255), 크기 {os.path.getsize(args.onnx) / 1e6:.1f} MB')


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check', help='패치 데이터셋 폴더 (images/)')
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--onnx', help='ONNX 로 내보낼 경로')
    a = ap.parse_args()
    if a.check:
        _check(a)
