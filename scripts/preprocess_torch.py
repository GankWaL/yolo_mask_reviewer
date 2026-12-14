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
  - 패턴 가중 w 의 구멍 메우기: (w>0.5 를 hole_close px 정사각 닫힘)의 배경을 1/hole_scale 해상도에서 테두리 씨앗으로 max-pool 전파해,
    닿지 않는 배경 = 둘러싸인 구멍 → w=1 (연결성분 대신). 닫힘 자체로 w 를 올리지는 않는다(numpy 와 같음)
  - 줄무늬 방향 선형 SE: 영상을 줄무늬가 가로가 되게 회전(grid_sample, 양선형)한 뒤 1×line max-pool, 되돌림. 입력이 448² 보다 크면
    회전·선형 SE 를 1/⌈max(H,W)/448⌉ 해상도에서 하고 업샘플. 줄무늬 각도는 1/4 해상도 구조 텐서로 (TensorRT 10.1 이 896² 원해상도 각도 → GridSample
    조합에서 빌드 중 FPE 로 죽음, 2026-10-21 확인; 1/4 해상도 각도면 정상)
학습 파라미터는 없다(고정 레이어). ONNX opset 17 이상 (GridSample), TensorRT 8.5 이상.
변형: FringeNormalize2 = 회전 부호·화소 좌표 회전·대각선 캔버스를 고친 판, ZNormalize = z 정규화만 ((z+3)/6 3채널).
FringeNormalize 자체의 계산은 바꾸지 않는다 — 기존 가중치(.pt)가 이 클래스를 피클로 참조한다.
TensorRT FP16 엔진에서도 넘치지 않게 창 전체 통계는 _gmean(풀링 후 평균, 줄인 값)으로, 제곱은 줄인 값으로 계산한다 (2026-11-26).
FP32 값은 예전 식(합÷개수)과 같다 — 입력 H·W 가 32 의 배수일 때 정확히, 아니면 가장자리 블록 가중만큼 근사.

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
                 hole_close=101, w_sigma=25.0, hole_scale=8, hole_iters=64, scale=255.0, out='gray', rotate=True, hole=True, rot_scale=None):
        super().__init__()
        assert out in ('gray', 'bgr', 'rgb')
        self.sigma, self.line, self.disk, self.denoise = sigma, int(line), int(disk), denoise
        self.valid_mean, self.r0, self.r1, self.outside_floor, self.inside_floor = valid_mean, r0, r1, outside_floor, inside_floor
        self.hole_close, self.hole_scale, self.hole_iters, self.scale, self.out = int(hole_close), int(hole_scale), int(hole_iters), scale, out
        self.rotate, self.hole = bool(rotate), bool(hole)                 # 진단용: 회전 선형 SE / 구멍 채우기 끄기
        self.rot_max = 448                                                # 회전·선형 SE 해상도 상한 (정적 크기일 때 자동 선택)
        self.rot_scale = rot_scale                                        # 동적 H×W ONNX 용 고정 배율 (예: 4 → 1792 입력도 448 에서 회전). None = 정적 자동
        self.stat_scale = 4                                           # σ25 통계·w 는 1/4 해상도에서 계산 후 업샘플
        self.register_buffer('k_sigma', _gauss1d(sigma / self.stat_scale))
        self.register_buffer('k_w', _gauss1d(w_sigma / self.stat_scale))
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
        # 정사각/직사각 SE 의 dilation = 세로 k×1 뒤 가로 1×k (분리형, 결과 동일, 연산 k² → 2k)
        if kh > 1:
            x = F.max_pool2d(x, (kh, 1), stride=1, padding=(kh // 2, 0))
        if kw > 1:
            x = F.max_pool2d(x, (1, kw), stride=1, padding=(0, kw // 2))
        return x

    @classmethod
    def _erode(cls, x, kh, kw):
        return -cls._dilate(-x, kh, kw)

    def _open(self, x, kh, kw):
        return self._dilate(self._erode(x, kh, kw), kh, kw)

    def _close(self, x, kh, kw):
        return self._erode(self._dilate(x, kh, kw), kh, kw)

    @staticmethod
    def _gmean(t, k1, k2=1):
        """창 전체 평균 (B,1,1,1). TensorRT FP16 엔진은 창 전체 축약의 합을 FP16 으로 두어 합이 65504 를 넘으면 inf 가 된다
        (10.1, 2026-11-26 확인). 그래서 k1(×k2) 평균 풀링으로 원소 수를 줄인 뒤 평균한다 — H·W 가 k1·k2 의 배수면 FP32 값은
        한 번에 평균한 것과 같다. 호출하는 쪽은 |t| 를 줄여 넣어 (최대 입력 1280×2048 에서) 마지막 합이 65504 를 넘지 않게 한다."""
        t = F.avg_pool2d(t, k1, k1, ceil_mode=True)
        if k2 > 1:
            t = F.avg_pool2d(t, k2, k2, ceil_mode=True)
        return t.mean(dim=(1, 2, 3), keepdim=True)

    def _stripe_angle(self, x):
        """줄무늬 진행 방향(라디안). 구조 텐서의 지배 gradient 방향 + 90°. 1/4 해상도에서 계산한다
        (방향은 전역값이라 충분하고, TensorRT 10.1 은 896² 원해상도 합 → GridSample 격자 조합에서 빌드 중 FPE 로 죽는다; 2026-10-21 확인)."""
        # FP16 안전: 0~1 로 줄여 기울기 ≤ 4, 제곱 ≤ 16 → 합 대신 _gmean. 각도는 비율이라 배율과 무관하다.
        x = F.avg_pool2d(x, 4, 4) / 256.0
        gx = F.conv2d(F.pad(x, (1, 1, 1, 1), mode='reflect'), self.sobel_x)
        gy = F.conv2d(F.pad(x, (1, 1, 1, 1), mode='reflect'), self.sobel_y)
        jxx = self._gmean(gx * gx, 8)[:, 0, 0, 0]
        jyy = self._gmean(gy * gy, 8)[:, 0, 0, 0]
        jxy = self._gmean(gx * gy, 8)[:, 0, 0, 0]
        num, den = 2 * jxy, jxx - jyy
        # ONNX 는 atan2 를 Div→Atan 으로 풀어 기울기가 없으면(평평한 창, FP16 언더플로) 0/0 = NaN 이 된다. torch 처럼 0 이 되게 분모를 1 로.
        den = torch.where((num == 0) & (den == 0), torch.ones_like(den), den)
        return 0.5 * torch.atan2(num, den) + math.pi / 2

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
    def _to_gray255(self, x):
        if x.shape[1] == 3:
            x = x.mean(dim=1, keepdim=True)
        return x.float() * (255.0 / self.scale)                     # 0~255 로 맞춤

    def _znorm(self, x):
        """국소 밝기·대비 정규화. x = (B,1,H,W) 0~255 → z(−3~3), 분모 s, 패턴 가중 w."""
        ss = self.stat_scale
        up = lambda t: F.interpolate(t, size=x.shape[-2:], mode='bilinear', align_corners=False)  # noqa: E731
        xs_ = F.avg_pool2d(x, ss, ss)                                 # 1/4 해상도 통계
        m_s = self._blur(xs_, self.k_sigma)
        m = up(m_s)
        q = (x - m) / 16.0                                              # FP16 안전: (x−m)² 는 65025 까지라 1/16 로 줄여 제곱 (v/256)
        sd = 16.0 * torch.sqrt(up(self._blur(F.avg_pool2d(q * q, ss, ss), self.k_sigma)))   # = sqrt(v), 국소 표준편차
        valid0 = (m > self.valid_mean).float()
        # 센서 잡음: 고주파 잔차의 유효 영역 평균 절대편차 (MAD 대체), 밝기 비례 바닥
        hp = x - self._blur(x, self.k_hp)
        # 유효 영역 평균 = 평균(값·마스크) / 평균(마스크) — 합÷개수와 같은 값이고 FP16 에서 넘치지 않는다 (_gmean, 값은 1/16·1/32 로 줄여 넣음).
        # 유효 화소가 없으면 분자도 0 이라 결과 0 — 예전 cnt.clamp_min(1) 과 같다.
        frac = self._gmean(valid0, 8, 4)
        frac = torch.where(frac > 0, frac, torch.ones_like(frac))
        hp_mean = 16.0 * self._gmean(hp * valid0 / 16.0, 8, 4) / frac
        sn = 1.2533 * 32.0 * self._gmean((hp - hp_mean).abs() * valid0 / 32.0, 8, 4) / frac + 0.5
        mref = (16.0 * self._gmean(m * valid0 / 16.0, 8, 4) / frac).clamp_min(1.0)
        sn_loc = sn * torch.sqrt(m.clamp_min(1.0) / mref)
        # 패턴 가중 w: 변조 비율 r0→0, r1→1, 어두운 곳 0; 큰 닫힘으로 둘러싸인 구멍을 패턴으로; σ_w 블러
        w_full = ((sd / sn_loc - self.r0) / (self.r1 - self.r0)).clamp(0, 1) * ((m - self.valid_mean) / self.valid_mean).clamp(0, 1)
        w = F.avg_pool2d(w_full, ss, ss)                                # 1/4 해상도에서 구멍 채우기·블러
        if getattr(self, 'hole', True):
            hc = max(3, (self.hole_close // ss) | 1)
            # 패턴에 둘러싸인 구멍 = (w>0.5 를 닫은 것)의 배경 중 테두리에서 닿지 않는 곳 (저해상 max-pool 전파)
            vmc = self._close((w > 0.5).float(), hc, hc)
            hs = max(1, self.hole_scale // ss)
            bg = 1.0 - F.max_pool2d(vmc, hs, hs)
            edge = torch.zeros_like(bg)
            edge[:, :, 0, :] = 1; edge[:, :, -1, :] = 1; edge[:, :, :, 0] = 1; edge[:, :, :, -1] = 1
            reach = edge * bg
            for _ in range(getattr(self, 'hole_iters', 64)):
                reach = F.max_pool2d(reach, 3, 1, 1) * bg
            hole = F.interpolate((bg - reach).clamp(0, 1), size=vmc.shape[-2:], mode='nearest') * (1.0 - vmc)
            w = torch.maximum(w, hole)
        w = up(self._blur(w, self.k_w))
        floor = self.outside_floor + (self.inside_floor - self.outside_floor) * w
        # s = sqrt(v + (floor·sn_loc)²) 를 hypot 꼴로 (FP16 에서 제곱합이 넘치거나 아주 작은 항이 0 으로 날지 않게). floor·sn_loc ≥ 0.06 > 0
        b = floor * sn_loc
        hi, lo = torch.maximum(sd, b), torch.minimum(sd, b)
        s = hi * torch.sqrt(1.0 + (lo / hi) ** 2)
        z = ((x - m) / s).clamp(-3, 3)
        return z, s, w

    def _rot_res(self, x):
        """회전·선형 SE 해상도 배율 rs (1/rs 해상도에서 한다)."""
        # getattr: 옛 체크포인트(.pt 에 피클된 층)에 없는 속성은 기본값으로 (하위 호환)
        rot_scale = getattr(self, 'rot_scale', None); rot_max = getattr(self, 'rot_max', 448)
        H, W = x.shape[-2], x.shape[-1]
        return int(rot_scale) if rot_scale else int(max(1, -(-max(int(H), int(W)) // rot_max)))

    def _line_open_close(self, x, d):
        """줄무늬 방향 선형 opening/closing (회전 → 가로 max-pool → 되돌림). 이 기본판은 회전 부호가 반대이고 정규화 좌표 회전이다
        (옛 가중치의 동작 그대로 둔다. 고친 것은 FringeNormalize2)."""
        up = lambda t: F.interpolate(t, size=x.shape[-2:], mode='bilinear', align_corners=False)  # noqa: E731
        ang = self._stripe_angle(x)
        rs = self._rot_res(x)
        if rs > 1:
            ds_ = F.avg_pool2d(d, rs, rs)
            ln = int(max(3, (self.line // rs) | 1))
            dr = self._rotate(ds_, -ang)
            op_l = up(self._rotate(self._open(dr, 1, ln), ang))
            cl_l = up(self._rotate(self._close(dr, 1, ln), ang))
        else:
            dr = self._rotate(d, -ang)
            op_l = self._rotate(self._open(dr, 1, self.line), ang)
            cl_l = self._rotate(self._close(dr, 1, self.line), ang)
        return op_l, cl_l

    def forward(self, x):
        x = self._to_gray255(x)
        z, s, w = self._znorm(x)
        # 줄무늬 방향 선형 opening/closing 과 정사각 opening/closing
        d = self._blur(x, self.k_den)
        if getattr(self, 'rotate', True):
            op_l, cl_l = self._line_open_close(x, d)
        else:
            op_l, cl_l = self._open(d, 1, self.line), self._close(d, 1, self.line)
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


class FringeNormalize2(FringeNormalize):
    """FringeNormalize 의 줄무늬 방향 회전을 고친 판 (나머지 계산·출력은 같다).
    - 부호: 줄무늬 각 θ 만큼 돌려 줄무늬를 가로로 놓고(기본판은 −θ 라 2θ 로 감), 선형 SE 뒤 −θ 로 되돌린다.
    - 화소 좌표 회전: 가로·세로가 다른 입력에서도 참 회전 (기본판은 정규화 좌표 −1~1 회전이라 비정사각에서 찌그러짐).
    - 대각선 길이 캔버스: 회전한 영상 전체가 들어가는 (대각선 이상) 캔버스에 펴서 선형 SE 를 하고 원래 크기로 되돌린다
      (모서리가 잘리지 않고, 되돌릴 때 캔버스 밖을 읽지 않는다). 캔버스 가로·세로는 입력과 짝·홀을 맞춰 반 화소 어긋남이 없게 한다.
    연산은 GridSample·max-pool 뿐 (기본판과 같다). 계산량은 선형 SE 부분이 캔버스 넓이만큼 (정사각 입력에서 약 2배) 는다.
    캔버스 크기를 파이썬 정수로 굳히므로 동적 H×W ONNX 내보내기는 안 된다 (기본판은 rot_scale 로 된다). ONNX·TensorRT 는 검증하지 않았다."""

    @staticmethod
    def _rotate_px(x, ang, out_hw):
        """출력 (oh,ow) 의 화소 p(중심 원점, 화소 단위)에 입력의 R(ang)·p 를 양선형으로 담는다. 입력 밖은 반사 채움."""
        B, _, H, W = x.shape
        oh, ow = out_hw
        ys = torch.arange(oh, device=x.device, dtype=x.dtype) - (oh - 1) / 2.0
        xs = torch.arange(ow, device=x.device, dtype=x.dtype) - (ow - 1) / 2.0
        gy, gx = torch.meshgrid(ys, xs, indexing='ij')
        c = torch.cos(ang).view(B, 1, 1).to(x.dtype)
        s = torch.sin(ang).view(B, 1, 1).to(x.dtype)
        u = (c * gx - s * gy) * (2.0 / W)                                     # 입력 화소 좌표 → 정규화 (align_corners=False)
        v = (s * gx + c * gy) * (2.0 / H)
        grid = torch.stack([u, v], dim=-1)                                    # (B,oh,ow,2)
        return F.grid_sample(x, grid, mode='bilinear', padding_mode='reflection', align_corners=False)

    def _line_open_close(self, x, d):
        up = lambda t: F.interpolate(t, size=x.shape[-2:], mode='bilinear', align_corners=False)  # noqa: E731
        ang = self._stripe_angle(x)
        rs = self._rot_res(x)
        src = F.avg_pool2d(d, rs, rs) if rs > 1 else d
        ln = int(max(3, (self.line // rs) | 1)) if rs > 1 else self.line
        h, w = int(src.shape[-2]), int(src.shape[-1])
        L = int(math.ceil(math.hypot(h, w)))
        ch, cw = L + ((L - h) & 1), L + ((L - w) & 1)
        can = self._rotate_px(src, ang, (ch, cw))                             # 줄무늬가 가로가 된 캔버스
        op_l = self._rotate_px(self._open(can, 1, ln), -ang, (h, w))
        cl_l = self._rotate_px(self._close(can, 1, ln), -ang, (h, w))
        if rs > 1:
            op_l, cl_l = up(op_l), up(cl_l)
        return op_l, cl_l


class ZNormalize(FringeNormalize):
    """FringeNormalize 에서 국소 밝기·대비 정규화(z)만 남긴 층: 회전·top-hat/black-hat·구멍 채우기 없음 (w 는 블러만).
    출력은 (z+3)/6 을 3채널로 복제 (out='z3' 만)."""
    def __init__(self, out='z3', scale=255.0, **kw):
        assert out == 'z3', out
        super().__init__(out='bgr', scale=scale, rotate=False, hole=False, **kw)
        self.zout = out

    def forward(self, x):
        x = self._to_gray255(x)
        z, _, _ = self._znorm(x)
        return ((z + 3) / 6).expand(-1, 3, -1, -1).contiguous()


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
