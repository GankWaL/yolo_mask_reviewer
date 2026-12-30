#!/usr/bin/env python3
"""결함 학습의 클래스 균형 증강 (2026-12-29) — train_defects.py --balance-aug 가 쓴다.

① 드문 클래스 타일 반복 (repeat factor sampling): 클래스 c 가 든 타일의 비율 f_c(라벨 있는 타일 중) 가 REPEAT_T 보다 작으면 그 타일을 √(T/f_c) 배로 넣는다.
② 드문 결함 합성: 확률 P 로 학습 타일 하나에 다른 학습 타일의 결함 하나를 옮긴다. 결함 클래스는 역빈도로 고르고, 재료 PICKS 개 × 자리 TRIES 곳 중 가장 맞는 것을 쓰며 not_defect 는 옮기지 않는다.
   오려 붙이면 투사 줄무늬가 끊긴 경계가 생기므로 픽셀을 옮기지 않는다: 원본에서 결함 자리를 주변으로 메운 배경(inpaint)을 빼 "결함이 만든 밝기 차이"만
   뽑고, 그 배경과 가장 비슷한 자리(재료마다 TRIES 곳)를 찾아 더한다 (차이 MAX_DIFF 이내). 비슷한 자리가 없거나 더한 뒤 대비가 약하면(포화·어두운 자리) 넣지 않는다.
   배경을 메울 수 없는 두꺼운 결함(안쪽 반지름 > MAX_R)·타일 경계에 잘린 결함은 재료로 쓰지 않는다 → 그런 것은 ① 로만 늘어난다.
not_defect 는 어느 쪽으로도 늘리지 않는다 (jhw 2026-12-29): 제품 형상이라 놓인 위치가 뜻을 가지는 하드 네거티브다. not_defect 가 든 타일은 반복하지 않고
옮기지도 않는다. ultralytics copy_paste 도 not_defect 를 뒤집어 붙일 수 있어 train_defects.py 가 0 으로 끈다.
ultralytics copy_paste(flip) 는 한 장의 라벨 수 × 비율을 반올림해 고르므로 0.1 이면 라벨 6개 이상인 타일(0.4%)에서만 돈다.

재료는 학습 데이터셋에서만 만든다. 미리보기: python scripts/defect_balance.py DATA.yaml OUT.jpg [--n 24]
"""
import math
import os
import random
import re

import cv2
import numpy as np

REPEAT_T = 0.25      # ① 기준 타일 비율
MAX_R = 14           # ② 재료 결함의 안쪽 반지름 상한 (px)
MAX_LEN = 220        # ② 재료 긴 변 상한 (px)
MARGIN = 14          # 재료 crop 여유
PICKS = 10           # ② 한 타일에 대 보는 재료 수
TRIES = 25           # ② 재료마다 자리 후보 수
MAX_DIFF = 16.0      # ② 자리 배경과 원본 배경의 평균 밝기 차 상한 (0~255)
KEEP = 0.8           # ② 넣은 뒤 대비가 원본 대비의 이 비율 이상이어야 한다
MIN_BG = 15.0        # ② 넣을 자리의 최소 평균 밝기 (패턴 밖 검은 바탕에는 넣지 않는다)
NOISE = 1.5          # ② 넣은 뒤 대비가 그 자리 잡음(고주파 평균 크기)의 이 배수 이상
MIN_CONTRAST = 6.0   # 재료로 쓸 최소 대비 (0~255)
BLOB = (6, 40.0)     # 안쪽 반지름·평균 대비가 둘 다 이보다 크면 줄무늬까지 결함으로 뽑힌 것으로 보고 버린다
NOT_DEFECT = 'not_defect'


def _donor(im, poly, cls):
    """원본 타일과 폴리곤(px) → 재료 (delta, 가중, 배경, crop 좌표 폴리곤, cls) 또는 None."""
    H, W = im.shape[:2]
    x0, y0 = poly.min(0); x1, y1 = poly.max(0)
    if x0 <= 2 or y0 <= 2 or x1 >= W - 3 or y1 >= H - 3 or max(x1 - x0, y1 - y0) > MAX_LEN:
        return None
    X0, Y0 = int(max(0, x0 - MARGIN)), int(max(0, y0 - MARGIN))
    X1, Y1 = int(min(W, x1 + MARGIN + 1)), int(min(H, y1 + MARGIN + 1))
    crop = im[Y0:Y1, X0:X1]
    p = poly - [X0, Y0]
    m = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
    rad = cv2.distanceTransform(m, cv2.DIST_L2, 3).max() if m.any() else 0
    if not 0 < rad <= MAX_R:
        return None
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    hole = cv2.dilate(m, k, iterations=2)
    bg = cv2.inpaint(crop, hole, 5, cv2.INPAINT_TELEA)
    bg = bg if bg.ndim == 3 else bg[..., None]
    delta = crop.astype(np.int16) - bg.astype(np.int16)
    w = cv2.GaussianBlur(cv2.dilate(m, k).astype(np.float32), (0, 0), 1.5)
    con = np.abs(delta[m > 0]).mean()
    if con < MIN_CONTRAST or (rad > BLOB[0] and con > BLOB[1]):
        return None
    return dict(delta=delta, w=w, bg=bg, m=m, poly=p.astype(np.float32), cls=int(cls))


def _spin(d, rng):
    """재료를 좌우·상하 뒤집기와 90° 돌리기로 바꾼다."""
    h, w = d['m'].shape
    a = {k: d[k] for k in ('delta', 'w', 'bg', 'm')}; p = d['poly'].copy()
    if rng.random() < .5:
        a = {k: v[:, ::-1] for k, v in a.items()}; p[:, 0] = w - 1 - p[:, 0]
    if rng.random() < .5:
        a = {k: v[::-1] for k, v in a.items()}; p[:, 1] = h - 1 - p[:, 1]
    if rng.random() < .5:
        a = {k: np.swapaxes(v, 0, 1) for k, v in a.items()}; p = p[:, ::-1].copy()
    return a, p


class BalancedPaste:
    """드문 결함 합성 변환. ultralytics Compose 맨 앞에 넣는다 (라벨: img, cls, instances)."""

    def __init__(self, donors, class_p, p):
        self.donors, self.p = donors, p                       # {cls: [재료]}
        self.cs = [c for c in donors if donors[c]]
        self.cp = [class_p[c] for c in self.cs]

    def __call__(self, labels):
        if not self.cs or random.random() >= self.p:
            return labels
        from ultralytics.utils.instance import Instances
        from ultralytics.utils.ops import resample_segments
        im = labels['img']; H, W = im.shape[:2]
        c = random.choices(self.cs, self.cp)[0]
        inst = labels['instances']
        inst.convert_bbox('xyxy'); inst.denormalize(W, H)
        gb = inst.bboxes
        # 배경이 가장 비슷한 재료·자리 (줄인 그림으로 비교)
        best = (MAX_DIFF, None)
        for _ in range(PICKS):
            a, poly = _spin(random.choice(self.donors[c]), random)
            h, w = a['m'].shape
            if h >= H or w >= W:
                continue
            s = max(1, int(math.sqrt(h * w) // 24))
            ref = a['bg'][::s, ::s].astype(np.int16)
            for _ in range(TRIES):
                x, y = random.randrange(W - w), random.randrange(H - h)
                e = float(np.abs(im[y:y + h:s, x:x + w:s].astype(np.int16) - ref).mean())
                if e < best[0] and not (len(gb) and ((gb[:, 0] < x + w) & (gb[:, 2] > x) & (gb[:, 1] < y + h) & (gb[:, 3] > y)).any()):
                    best = (e, (a, poly, x, y))
        if best[1] is None:
            return labels
        a, poly, x, y = best[1]
        h, w = a['m'].shape
        tgt = im[y:y + h, x:x + w].astype(np.float32)
        out = np.clip(tgt + a['delta'] * a['w'][..., None], 0, 255)
        on = a['m'] > 0
        con = np.abs(out - tgt)[on].mean()
        noise = np.abs(tgt - cv2.GaussianBlur(tgt, (0, 0), 2).reshape(tgt.shape)).mean()
        if tgt[on].mean() < MIN_BG or con < max(KEEP * np.abs(a['delta'][on]).mean(), NOISE * noise):
            return labels
        im = im.copy(); im[y:y + h, x:x + w] = out.round().astype(np.uint8)
        poly = poly + [x, y]
        n = inst.segments.shape[1] if len(inst.segments) else 1000
        seg = resample_segments([poly.astype(np.float32)], n=n)[0][None].astype(np.float32)
        box = np.array([[*poly.min(0), *poly.max(0)]], np.float32)
        new = Instances(box, seg, bbox_format='xyxy', normalized=False)
        labels['img'] = im
        labels['instances'] = Instances.concatenate([inst, new], axis=0) if len(inst) else new
        labels['cls'] = np.concatenate([labels['cls'].reshape(-1, 1), np.array([[c]], labels['cls'].dtype)], 0)
        return labels


def build_donors(ds, names, seed=0, per_class=1200):
    """학습 데이터셋의 라벨에서 재료를 뽑는다. 겹치는 타일에 같은 결함이 여러 번 나오므로 창 좌표로 한 번만 쓴다."""
    from concurrent.futures import ThreadPoolExecutor
    rng = random.Random(seed)
    want, seen = {}, set()
    for i, lb in enumerate(ds.labels):
        H, W = lb['shape']
        mt = re.match(r'(.*)_t(\d+)_(\d+)$', os.path.splitext(os.path.basename(ds.im_files[i]))[0])
        for c, sg in zip(lb['cls'].flatten().astype(int), lb['segments']):
            if names[c] == NOT_DEFECT:
                continue
            q = np.asarray(sg).reshape(-1, 2) * [W, H]
            a, b = q.min(0), q.max(0)
            if a.min() <= 2 or b[0] >= W - 3 or b[1] >= H - 3 or (b - a).max() > MAX_LEN:
                continue
            if mt:
                z = (a + b) / 2 + [int(mt[2]), int(mt[3])]
                key = (mt[1], int(c), *(z // 6).astype(int))
                if key in seen:
                    continue
                seen.add(key)
            want.setdefault(int(c), []).append((i, q))
    jobs = []
    for c, L in want.items():
        rng.shuffle(L)
        jobs += [(c, i, q) for i, q in L[:per_class]]

    def one(j):
        im = cv2.imread(ds.im_files[j[1]])
        return None if im is None else _donor(im, j[2], j[0])
    out = {c: [] for c in want}
    with ThreadPoolExecutor(4) as ex:
        for d in ex.map(one, jobs):
            if d:
                out[d['cls']].append(d)
    return out, {c: len(L) for c, L in want.items()}


def repeat_tiles(ds, names, t=REPEAT_T, seed=0):
    """드문 클래스 타일을 데이터셋 목록에서 반복한다 (not_defect 가 든 타일은 빼고). 반환: {클래스: 반복 배수}."""
    sets = [set(lb['cls'].flatten().astype(int)) for lb in ds.labels]
    lab = max(1, sum(bool(s) for s in sets))
    nd = names.index(NOT_DEFECT) if NOT_DEFECT in names else -1
    r = {c: max(1.0, math.sqrt(t * lab / max(1, sum(c in s for s in sets)))) for c in range(len(names)) if c != nd and any(c in s for s in sets)}
    rng = random.Random(seed)
    extra = []
    for i, s in enumerate(sets):
        f = 0 if nd in s else max([r[c] for c in s], default=1.0) - 1
        extra += [i] * (int(f) + (rng.random() < f % 1))
    for k in ('labels', 'im_files', 'npy_files', 'ims', 'im_hw0', 'im_hw'):
        v = getattr(ds, k)
        v.extend([v[i] for i in extra])
    ds.ni = len(ds.labels)
    return r, len(extra)


def install_balance(p, seed=0):
    """YOLODataset 의 학습용 변환에 ①② 를 넣는다. 데이터셋에 balance_counts(합성까지 센 기대 인스턴스 수)를 남긴다."""
    from ultralytics.data.dataset import YOLODataset
    if getattr(YOLODataset, '_balance', False):
        return
    orig = YOLODataset.build_transforms

    def build_transforms(self, hyp=None):
        if not self.augment or hasattr(self, 'balance_counts'):
            return orig(self, hyp)
        names = list(self.data['names'].values()); nc = len(names)
        cnt = lambda: np.bincount(np.concatenate([lb['cls'].flatten() for lb in self.labels]).astype(int), minlength=nc)  # noqa: E731
        c0 = cnt(); n0 = len(self.labels)
        donors, cand = build_donors(self, names, seed)
        rep, nx = repeat_tiles(self, names, seed=seed)
        c1 = cnt()
        tf = BalancedPaste(donors, {c: 1 / max(1, c0[c]) for c in donors}, p)
        T = orig(self, hyp)
        # 합성 성공률을 표본으로 재서 기대 인스턴스 수를 센다 (클래스 가중 auto 가 증강 뒤 빈도를 보게)
        st = random.getstate(); random.seed(seed)
        probe = BalancedPaste(donors, {c: 1 / max(1, c0[c]) for c in donors}, 1.0); hit = np.zeros(nc); n = min(600, len(self.labels))
        for i in random.sample(range(len(self.labels)), n):
            lb = self.get_image_and_label(i); k = len(lb['cls']); lb = probe(lb)
            if len(lb['cls']) > k:
                hit[int(lb['cls'][-1, 0])] += 1
        random.setstate(st)
        for k in ('ims', 'im_hw0', 'im_hw'):
            setattr(self, k, [None] * len(self.labels))
        if hasattr(self, 'buffer'):
            self.buffer = []
        self.balance_counts = (c1 + hit / n * p * len(self.labels)).astype(np.float32)
        T.insert(0, tf)
        print(f'[balance] 타일 {n0} → {len(self.labels)} (반복 +{nx}, 배수 ' + ', '.join(f'{names[c]} {v:.2f}' for c, v in rep.items() if v > 1) + ')')
        print('[balance] 재료 ' + ', '.join(f'{names[c]} {len(donors[c])}/{cand[c]}' for c in sorted(donors)) + f' · 합성 확률 {p} × 성공률 {hit.sum() / n:.2f}')
        print('[balance] 인스턴스 ' + ', '.join(f'{names[c]} {c0[c]}→{self.balance_counts[c]:.0f}' for c in range(nc)))
        return T

    YOLODataset.build_transforms = build_transforms
    YOLODataset._balance = True


def _preview():
    import argparse
    import yaml
    from ultralytics.cfg import get_cfg
    from ultralytics.data.dataset import YOLODataset
    ap = argparse.ArgumentParser(); ap.add_argument('data'); ap.add_argument('out'); ap.add_argument('--n', type=int, default=24)
    a = ap.parse_args()
    D = yaml.safe_load(open(a.data)); D['names'] = dict(D['names']) if isinstance(D['names'], dict) else dict(enumerate(D['names'])); D['channels'] = 3
    install_balance(1.0)
    ds = YOLODataset(img_path=os.path.join(D['path'], D['train']), data=D, task='segment', imgsz=640, augment=True,
                     hyp=get_cfg(overrides=dict(mosaic=0.0, copy_paste=0.0)), cache=False)
    tf = ds.transforms.transforms[0]; random.seed(1); C = []; NM = D['names']
    while len(C) < a.n:
        lb = ds.get_image_and_label(random.randrange(len(ds))); k = len(lb['cls']); src = lb['img'].copy(); lb = tf(lb)
        if len(lb['cls']) == k:
            continue
        b = lb['instances'].bboxes[-1]; s = max(90, (b[2:] - b[:2]).max() * 2); c = (b[:2] + b[2:]) / 2
        X, Y = [int(np.clip(v - s / 2, 0, 640 - s)) for v in c]; s = int(s)
        g = lambda z: cv2.resize(z[Y:Y + s, X:X + s], (240, 240))  # noqa: E731
        lo, hi = np.percentile(src[Y:Y + s, X:X + s], [0.5, 99.5]); f = lambda z: np.clip((g(z).astype(float) - lo) / max(8, hi - lo) * 255, 0, 255).astype(np.uint8)  # noqa: E731
        A, B = f(src), f(lb['img']); E = B.copy()
        cv2.polylines(E, [((lb['instances'].segments[-1] - [X, Y]) * 240 / s).astype(np.int32)], True, (0, 255, 0), 1)
        cv2.putText(E, NM[int(lb['cls'][-1, 0])], (4, 232), 0, .5, (0, 255, 0), 1)
        C.append(np.hstack([A, B, E]))
    C += [np.zeros_like(C[0])] * (-len(C) % 3)
    cv2.imwrite(a.out, np.vstack([np.hstack(C[i:i + 3]) for i in range(0, len(C), 3)]))


if __name__ == '__main__':
    _preview()
