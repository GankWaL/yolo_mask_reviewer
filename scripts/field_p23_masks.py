#!/usr/bin/env python3
"""현장 검출 분석 자료(index.csv)의 P 세트(p23 시기 로봇) 프레임에 p23 을 현장 경로대로 다시 돌려 raw 검출별 마스크를 저장한다.

P 세트는 DB 에 마스크(mask_rle)가 없어 검수용 처음 라벨의 모양을 여기서 얻는다 (make_field_review_windows.py --p-masks 의 입력).
경로는 현장 재현 도구(pp_nas/tools/nas_pipeline.py → pp/harness → wf/v_infer/vsim.py, rov 64cfc1eb)를 그대로 쓴다:
  패턴 창(캐시 wins.jsonl) → 창 0.714 배 → p23 best.pt(one2one, 전처리 층 rot_scale 4, FP32) → rov decode(score > --raw-conf, merge 전).
vsim.decode 에 상자 로컬 마스크(sigmoid > 0.5, 원본 해상도) 반환만 더한다 (pp_nas/recalc_1202/infer_masks.py 와 같은 방식).
창 캐시에 없는 프레임은 건너뛰고 목록만 출력한다 (ensure_masks 를 부르지 않아 pp_nas 캐시에 쓰지 않는다).

출력 jsonl (프레임 한 줄): {result_id, n_win, raw: [{cls, score, box: [x, y, w, h] 프레임 px, area, win, mb}]}
  mb = base64(np.packbits(마스크.ravel())), 마스크 크기는 상자 (h, w). 이미 출력에 있는 프레임은 건너뛴다 (이어 돌리기).

lim.sh -m 8 -g 1 -n nd_p23_masks -- python scripts/field_p23_masks.py --index AN/index.csv --tools W/pp_nas/tools --out OUT.jsonl
"""
import argparse
import base64
import csv
import inspect
import json
import os
import sys
import time

import cv2
import numpy as np


def enc(m):
    return base64.b64encode(np.packbits(m.astype(np.uint8).ravel()).tobytes()).decode()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--index', required=True, help='overdetect_after_filter_*/index.csv')
    ap.add_argument('--tools', required=True, help='nas_pipeline.py 가 있는 폴더 (pp_nas/tools)')
    ap.add_argument('--out', required=True, help='출력 jsonl')
    ap.add_argument('--sets', default='P', help='돌릴 세트 (쉼표, 기본 P)')
    ap.add_argument('--pt', default='', help='가중치 (기본 harness A_PT = p23 best.pt)')
    ap.add_argument('--raw-conf', type=float, default=0.1)
    ap.add_argument('--rot-scale', type=int, default=4, help='0번 층 rot_scale (현장 ONNX = 4)')
    ap.add_argument('--include-exclude', action='store_true', help='verdict exclude 만 있는 프레임도 돌린다')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    sys.path.insert(0, os.path.abspath(a.tools))
    import nas_pipeline as NP  # noqa: E402
    H, V = NP.H, NP.V
    # vsim.decode 에 마스크 반환만 더한 사본 (나머지 식은 같다)
    src = inspect.getsource(V.decode)
    old = "out.append({'cls': c[1], 'score': round(c[2], 5), 'box': [x0, y0, bw, bh], 'area': area})"
    assert old in src, 'vsim.decode 가 바뀌었다 — 치환 대상 줄이 없음'
    src = src.replace(old, "out.append({'cls': c[1], 'score': round(c[2], 5), 'box': [x0, y0, bw, bh], 'area': area, 'mb': (rp > SEG_TH)})")
    exec(compile(src, 'decode_mask', 'exec'), V.__dict__)

    sets = set(a.sets.split(','))
    frames = {}
    for r in csv.DictReader(open(a.index, newline='')):
        if r['set'] not in sets:
            continue
        if r['verdict'] == 'exclude' and not a.include_exclude:
            continue
        frames.setdefault(r['result_id'], r['frame_path'])
    done = set()
    if os.path.exists(a.out):
        for ln in open(a.out):
            try:
                done.add(json.loads(ln)['result_id'])
            except (ValueError, KeyError):
                pass
    wc = NP._wins_cache()
    todo = [(rid, p) for rid, p in sorted(frames.items()) if rid not in done]
    miss = [rid for rid, _ in todo if rid not in wc]
    todo = [(rid, p) for rid, p in todo if rid in wc]
    if a.limit:
        todo = todo[:a.limit]
    print(f'프레임 {len(frames)} (이미 있음 {len(done)}, 창 캐시 없음 {len(miss)}) → 이번 {len(todo)}', flush=True)
    if miss:
        print('창 캐시 없음:', ' '.join(miss), flush=True)
    pt = a.pt or H.A_PT
    m = H.load_model(pt)
    be = H._Backend(m, False)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    t0 = time.time()
    n_det = 0
    with H._RotScale(m, a.rot_scale), open(a.out, 'a') as fo:
        for k, (rid, path) in enumerate(todo):
            wins = wc[rid]['wins']
            raw = []
            if wins:
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    print('프레임 읽기 실패', rid, path, flush=True)
                    continue
                raw, _ = V.run_frame(img, wins, be, H.SCALE, a.raw_conf)
                for d in raw:
                    d['mb'] = enc(d['mb'])
                    d['cls'] = int(d['cls'])
            n_det += len(raw)
            fo.write(json.dumps({'result_id': rid, 'n_win': len(wins), 'raw': raw}) + '\n')
            fo.flush()
            if (k + 1) % 100 == 0:
                print(f'  {k + 1}/{len(todo)} {time.time() - t0:.0f}s', flush=True)
    print(f'완료: 프레임 {len(todo)}, raw 검출 {n_det}, {time.time() - t0:.0f}s, pt={pt}', flush=True)


if __name__ == '__main__':
    main()
