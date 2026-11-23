#!/usr/bin/env python3
"""rov vision_tasker 인식기 기록(build/record/recognizer 의 rgb/·meta/)을 제품코드 클래스 검수 데이터셋으로 만든다.

  conda activate yolo_mask_reviewer
  CUDA_DEVICE_ORDER=PCI_BUS_ID python scripts/import_rov_record.py RECORD_DIR --out OUT [--hub-log HUB.log] [--append]

  RECORD_DIR  rov 기록 사본: rgb/<stem>.png (원본 프레임), meta/<stem>.yaml (state, detection, classification)
  --out       검수 데이터셋: images/, labels/, manifest.csv, dataset.yaml, review_state.json (전부 보류)
  --roi       런타임 segment_yolo.yaml 의 crop_rect 와 같은 창 x y w h (기본 = 사무실 .201 의 668 245 576 577)
  --hub-log   hub 도커 로그. 피킹 실패(status=FAILED)·yaw 범위 밖으로 건너뛴 물체를 manifest 의 rov_category 에 표시한다
  --append    OUT 에 이미 있는 stem 은 건너뛰고 새 기록만 더한다 (같은 PC 에서 계속 모을 때)

라벨 만드는 법:
  - 마스크 = --seg-model(대분류 5클래스, 기본 yolo26s_best_20261016_aug) 검출. none 검출은 none 클래스.
  - 제품 인스턴스의 코드: 크롭 중심에 가장 가까운 제품 = 프레임 코드. 프레임 코드는 rov 분류 결과(state 0 이고 325 목록에
    있는 코드)를 쓰고, 없으면(인식 실패 프레임) --code-model(기본 retrain/autolabel_current.pt) 이 그 인스턴스에 낸 코드를 쓴다.
    실패 프레임의 코드 추정 순서: rov 분류기 1순위(meta raw_class_name, 아래 후보 안) > --code-model > rov 1순위(후보 밖) > 가장 흔한 rov 코드.
    --code-model 추정은 이 기록에서 rov 가 낸 코드(state 0) 안에서만 고른다 (그 PC 에 실제로 흐르는 제품. 09-22 오토라벨 모델은
    사무실 조명에서 엉뚱한 코드를 자주 낸다). 겹치는 검출이 없으면 가장 흔한 rov 코드를 넣고 code_src=fallback 으로 표시한다.
    다른 제품 인스턴스는 --code-model 코드 > 프레임 코드 순. 실패 프레임의 코드는 검수자가 `제품코드 변경…` → `클래스 → 제품코드` 로 확정한다.
  - 파일명 = <rov stem>[_<rov 코드>] — rov 가 코드를 낸 프레임만 코드를 붙인다 (실패 프레임은 manifest code 가 모델 추정값).
  - 이미지는 원본에서 잘라 새로 쓴다 (하드링크 아님).
"""
import argparse
import csv
import os
import re
import sys

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from mask_reviewer.maskops import mask_to_yolo_line  # noqa: E402
from build_record_yolo import rle_decode  # noqa: E402

DATA = os.path.expanduser('~/jhw/data/SL')
DEFAULT_SEG = os.path.expanduser('~/jhw/SL_Inspection_Automation/models/yolo26s_best_20261016_aug.pt')
DEFAULT_CODE = os.path.join(DATA, 'retrain/autolabel_current.pt')
DEFAULT_CODES_YAML = os.path.join(DATA, 'yolo26_dataset/codes_20260921/codes_none_20260929.yaml')
DROPPED = ['14K051000NT9', '14K052000NT9', '14L011000NT9', '14L012000NT9']
STATE_CATEGORY = {'0': 'ok', '211120': 'rec_novel', '211121': 'rec_ambiguous', '219022': 'rec_no_pose',
                  '219023': 'rec_signature_mismatch'}
FIELDS = ['stem', 'source', 'code', 'code_src', 'rov_code', 'rov_state', 'rov_category', 'rov_det_class', 'rov_det_score',
          'rov_novelty', 'obj_id', 'n_inst', 'n_none', 'roi', 'label_src', 'date']


def hub_failures(path):
    if not path:
        return {}
    text = open(path, encoding='utf-8', errors='replace').read()
    out = {}
    for i in re.findall(r'Skip task dispatch: object_id=(\d+)', text):
        out[i] = 'hub_yaw_skip'
    for i in re.findall(r'Done task_type=pick frame_count=\d+ object_id=(\d+) status=FAILED', text):
        out[i] = 'hub_pick_failed'
    return out


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return np.logical_and(a, b).sum() / u if u else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('record')
    ap.add_argument('--out', required=True)
    ap.add_argument('--roi', type=int, nargs=4, default=[668, 245, 576, 577], metavar=('X', 'Y', 'W', 'H'))
    ap.add_argument('--hub-log', default='')
    ap.add_argument('--seg-model', default=DEFAULT_SEG)
    ap.add_argument('--seg-imgsz', type=int, default=1024)
    ap.add_argument('--code-model', default=DEFAULT_CODE)
    ap.add_argument('--codes-yaml', default=DEFAULT_CODES_YAML)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--device', default='0')
    ap.add_argument('--append', action='store_true')
    a = ap.parse_args()

    from ultralytics import YOLO
    names = {int(k): str(v) for k, v in yaml.safe_load(open(a.codes_yaml))['names'].items()}
    name_id = {v: k for k, v in names.items()}
    out = os.path.abspath(a.out)
    os.makedirs(os.path.join(out, 'images'), exist_ok=True)
    os.makedirs(os.path.join(out, 'labels'), exist_ok=True)
    man_path = os.path.join(out, 'manifest.csv')
    rows = list(csv.DictReader(open(man_path))) if a.append and os.path.exists(man_path) else []
    done = {r['stem'][:25] for r in rows}   # rov stem = YYYYMMDD_HHMMSS_<ns 9자리>, 뒤에 _<코드> 가 붙을 수 있다
    if os.path.exists(man_path) and not a.append:
        sys.exit(f'{out} 에 이미 manifest.csv 가 있다 — 이어서 더하려면 --append')

    hubf = hub_failures(a.hub_log)
    seg = YOLO(a.seg_model)
    code_model = YOLO(a.code_model)
    seg_names = {int(k): str(v) for k, v in seg.names.items()}
    code_names = {int(k): str(v) for k, v in code_model.names.items()}
    x0, y0, cw, ch = a.roi
    roi_s = f'{x0},{y0},{cw},{ch}'
    src_name = os.path.basename(os.path.abspath(a.record).rstrip('/'))

    metas = sorted(f[:-5] for f in os.listdir(os.path.join(a.record, 'meta')) if f.endswith('.yaml'))
    rov_codes = {}
    for rs in metas:
        m = yaml.safe_load(open(os.path.join(a.record, 'meta', rs + '.yaml')))
        c = re.sub(r'_\d+$', '', str((m.get('classification') or {}).get('class_name') or ''))
        if str(m.get('state', '')) == '0' and c in name_id:
            rov_codes[c] = rov_codes.get(c, 0) + 1
    candidates = set(rov_codes)
    common = max(rov_codes, key=rov_codes.get) if rov_codes else ''
    print('rov 코드 후보:', dict(sorted(rov_codes.items(), key=lambda kv: -kv[1])))
    n_new = 0
    for rs in metas:
        if rs in done:
            continue
        img_p = os.path.join(a.record, 'rgb', rs + '.png')
        if not os.path.exists(img_p):
            print('이미지 없음:', rs)
            continue
        m = yaml.safe_load(open(os.path.join(a.record, 'meta', rs + '.yaml')))
        state = str(m.get('state', ''))
        det = m.get('detection') or {}
        cls = m.get('classification') or {}
        rov_code = re.sub(r'_\d+$', '', str(cls.get('class_name') or ''))
        rov_code = rov_code if re.fullmatch(r'\d{2}[A-Z]\d{6}[A-Z]{2}\d', rov_code) else ''
        cat = STATE_CATEGORY.get(state, f'rec_state_{state}')
        if cat == 'ok' and str(m.get('obj_id')) in hubf:
            cat = hubf[str(m.get('obj_id'))]

        crop = cv2.imread(img_p)[y0:y0 + ch, x0:x0 + cw]
        h, w = crop.shape[:2]
        r = seg.predict(crop, imgsz=a.seg_imgsz, conf=a.conf, retina_masks=True, device=a.device, verbose=False)[0]
        insts = []
        if r.masks is not None:
            for mk, c in zip(r.masks.data.cpu().numpy() > 0.5, r.boxes.cls.cpu().numpy().astype(int)):
                insts.append({'mask': mk, 'none': seg_names[c] == 'none'})
        rc = code_model.predict(crop, imgsz=640, conf=0.1, retina_masks=True, device=a.device, verbose=False)[0]
        cdets = []
        if rc.masks is not None:
            for mk, c, s in zip(rc.masks.data.cpu().numpy() > 0.5, rc.boxes.cls.cpu().numpy().astype(int),
                                rc.boxes.conf.cpu().numpy()):
                if code_names[c] in candidates:
                    cdets.append((mk, code_names[c], float(s)))

        def model_code(mk):
            # 마스크가 충분히 겹치는(IoU 0.3 이상) 후보 코드 검출 중 점수가 가장 높은 것
            best = max(((d[2], d[1]) for d in cdets if iou(mk, d[0]) >= 0.3), default=(0, ''))
            return best[1]

        prods = [i for i in insts if not i['none']]
        main_i = None
        if prods:
            cy, cx = h / 2, w / 2
            def dist(i):
                ys, xs = np.nonzero(i['mask'])
                return (ys.mean() - cy) ** 2 + (xs.mean() - cx) ** 2 if len(ys) else 1e18
            main_i = min(prods, key=dist)
        frame_code, code_src = '', ''
        if rov_code in name_id and state == '0':
            frame_code, code_src = rov_code, 'rov'
        elif main_i is not None:
            # 실패 프레임: rov 분류기 1순위(raw, 사무실 후보 안) > 코드 모델(후보 안) > rov 1순위(그 밖) > 가장 흔한 rov 코드
            raw = re.sub(r'_\d+$', '', str(cls.get('raw_class_name') or ''))
            mc = model_code(main_i['mask'])
            if raw in candidates:
                frame_code, code_src = raw, 'rov_raw'
            elif mc:
                frame_code, code_src = mc, 'model'
            elif raw in name_id and raw != 'none':
                frame_code, code_src = raw, 'rov_raw'
            else:
                frame_code, code_src = common, 'fallback'
        lines, n_none = [], 0
        for i in insts:
            if i['none']:
                name = 'none'
                n_none += 1
            elif i is main_i:
                name = frame_code or model_code(i['mask'])
            else:
                name = model_code(i['mask']) or frame_code
            name = name or common
            ln = mask_to_yolo_line(name_id[name], i['mask'].astype(np.uint8), w, h, keep_holes=True)
            if ln:
                lines.append(ln)
        stem = rs + (f'_{rov_code}' if rov_code else '')
        tmp = os.path.join(out, 'images', '.' + stem + '.png')
        cv2.imwrite(tmp, crop)
        os.replace(tmp, os.path.join(out, 'images', stem + '.png'))
        with open(os.path.join(out, 'labels', stem + '.txt'), 'w') as f:
            f.write(''.join(ln if ln.endswith('\n') else ln + '\n' for ln in lines))
        rows.append({'stem': stem, 'source': src_name, 'code': frame_code, 'code_src': code_src, 'rov_code': rov_code,
                     'rov_state': state, 'rov_category': cat, 'rov_det_class': det.get('class_id', ''),
                     'rov_det_score': round(float(det.get('score', 0) or 0), 3),
                     'rov_novelty': round(float(cls.get('novelty', 0) or 0), 3), 'obj_id': m.get('obj_id', ''),
                     'n_inst': len(lines), 'n_none': n_none, 'roi': roi_s, 'label_src': os.path.basename(a.seg_model),
                     'date': rs[:8]})
        n_new += 1

    with open(man_path + '.tmp', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
        wr.writeheader()
        wr.writerows(rows)
    os.replace(man_path + '.tmp', man_path)

    ypath = os.path.join(out, 'dataset.yaml')
    if not os.path.exists(ypath):
        with open(ypath, 'w') as f:
            f.write(f'# rov 인식기 기록({src_name}) → 제품코드 325 클래스 검수 데이터셋 (scripts/import_rov_record.py, ROI {roi_s})\n')
            yaml.safe_dump({'path': out, 'train': 'images', 'val': 'images', 'keep_holes': True,
                            'class_scheme': 'product_code_12', 'dropped_names': DROPPED, 'names': names},
                           f, allow_unicode=True, sort_keys=False)

    import json
    spath = os.path.join(out, 'review_state.json')
    st = json.load(open(spath)) if os.path.exists(spath) else {}
    for r in rows:
        if r['stem'] not in st:
            e = {'status': 'pending', 'source': r['source']}
            notes = [f"rov {r['rov_category']}"] if r['rov_category'] != 'ok' else []
            if r['code_src'] in ('rov_raw', 'model', 'fallback'):
                notes.append(f"코드 추정({r['code_src']}) — 확인 필요")
            if notes:
                e['note'] = ', '.join(notes)
            st[r['stem']] = e
    with open(spath + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    os.replace(spath + '.tmp', spath)
    print(f'새 프레임 {n_new}장, 전체 {len(rows)}장 → {out}')


if __name__ == '__main__':
    main()
