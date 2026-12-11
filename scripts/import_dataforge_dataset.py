#!/usr/bin/env python3
"""data-forge 내보내기 폴더(images/<split>/ + labels/<split>/ + items.csv + dataset.yaml)를
preprocess_dataset.py 및 yolo_mask_reviewer 가 읽을 수 있는 평면 검수 데이터셋(images/ labels/ manifest.csv review_state.json dataset.yaml)으로 변환한다.

특징:
  - images/<split>/·labels/<split>/ 구조를 images/·labels/ 평면 구조로 합친다 (이미 평면인 폴더도 지원).
  - 이미지는 기본적으로 하드링크(다른 파일시스템이면 복사, --copy 로 강제 복사)하므로 원본(RAW_DATA)을 건드리지 않고 디스크를 아낀다.
  - dataset.yaml 의 train/val/test 경로를 평면 구조('images')에 맞게 고치고, data-forge 구멍 다리 폴리곤 규약(keep_holes: true)을 유지한다.
  - items.csv(UTF-8 BOM)와 labels 를 읽어 manifest.csv(code=제품코드 object_name, labeler, n_inst, classes 등)와 review_state.json 을 만든다.

사용 예:
  python scripts/import_dataforge_dataset.py \\
      /home/jsh0551/Workspace/1_DXR/.data/SL/RAW_DATA/11월_2주차_-_불량_유형별_20261118 \\
      --out /path/to/converted_ds
  python scripts/preprocess_dataset.py /path/to/converted_ds --out /path/to/converted_ds_pp [--mode gray|3ch]
"""
import argparse
import collections
import csv
import json
import os
import shutil
import sys

import cv2
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from mask_reviewer.dataset import code_from_stem  # noqa: E402

IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp')


def place_image(src, dst, copy=False):
    if os.path.exists(dst):
        return
    if copy:
        shutil.copy2(src, dst)
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def load_names(src, names_override=None):
    if names_override:
        with open(names_override, encoding='utf-8') as f:
            y = yaml.safe_load(f) or {}
        raw = y.get('classes') or y.get('names') or {}
    else:
        yp = os.path.join(src, 'dataset.yaml')
        raw = {}
        if os.path.exists(yp):
            with open(yp, encoding='utf-8') as f:
                y = yaml.safe_load(f) or {}
            raw = y.get('names') or {}
        if not raw:
            mp = os.path.join(src, 'manifest.json')
            if os.path.exists(mp):
                with open(mp, encoding='utf-8') as f:
                    m = json.load(f) or {}
                raw = {int(c['index']): str(c['name']) for c in (m.get('classes') or [])}
    if isinstance(raw, list):
        raw = dict(enumerate(raw))
    return {int(k): str(v) for k, v in raw.items()}


def load_items_csv(src):
    p = os.path.join(src, 'items.csv')
    by_split, by_stem = {}, {}
    if not os.path.exists(p):
        return by_split, by_stem
    with open(p, newline='', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            src_id = (r.get('src_id') or '').strip()
            res_id = (r.get('result_id') or '').strip()
            if not (src_id and res_id):
                continue
            stem = f'{src_id}_{res_id}'
            sp = (r.get('split') or '').strip()
            if sp:
                by_split[(sp, stem)] = r
            by_stem.setdefault(stem, r)
    return by_split, by_stem


def iter_split_entries(src, splits_filter=None):
    """SRC 아래 (split, img_dir, lbl_dir) 목록을 반환한다. 평면 구조면 split=''."""
    img_root = os.path.join(src, 'images')
    lbl_root = os.path.join(src, 'labels')
    if not os.path.isdir(img_root):
        raise FileNotFoundError(f'images/ 폴더가 없습니다: {src}')

    flat_imgs = [f for f in os.listdir(img_root) if f.lower().endswith(IMG_EXTS)]
    if flat_imgs:
        if splits_filter and '' not in splits_filter:
            return []
        return [('', img_root, lbl_root)]

    subdirs = [d for d in sorted(os.listdir(img_root)) if os.path.isdir(os.path.join(img_root, d))]
    order = {'train': 0, 'val': 1, 'test': 2}
    subdirs.sort(key=lambda d: (order.get(d, 99), d))
    out = []
    for sp in subdirs:
        if splits_filter and sp not in splits_filter:
            continue
        idir = os.path.join(img_root, sp)
        ldir = os.path.join(lbl_root, sp) if os.path.isdir(os.path.join(lbl_root, sp)) else lbl_root
        out.append((sp, idir, ldir))
    return out


def parse_and_copy_label(src_lbl, dst_lbl):
    """YOLO-seg 라벨(.txt)을 읽어 유효 폴리곤 줄만 정리해 쓰고 (n_inst, sorted_cls_ids, n_dropped_nonpoly)를 반환한다."""
    if not src_lbl or not os.path.exists(src_lbl):
        open(dst_lbl, 'w', encoding='utf-8').close()
        return 0, [], 0
    lines, classes, dropped = [], set(), 0
    with open(src_lbl, encoding='utf-8') as f:
        for raw in f:
            v = raw.split()
            if not v:
                continue
            if len(v) < 7:
                dropped += 1
                continue
            try:
                cls_id = int(float(v[0]))
            except ValueError:
                dropped += 1
                continue
            lines.append(f'{cls_id} ' + ' '.join(v[1:]))
            classes.add(cls_id)
    with open(dst_lbl, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + ('\n' if lines else ''))
    return len(lines), sorted(classes), dropped


def code_for_item(stem, item, cls_ids, names, mode):
    if mode == 'empty':
        return ''
    if mode == 'class':
        return '+'.join(names.get(c, str(c)) for c in cls_ids) if cls_ids else 'no_defect'
    return (item.get('object_name') or '').strip() or code_from_stem(stem)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src', nargs='+', help='data-forge 내보내기 폴더 (1개 이상)')
    ap.add_argument('--out', required=True, help='변환된 평면 데이터셋 출력 폴더')
    ap.add_argument('--splits', nargs='*', default=None, help='가져올 split 필터 (예: train val test; 기본 전체)')
    ap.add_argument('--names', default='', help='클래스 names 를 덮어쓸 yaml (기본 SRC/dataset.yaml 또는 manifest.json)')
    ap.add_argument('--code-mode', choices=['object_name', 'class', 'empty'], default='object_name',
                    help='manifest code 열 채우기: object_name(제품코드, 기본) / class(결함명+조합) / empty')
    ap.add_argument('--map-state', choices=['from_items', 'pending'], default='from_items',
                    help='items.csv state 매핑: from_items(done→ok, 나머지→pending, 기본) / pending(전부 pending)')
    ap.add_argument('--prefix', action='store_true', help='stem 앞에 <폴더명>__ 접두사 부여 (여러 폴더 병합 시 충돌 방지)')
    ap.add_argument('--copy', action='store_true', help='이미지 하드링크 대신 복사')
    a = ap.parse_args()

    out = os.path.abspath(os.path.expanduser(a.out))
    out_img_dir = os.path.join(out, 'images')
    out_lbl_dir = os.path.join(out, 'labels')
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    srcs = [os.path.abspath(os.path.expanduser(s)) for s in a.src]
    splits_filter = set(a.splits) if a.splits else None

    names = None
    rows, state = [], {}
    seen = {}
    missing_lbl = 0
    dropped_nonpoly = 0
    status_cnt = collections.Counter()
    split_cnt = collections.Counter()

    for src in srcs:
        tag = os.path.basename(os.path.normpath(src))
        src_names = load_names(src, a.names or None)
        if names is None:
            names = src_names
        elif src_names and src_names != names:
            sys.exit(f'클래스 names 불일치: {src} ({src_names}) != 이전 ({names})')

        by_split, by_stem = load_items_csv(src)
        entries = iter_split_entries(src, splits_filter)
        if not entries:
            print(f'[warn] 대상 이미지 없음, 건너뜀: {src}')
            continue

        for sp, idir, ldir in entries:
            img_files = sorted(f for f in os.listdir(idir) if f.lower().endswith(IMG_EXTS))
            source = f'{tag}/{sp}' if sp else tag
            for fn in img_files:
                orig_stem, ext = os.path.splitext(fn)
                stem = f'{tag}__{orig_stem}' if a.prefix else orig_stem
                if stem in seen:
                    sys.exit(f'stem 중복: {stem} ({seen[stem]} vs {src}/{sp}) — --prefix 옵션을 사용하세요.')
                seen[stem] = f'{src}/{sp}' if sp else src

                src_img = os.path.join(idir, fn)
                dst_img = os.path.join(out_img_dir, stem + ext.lower())
                place_image(src_img, dst_img, copy=a.copy)

                src_lbl = os.path.join(ldir, orig_stem + '.txt') if os.path.isdir(ldir) else ''
                if not src_lbl or not os.path.exists(src_lbl):
                    missing_lbl += 1
                dst_lbl = os.path.join(out_lbl_dir, stem + '.txt')
                n_inst, cls_ids, n_drop = parse_and_copy_label(src_lbl, dst_lbl)
                dropped_nonpoly += n_drop

                item = by_split.get((sp, orig_stem)) or by_stem.get(orig_stem) or {}
                w = (item.get('width') or '').strip()
                h = (item.get('height') or '').strip()
                if not (w and h):
                    im = cv2.imread(src_img, cv2.IMREAD_UNCHANGED)
                    if im is None:
                        sys.exit(f'이미지를 읽을 수 없습니다: {src_img}')
                    h, w = im.shape[:2]

                df_state = (item.get('state') or '').strip()
                if a.map_state == 'from_items' and df_state == 'done':
                    rv_status = 'ok'
                else:
                    rv_status = 'pending'

                code = code_for_item(orig_stem, item, cls_ids, names or {}, a.code_mode)
                cls_str = ';'.join((names or {}).get(c, str(c)) for c in cls_ids)
                sp_val = sp or (item.get('split') or '').strip()

                rows.append({
                    'stem': stem,
                    'source': source,
                    'split': sp_val,
                    'code': code,
                    'labeler': (item.get('reviewed_by') or '').strip(),
                    'status': rv_status,
                    'n_inst': n_inst,
                    'classes': cls_str,
                    'width': int(w),
                    'height': int(h),
                    'df_state': df_state,
                    'verdict': (item.get('verdict') or '').strip(),
                    'object_name': (item.get('object_name') or '').strip(),
                    'object_id': (item.get('object_id') or '').strip(),
                    'device_id': (item.get('device_id') or '').strip(),
                    'captured_at': (item.get('captured_at') or '').strip(),
                })
                state[stem] = {'status': rv_status, 'source': source}
                status_cnt[rv_status] += 1
                split_cnt[sp_val or '(flat)'] += 1

    if not rows:
        sys.exit('변환할 이미지가 0장입니다.')

    fields = [
        'stem', 'source', 'split', 'code', 'labeler', 'status', 'n_inst', 'classes',
        'width', 'height', 'df_state', 'verdict', 'object_name', 'object_id', 'device_id', 'captured_at',
    ]
    with open(os.path.join(out, 'manifest.csv'), 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)

    with open(os.path.join(out, 'review_state.json'), 'w', encoding='utf-8') as f:
        json.dump(state, f, ensure_ascii=False, indent=1, sort_keys=True)

    y = {
        'path': out,
        'train': 'images',
        'val': 'images',
        'test': 'images',
        'names': {int(k): names[k] for k in sorted(names)} if names else {},
        'keep_holes': True,
        'converted_from': srcs[0] if len(srcs) == 1 else srcs,
    }
    with open(os.path.join(out, 'dataset.yaml'), 'w', encoding='utf-8') as f:
        f.write('# import_dataforge_dataset.py: data-forge 내보내기 → 평면 검수/전처리용 데이터셋\n')
        yaml.safe_dump(y, f, allow_unicode=True, sort_keys=False)

    per_cls = collections.Counter()
    empty_lbl = 0
    for r in rows:
        if r['n_inst'] == 0:
            empty_lbl += 1
        for c in filter(None, r['classes'].split(';')):
            per_cls[c] += 1

    print(f'{out}: {len(rows)} 장 변환 (인스턴스 없음 {empty_lbl}, 라벨파일 없음 {missing_lbl}, 비폴리곤 줄 무시 {dropped_nonpoly})')
    print(f'  split: {dict(split_cnt)}, status: {dict(status_cnt)}, 인스턴스 합계: {sum(r["n_inst"] for r in rows)}')
    print(f'  클래스별 프레임 수: {dict(sorted(per_cls.items()))}')
    print(f'다음 단계 (전처리): python scripts/preprocess_dataset.py {out} --out {out}_pp --mode gray')


if __name__ == '__main__':
    main()
