"""실행 진입점.

  python -m mask_reviewer [DATASET_DIR]                       GUI
  python -m mask_reviewer export DATASET_DIR OUT_DIR [옵션]   GUI 없이 내보내기
  python -m mask_reviewer stats DATASET_DIR                   검수 현황 출력
  python -m mask_reviewer propagate DATASET_DIR [옵션]        대표 → 보류 이미지 SAM2 전파 (GUI 없이)
  python -m mask_reviewer propagate-holes DATASET_DIR [옵션]  대표의 관통 구멍만 보류 이미지에 옮김 (정합 + SAM2 다듬기, GUI 없이)
  python -m mask_reviewer rescore DATASET_DIR                 기존 자동 라벨의 원본 대비 변화량(diff) 소급 계산
  python -m mask_reviewer import SRC_DIR OUT_DIR [옵션]       이미지가 든 아무 폴더 → 검수 데이터셋 (folder_import.py)
  python -m mask_reviewer upload SRC_DIR --server URL [옵션]  폴더를 검수 웹 서버로 올리기 (server_upload.py)
"""
import argparse
import os
import faulthandler
import signal
import sys
import time

# 멈춤 진단용: `kill -USR1 <pid>` 로 모든 스레드의 파이썬 스택을 stderr 에 찍는다 (sudo·py-spy 불필요)
if hasattr(signal, 'SIGUSR1'):
    faulthandler.register(signal.SIGUSR1, all_threads=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == 'import':
        return _import(argv[1:])
    if argv and argv[0] == 'upload':
        return _upload(argv[1:])
    if argv and argv[0] in ('export', 'stats', 'propagate', 'propagate-holes', 'rescore'):
        return _cli(argv)
    ap = argparse.ArgumentParser(description='YOLO-seg 마스크 검수 GUI')
    ap.add_argument('dataset', nargs='?', help='images/ labels/ 가 있는 데이터셋 폴더')
    a = ap.parse_args(argv)
    from PyQt5.QtWidgets import QApplication
    from .app import MainWindow
    app = QApplication(sys.argv)
    win = MainWindow(a.dataset)
    win.show()
    return app.exec_()


def _upload(argv):
    from . import server_upload as su
    ap = argparse.ArgumentParser(prog='python -m mask_reviewer upload',
                                 description='폴더를 검수 웹 서버로 올린다 (링크도 실제 파일로). 끊기면 다시 하면 이어 올린다.')
    ap.add_argument('src', help='올릴 폴더 (데이터셋 또는 이미지 폴더)')
    ap.add_argument('--server', required=True, help='검수 웹 주소 (예: http://서버:8785)')
    ap.add_argument('--name', help='서버에 둘 폴더 이름 (기본: SRC 폴더 이름)')
    ap.add_argument('--user', default=os.environ.get('USER', ''), help='작업자 이름 (기본: 로그인 이름)')
    ap.add_argument('--no-review', action='store_true', help='검수 결과(labels_reviewed·labels_auto·review_state.json)는 빼고 보냄')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--cancel', action='store_true', help='끝내지 않은 같은 이름의 올리기를 서버에서 지움')
    a = ap.parse_args(argv)
    src = os.path.abspath(a.src)
    name = a.name or os.path.basename(src.rstrip('/'))
    try:
        if a.cancel:
            su.cancel(a.server, name, a.user)
            print(f'지웠습니다: {name}')
            return 0
        info = su.server_info(a.server, a.user)
        if not os.path.isdir(src):
            ap.error(f'폴더가 없습니다: {src}')
        files, broken = su.collect(src, include_review=not a.no_review)
        if not files:
            ap.error(f'보낼 파일이 없습니다: {src}')
        total = sum(s for _, _, s in files)
        print(f'{len(files)}개 파일 · {total / 1e9:.2f}GB → {info["base"]}/{name}')
        if broken:
            print(f'주의: 가리키는 파일이 없는 링크 {len(broken)}개는 빼고 보냅니다 (예: {broken[0]})')
        t0, b0 = time.time(), [None]

        def prog(b, tb, n, tn, rel):
            if b0[0] is None:
                b0[0] = b                        # 이어 올릴 때 이미 받은 만큼은 속도에서 뺀다
            sp = (b - b0[0]) / max(time.time() - t0, 1e-3) / 1e6
            print(f'\r{n}/{tn} · {b / 1e9:.2f}/{tb / 1e9:.2f}GB · {sp:.1f}MB/s   ', end='', flush=True)

        r = su.upload(a.server, name, a.user, files, workers=a.workers, progress=prog)
    except su.UploadError as e:
        print()
        ap.error(str(e))
    except KeyboardInterrupt:
        print('\n멈췄습니다 — 같은 명령을 다시 하면 이어 올립니다')
        return 130
    print(f"\n→ 서버 {r['path']}: 파일 {r['n_files']}개 (이미지 {r['n_images']})"
          + (f" · 이미 있던 {r['skipped']}개 건너뜀" if r.get('skipped') else '')
          + (' · 데이터셋 형식 — 웹에서 바로 프로젝트를 만들 수 있습니다' if r['is_dataset']
             else ' · 웹의 "이미지 폴더 가져오기" 로 변환하세요'))
    return 0


def _import(argv):
    from . import folder_import as fi
    ap = argparse.ArgumentParser(prog='mask_reviewer import', description=fi.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src', help='이미지가 든 폴더 (하위 폴더 포함)')
    ap.add_argument('out', help='만들 데이터셋 폴더 (없거나 비어 있어야 함)')
    ap.add_argument('--no-recursive', action='store_true', help='하위 폴더는 보지 않음')
    ap.add_argument('--mode', choices=fi.LINK_MODES, default='symlink', help='이미지 넣는 방식 (기본 심볼릭 링크)')
    ap.add_argument('--no-labels', action='store_true', help='라벨(YOLO txt·마스크 PNG)을 찾지 않음')
    ap.add_argument('--labels-dir', help='라벨 폴더를 따로 지정 (같은 상대 경로 → 같은 파일 이름 순으로 짝지음, .txt·마스크 .png)')
    ap.add_argument('--names-from', help='클래스 이름을 가져올 dataset.yaml / defect.yaml / classes.txt / 데이터셋 폴더')
    ap.add_argument('--code', choices=fi.CODE_FROM, default='stem', help='제품코드: 파일명에서 / 상위 폴더 이름 / 없음')
    ap.add_argument('--no-holes', action='store_true', help='keep_holes: false')
    a = ap.parse_args(argv)
    names = None
    if a.names_from:
        p = a.names_from
        if os.path.isdir(p):
            p = os.path.join(p, 'dataset.yaml')
        names = fi.read_names_file(p)
        if not names:
            ap.error(f'클래스 이름을 읽지 못함: {p}')
    if not os.path.isdir(a.src):
        ap.error(f'폴더가 없습니다: {a.src}')
    info = fi.inspect(a.src, not a.no_recursive, labels_dir=a.labels_dir)
    if info['labels_dir']:
        L = info['labels_dir']
        print(f"라벨 폴더 {L['dir']}: 파일 {L['n_files']} · 짝 {L['n_matched']} · 라벨 없는 이미지 {L['n_images_without']} · 이미지 없는 라벨 {L['n_labels_without']}")
    if not info['n_images']:
        ap.error(f'이미지가 없습니다: {a.src}' + ('' if not a.no_recursive else ' (하위 폴더를 보려면 --no-recursive 를 빼세요)'))
    print(f"{info['n_images']}장 (폴더 {info['n_folders']}개) · 라벨 약 {info['n_labels_est']} · 마스크 약 {info['n_masks_est']}"
          f" · 파일명 제품코드 {info['n_code_from_stem']}" + (' · 이름이 겹쳐 하위 폴더 경로를 붙임' if info['prefixed'] else ''))
    if info['n_broken']:
        b = info['broken_example']
        print(f"주의: 원본 파일이 없는 깨진 링크 {'약 ' if info['broken_sampled'] else ''}{info['n_broken']}장 (예: {b['image']} → {b['target']})")
    try:
        r = fi.convert(a.src, a.out, recursive=not a.no_recursive, link_mode=a.mode, labels='none' if a.no_labels else 'auto',
                       names=names, code_from=a.code, keep_holes=not a.no_holes, labels_dir=a.labels_dir,
                       progress=lambda i, n: print(f'\r{i + 1}/{n}', end='', flush=True))
    except (FileNotFoundError, FileExistsError) as e:
        ap.error(str(e))
    print(f"\n→ {r['out']}: {r['n_images']}장 · YOLO 라벨 {r['n_yolo']} (상자 {r['n_boxes']}) · 마스크 {r['n_mask']} · 라벨 없음 {r['n_none']}"
          f" · 인스턴스 {r['n_instances']} · 클래스 {len(r['names'])}")
    return 0


def _cli(argv):
    from .dataset import Dataset, STATUSES, STATUS_LABEL
    ap = argparse.ArgumentParser(prog='mask_reviewer')
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('export', help='검수 결과를 YOLO 학습 폴더로 내보내기')
    e.add_argument('dataset')
    e.add_argument('out')
    e.add_argument('--status', default='ok', help='포함할 상태, 쉼표 구분 (ok,pending,reject)')
    e.add_argument('--val', type=float, default=0.1, help='val 비율 (0 이면 분할 없음)')
    e.add_argument('--seed', type=int, default=0)
    e.add_argument('--mode', default='copy', choices=('copy', 'hardlink', 'symlink'))
    e.add_argument('--eps', type=float, default=0.7)
    e.add_argument('--min-area', type=float, default=16.0)
    e.add_argument('--keep-excluded', action='store_true', help='refine_dataset.py 가 train_exclude 표시한 프레임도 포함')
    e.add_argument('--round', default=None, help='학습 라운드 이름 — 내보낸 프레임의 state 에 train_round/train_split 로 기록')
    e.add_argument('--drop-classes', default=None, help='학습에서 뺄 클래스 이름 쉼표 목록 (기본: dataset.yaml dropped_names + cap; 빈 문자열이면 안 뺌)')
    s = sub.add_parser('stats', help='검수 현황')
    s.add_argument('dataset')
    pp = sub.add_parser('propagate', help='대표(★) 라벨을 같은 제품의 보류 이미지로 SAM2 전파 → labels_auto/')
    pp.add_argument('dataset')
    pp.add_argument('--codes', default='', help='제품코드 쉼표 목록 (기본: 대표가 있는 모든 제품)')
    pp.add_argument('--max-exemplars', type=int, default=3)
    pp.add_argument('--skip-auto', action='store_true', help='이미 자동 라벨이 있는 이미지는 건너뜀')
    pp.add_argument('--include-edited', action='store_true',
                    help='편집본이 있는 보류 이미지도 포함 (빈 편집본 포함; 그 편집본은 삭제되고 전파 결과로 대체)')
    pp.add_argument('--ckpt', default=None, help='SAM2 체크포인트 (.pt)')
    ph = sub.add_parser('propagate-holes', help='대표(★)의 관통 구멍을 같은 제품의 보류 이미지에 옮김 (바깥 윤곽은 현재 라벨 유지) → labels_auto/')
    ph.add_argument('dataset')
    ph.add_argument('--codes', default='', help='제품코드 쉼표 목록 (기본: 대표가 있는 모든 제품)')
    ph.add_argument('--max-exemplars', type=int, default=3)
    ph.add_argument('--skip-auto', action='store_true', help='이미 자동 라벨이 있는 이미지는 건너뜀')
    ph.add_argument('--include-edited', action='store_true', help='편집본이 있는 보류 이미지도 포함 (빈 편집본 포함; 그 편집본은 삭제되고 전파 결과로 대체)')
    ph.add_argument('--no-refine', action='store_true', help='SAM2 구멍 경계 다듬기를 끔 (정합으로 옮긴 구멍 그대로)')
    ph.add_argument('--limit', type=int, default=0)
    ph.add_argument('--ckpt', default=None, help='SAM2 체크포인트 (.pt)')
    rs = sub.add_parser('rescore', help='labels_auto/ 의 자동 라벨마다 원본 대비 변화량(1-IoU)을 계산해 state 에 기록')
    rs.add_argument('dataset')
    a = ap.parse_args(argv)
    ds = Dataset(a.dataset)
    if a.cmd == 'stats':
        c = ds.state.counts(ds.stems)
        print(' · '.join(f'{STATUS_LABEL[k]} {c[k]}' for k in STATUSES)
              + f' · 편집됨 {ds.count_edited()} · 자동 {ds.count_auto()} · 대표 {len(ds.exemplars())} / {len(ds.stems)}')
        per = {}
        for st in ds.stems:
            e = per.setdefault(ds.code(st), [0, 0, 0, 0])
            e[0] += 1
            e[1] += ds.state.status(st) == 'ok'
            e[2] += ds.is_auto(st)
            e[3] += ds.state.exemplar(st)
        print(f'  {"제품":16s} {"확정":>5s} {"자동":>5s} {"대표":>5s} / 전체')
        for code, (n, ok, au, ex) in sorted(per.items()):
            print(f'  {code or "(없음)":16s} {ok:5d} {au:5d} {ex:5d} / {n}')
        return 0
    if a.cmd == 'rescore':
        n = ds.rescore_auto(progress=lambda i, m, st: print(f'\r{i + 1}/{m} {st}    ', end='', flush=True))
        ds2 = Dataset(a.dataset)
        d = sorted(ds2.state.auto(s).get('diff', 0.0) for s in ds2.stems if ds2.has_auto(s))
        print(f'\n{n}장 계산 · 차이 평균 {sum(d) / max(len(d), 1):.3f} · 0.05 이상 {sum(v >= 0.05 for v in d)} · 0.2 이상 {sum(v >= 0.2 for v in d)}')
        return 0
    if a.cmd == 'propagate-holes':
        from .holes import propagate_holes_dataset
        codes = [c for c in a.codes.split(',') if c] or None
        r = propagate_holes_dataset(ds, codes, a.max_exemplars, include_auto=not a.skip_auto, refine=not a.no_refine, ckpt=a.ckpt,
                                    max_targets=a.limit, include_edited=a.include_edited,
                                    progress=lambda i, n, st, info: print(f'\r{i + 1}/{n} {st} {info}    ', end='', flush=True))
        print()
        for k, v in r.items():
            print(f'{k}: {v}')
        return 0
    if a.cmd == 'propagate':
        from .propagate import propagate_dataset
        codes = [c for c in a.codes.split(',') if c] or None
        r = propagate_dataset(ds, codes, a.max_exemplars, include_auto=not a.skip_auto, ckpt=a.ckpt,
                              include_edited=a.include_edited,
                              progress=lambda i, n, st, info: print(f'\r{i + 1}/{n} {st} {info}    ', end='', flush=True))
        print()
        for k, v in r.items():
            print(f'{k}: {v}')
        return 0
    from .export import export_dataset
    r = export_dataset(ds, a.out, statuses=tuple(a.status.split(',')), val_ratio=a.val, seed=a.seed,
                       copy_mode=a.mode, eps=a.eps, min_area=a.min_area,
                       progress=lambda i, n, st: print(f'\r{i + 1}/{n}', end='', flush=True), keep_excluded=a.keep_excluded, round_name=a.round,
                       drop_classes=None if a.drop_classes is None else [c for c in a.drop_classes.split(',') if c])
    print()
    for k, v in r.items():
        print(f'{k}: {v}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
