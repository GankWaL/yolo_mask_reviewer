"""데스크톱 판의 들여오기·내보내기 창.

- FolderImportDialog: 이미지가 든 아무 폴더(+ 라벨 폴더) → 검수 데이터셋 형식 (folder_import.py, 웹·CLI 와 같은 변환)
- UploadDialog: 폴더를 검수 웹 서버로 올리기 (server_upload.py, 웹·CLI 와 같은 API)
"""
import os
import time

from PyQt5.QtCore import QSettings, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                             QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QVBoxLayout, QWidget)

from . import folder_import as fi
from . import server_upload as su
from .dataset import IMG_EXTS


class FnWorker(QThread):
    """fn(progress) 를 뒤에서 돌린다. progress(x) 는 progress 신호로 넘어간다."""
    done = pyqtSignal(object)
    failed = pyqtSignal(str)
    progress = pyqtSignal(object)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn(self.progress.emit))
        except Exception as e:  # noqa: BLE001
            self.failed.emit(str(e) or type(e).__name__)


def _browse_row(edit, title, parent):
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    b = QPushButton('찾기…')

    def go():
        d = QFileDialog.getExistingDirectory(parent, title, edit.text().strip() or os.path.expanduser('~'))
        if d:
            edit.setText(d)
    b.clicked.connect(go)
    h.addWidget(edit)
    h.addWidget(b)
    return w, b


def default_out(src):
    """…/X/images → …/X_ds, …/X → …/X_ds (없는 이름으로)."""
    src = os.path.abspath(src.rstrip('/'))
    base = os.path.dirname(src) if os.path.basename(src) == 'images' else src
    out = base + '_ds'
    k = 2
    while os.path.exists(out):
        out = f'{base}_ds{k}'
        k += 1
    return out


def suggest_labels_dir(src):
    """images/ 를 골랐고 옆에 labels/ 가 있거나, 고른 폴더 안에 labels/ 가 있으면 그것."""
    src = os.path.abspath(src.rstrip('/'))
    for c in ((os.path.join(os.path.dirname(src), 'labels') if os.path.basename(src) == 'images' else None),
              os.path.join(src, 'labels')):
        if c and os.path.isdir(c):
            return c
    return None


# ==================================================================== 이미지 폴더 가져오기
class FolderImportDialog(QDialog):
    """이미지 폴더 → 데이터셋. 끝나면 self.out_dir 에 만든 폴더 (accept)."""

    def __init__(self, parent, src=''):
        super().__init__(parent)
        self.setWindowTitle('이미지 폴더 가져오기 — 검수 데이터셋으로 변환')
        self.resize(760, 640)
        self.out_dir = None
        self._info = None
        self._gen = 0
        self._workers = []
        self._running = False
        v = QVBoxLayout(self)
        intro = QLabel('이미지가 든 폴더를 검수 데이터셋(images/ labels/ manifest.csv dataset.yaml)으로 바꿉니다. 원본 폴더는 바꾸지 않습니다.\n'
                       'YOLO 학습 폴더(images/{train,val} + labels/{train,val})는 그 위 폴더나 images/ 를 고르세요.')
        intro.setWordWrap(True)
        v.addWidget(intro)
        f = QFormLayout()
        v.addLayout(f)
        self.src = QLineEdit(src)
        row, _ = _browse_row(self.src, '이미지가 든 폴더', self)
        f.addRow('이미지 폴더', row)
        self.recursive = QCheckBox('하위 폴더 포함')
        self.recursive.setChecked(True)
        f.addRow('', self.recursive)
        self.lab_mode = QComboBox()
        for k, t in (('auto', '옆에서 찾기 (같은 이름 txt · images→labels · masks/)'), ('dir', '라벨 폴더 지정'), ('none', '안 가져옴')):
            self.lab_mode.addItem(t, k)
        f.addRow('원본 라벨', self.lab_mode)
        self.lab_dir = QLineEdit()
        self.lab_row, self.lab_btn = _browse_row(self.lab_dir, '라벨 폴더 (YOLO txt 또는 마스크 PNG)', self)
        f.addRow('라벨 폴더', self.lab_row)
        self.summary = QLabel('폴더를 고르세요')
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.summary.setStyleSheet('QLabel { background: palette(alternate-base); padding: 6px; border-radius: 4px; }')
        f.addRow('살펴보기', self.summary)
        self.names = QPlainTextEdit()
        self.names.setPlaceholderText('한 줄에 하나, 0번부터 (예: dirt ↵ scratch). 비우면 라벨 번호를 그대로 이름으로')
        self.names.setFixedHeight(90)
        f.addRow('클래스 이름', self.names)
        self.code = QComboBox()
        for k, t in (('stem', '파일 이름에서 찾기'), ('folder', '이미지가 든 폴더 이름 (train/val 은 건너뜀)'), ('none', '없음')):
            self.code.addItem(t, k)
        f.addRow('제품코드', self.code)
        self.mode = QComboBox()
        for k, t in (('symlink', '링크 (디스크를 쓰지 않음, 원본이 있어야 보임)'), ('hardlink', '하드링크 (같은 디스크, 아니면 복사)'), ('copy', '복사')):
            self.mode.addItem(t, k)
        f.addRow('이미지 넣는 방식', self.mode)
        self.holes = QCheckBox('구멍 유지 (keep_holes) — 구멍 있는 부품이면 켬')
        self.holes.setChecked(True)
        f.addRow('', self.holes)
        self.out = QLineEdit()
        row, _ = _browse_row(self.out, '만들 데이터셋 폴더 (없거나 빈 폴더)', self)
        f.addRow('만들 폴더', row)
        self.bar = QProgressBar()
        self.bar.hide()
        v.addWidget(self.bar)
        h = QHBoxLayout()
        h.addStretch(1)
        self.btn_cancel = QPushButton('닫기')
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_run = QPushButton('변환')
        self.btn_run.setDefault(True)
        self.btn_run.setEnabled(False)
        self.btn_run.clicked.connect(self._run)
        h.addWidget(self.btn_cancel)
        h.addWidget(self.btn_run)
        v.addLayout(h)

        self._timer = QTimer(self, singleShot=True, interval=400, timeout=self._inspect)
        self.src.textChanged.connect(self._src_changed)
        self.recursive.toggled.connect(lambda _: self._timer.start())
        self.lab_dir.textChanged.connect(lambda _: self._timer.start())
        self.lab_mode.currentIndexChanged.connect(self._mode_changed)
        self._mode_changed()
        if src:
            self._src_changed()

    def _mode_changed(self):
        on = self.lab_mode.currentData() == 'dir'
        self.lab_row.setEnabled(on)
        self._timer.start()

    def _src_changed(self):
        s = self.src.text().strip()
        if os.path.isdir(s):
            self.out.setText(default_out(s))
            sug = suggest_labels_dir(s)
            if sug:
                self.lab_dir.setText(sug)
                self.lab_mode.setCurrentIndex(1)
            self._names_set = False
        self._timer.start()

    def _inspect(self):
        s = self.src.text().strip()
        self.btn_run.setEnabled(False)
        self._info = None
        if not os.path.isdir(s):
            self.summary.setText('폴더를 고르세요' if not s else f'폴더가 없습니다: {s}')
            return
        ld = self.lab_dir.text().strip() if self.lab_mode.currentData() == 'dir' else None
        if ld is not None and not os.path.isdir(ld):
            self.summary.setText('라벨 폴더를 고르세요' if not ld else f'라벨 폴더가 없습니다: {ld}')
            return
        self._gen += 1
        gen = self._gen
        self.summary.setText('살펴보는 중…')
        rec = self.recursive.isChecked()
        w = FnWorker(lambda _p: fi.inspect(s, rec, labels_dir=ld), self)
        w.done.connect(lambda info: self._inspected(gen, info))
        w.failed.connect(lambda e: gen == self._gen and self.summary.setText(f'살펴보지 못했습니다: {e}'))
        self._workers.append(w)
        w.start()

    def _inspected(self, gen, info):
        if gen != self._gen:
            return
        self._info = info
        lines = [f"이미지 {info['n_images']:,}장" + ('+' if info['truncated'] else '') + f" · 폴더 {info['n_folders']}개"
                 + (' · ' + ' · '.join(f'{k} {n:,}' for k, n in info['splits'].items()) if info.get('splits') else '')]
        L = info.get('labels_dir')
        mode = self.lab_mode.currentData()
        if mode == 'dir' and L:
            lines.append(f"라벨 짝지음 {L['n_matched']:,} / 라벨 파일 {L['n_files']:,}"
                         + (f" · 라벨 없는 이미지 {L['n_images_without']:,}" if L['n_images_without'] else '')
                         + (f" · 짝 없는 라벨 {L['n_labels_without']:,}" if L['n_labels_without'] else '')
                         + (f" · 이름 겹쳐 못 짝지은 라벨 {L['n_ambiguous']}" if L['n_ambiguous'] else ''))
            for e in L['examples'][:3]:
                lines.append(f"   {e['image']} → {e['label'] or '(없음)'}")
        elif mode == 'auto':
            est = ' (어림)' if info['sampled'] else ''
            lines.append(f"옆에 있는 YOLO 라벨{est} {info['n_labels_est']:,} · 마스크 PNG{est} {info['n_masks_est']:,}")
        if info['prefixed']:
            lines.append(f"하위 폴더끼리 이름이 겹쳐 앞에 폴더 경로를 붙입니다 (예: {info['examples'][0]['stem']})")
        if info.get('n_broken'):
            b = info['broken_example'] or {}
            lines.append(f"⚠ 실제 파일이 없는 깨진 링크 {info['n_broken']:,}장 (예: {b.get('image')} → {b.get('target')})")
        if info['names_file']:
            lines.append(f"클래스 이름: {info['names_file']}")
        self.summary.setText('\n'.join(lines))
        if info['names'] and not getattr(self, '_names_set', False) and not self.names.toPlainText().strip():
            self.names.setPlainText('\n'.join(info['names'][k] for k in sorted(info['names'], key=int)))
            self._names_set = True
        self.code.setCurrentIndex(0 if info['n_code_from_stem'] > info['n_images'] * 0.5 else
                                  1 if len(info['folder_codes']) > 1 else 2)
        broken_all = info.get('n_broken', 0) >= info['n_images'] > 0
        self.btn_run.setEnabled(info['n_images'] > 0 and not broken_all and not self._running)

    def _run(self):
        info = self._info
        out = self.out.text().strip()
        if not info or not out:
            return
        if os.path.abspath(out) == os.path.abspath(info['path']):
            QMessageBox.warning(self, '변환', '만들 폴더가 원본 폴더와 같습니다')
            return
        if os.path.isdir(out) and os.listdir(out):
            QMessageBox.warning(self, '변환', f'만들 폴더가 비어 있지 않습니다:\n{out}')
            return
        if info.get('n_broken') and self.mode.currentData() != 'symlink':
            QMessageBox.warning(self, '변환', '깨진 링크가 있으면 복사·하드링크는 안 됩니다 — 링크 방식으로 하거나 원본을 먼저 고치세요')
            return
        ls = [x.strip() for x in self.names.toPlainText().splitlines() if x.strip()]
        names = {i: n for i, n in enumerate(ls)} or None
        mode = self.lab_mode.currentData()
        kw = dict(recursive=self.recursive.isChecked(), link_mode=self.mode.currentData(),
                  labels='none' if mode == 'none' else 'auto', names=names, code_from=self.code.currentData(),
                  keep_holes=self.holes.isChecked(), labels_dir=self.lab_dir.text().strip() if mode == 'dir' else None)
        src = info['path']
        self._running = True
        self.btn_run.setEnabled(False)
        self.btn_cancel.setEnabled(False)
        self.bar.show()
        self.bar.setRange(0, max(1, info['n_images']))
        w = FnWorker(lambda p: fi.convert(src, out, progress=lambda i, n: p((i, n)), **kw), self)
        w.progress.connect(lambda x: (self.bar.setRange(0, x[1]), self.bar.setValue(x[0] + 1)))
        w.done.connect(self._done)
        w.failed.connect(self._failed)
        self._workers.append(w)
        w.start()

    def _done(self, r):
        self._running = False
        self.out_dir = r['out']
        msg = (f"{r['out']}\n\n이미지 {r['n_images']:,}장"
               + (' (' + ' · '.join(f'{k} {n:,}' for k, n in r['splits'].items()) + ')' if r.get('splits') else '')
               + f"\nYOLO 라벨 {r['n_yolo']:,} (상자 {r['n_boxes']:,}) · 마스크 {r['n_mask']:,} · 라벨 없음 {r['n_none']:,}"
               + f"\n인스턴스 {r['n_instances']:,} · 클래스 {len(r['names'])}개 · 제품코드 있는 이미지 {r['n_code']:,}")
        if r.get('n_labels_unused'):
            msg += f"\n짝 없는 라벨 파일 {r['n_labels_unused']:,}개는 쓰지 않았습니다"
        if r.get('missing_names'):
            msg += f"\n이름 없는 클래스 {r['missing_names']} 는 번호로 두었습니다"
        QMessageBox.information(self, '변환했습니다', msg + '\n\n이 데이터셋을 엽니다.')
        self.accept()

    def _failed(self, e):
        self._running = False
        self.bar.hide()
        self.btn_cancel.setEnabled(True)
        self.btn_run.setEnabled(True)
        QMessageBox.critical(self, '변환 실패', e)

    def reject(self):
        if self._running:
            return
        super().reject()


# ==================================================================== 서버로 보내기
class UploadDialog(QDialog):
    """폴더를 검수 웹 서버로 올린다. 끊겨도 다시 하면 이어 올린다."""

    def __init__(self, parent, src=''):
        super().__init__(parent)
        self.setWindowTitle('서버로 보내기 — 검수 웹 서버에 작업할 폴더 올리기')
        self.resize(700, 460)
        self.st = QSettings('jhw', 'mask_reviewer')
        self._files = None
        self._broken = []
        self._stop = False
        self._running = False
        self._workers = []
        self._gen = 0
        v = QVBoxLayout(self)
        intro = QLabel('폴더를 서버에 올려 웹에서 함께 작업합니다. 링크로 된 이미지도 실제 파일로 올라갑니다. '
                       '끊기면 같은 이름으로 다시 보내면 받은 파일은 건너뜁니다.')
        intro.setWordWrap(True)
        v.addWidget(intro)
        f = QFormLayout()
        v.addLayout(f)
        self.server = QLineEdit(self.st.value('server_url', ''))
        self.server.setPlaceholderText('http://서버주소:8785 (검수 웹 주소)')
        sr = QWidget()
        h = QHBoxLayout(sr)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.server)
        b = QPushButton('연결 확인')
        b.clicked.connect(self._check)
        h.addWidget(b)
        f.addRow('서버', sr)
        self.server_note = QLabel('')
        self.server_note.setWordWrap(True)
        f.addRow('', self.server_note)
        self.user = QLineEdit(self.st.value('user_name', os.environ.get('USER', '')))
        f.addRow('내 이름', self.user)
        self.src = QLineEdit(src)
        row, _ = _browse_row(self.src, '보낼 폴더', self)
        f.addRow('보낼 폴더', row)
        self.name = QLineEdit(os.path.basename(src.rstrip('/')) if src else '')
        f.addRow('서버에 둘 이름', self.name)
        self.review = QCheckBox('검수 결과도 같이 (labels_reviewed · labels_auto · review_state.json — 서버에서 이어서 검수)')
        self.review.setChecked(True)
        f.addRow('', self.review)
        self.summary = QLabel('')
        self.summary.setWordWrap(True)
        f.addRow('보낼 것', self.summary)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.hide()
        v.addWidget(self.bar)
        self.prog = QLabel('')
        v.addWidget(self.prog)
        h = QHBoxLayout()
        h.addStretch(1)
        self.btn_close = QPushButton('닫기')
        self.btn_close.clicked.connect(self.reject)
        self.btn_run = QPushButton('보내기')
        self.btn_run.setDefault(True)
        self.btn_run.clicked.connect(self._run)
        h.addWidget(self.btn_close)
        h.addWidget(self.btn_run)
        v.addLayout(h)
        self._timer = QTimer(self, singleShot=True, interval=300, timeout=self._collect)
        self.src.textChanged.connect(self._src_changed)
        self.review.toggled.connect(lambda _: self._timer.start())
        self._src_changed()
        if self.server.text().strip():
            QTimer.singleShot(0, self._check)

    def _check(self):
        url = self.server.text().strip()
        if not url:
            self.server_note.setText('검수 웹 주소를 적으세요')
            return
        self.server_note.setText('확인하는 중…')
        w = FnWorker(lambda _p: su.server_info(url, self.user.text().strip()), self)
        w.done.connect(lambda r: self.server_note.setText(f"연결됨 — 서버의 {r['base']}/<이름> 에 놓입니다"))
        w.failed.connect(lambda e: self.server_note.setText(f'⚠ {e}'))
        self._workers.append(w)
        w.start()

    def _src_changed(self):
        s = self.src.text().strip().rstrip('/')
        if s and not self._running:
            self.name.setText(os.path.basename(s))
        self.review.setEnabled(bool(s) and su.has_review(s))
        self._timer.start()

    def _collect(self):
        s = self.src.text().strip()
        self._files = None
        if not os.path.isdir(s):
            self.summary.setText('폴더를 고르세요' if not s else f'폴더가 없습니다: {s}')
            return
        self._gen += 1
        gen = self._gen
        self.summary.setText('파일을 세는 중…')
        inc = self.review.isChecked() or not self.review.isEnabled()
        w = FnWorker(lambda _p: su.collect(s, include_review=inc), self)
        w.done.connect(lambda r: self._collected(gen, *r))
        w.failed.connect(lambda e: self.summary.setText(f'읽지 못했습니다: {e}'))
        self._workers.append(w)
        w.start()

    def _collected(self, gen, files, broken):
        if gen != self._gen:
            return
        self._files, self._broken = files, broken
        img = sum(1 for r, _, _ in files if os.path.splitext(r)[1].lower() in IMG_EXTS)
        txt = sum(1 for r, _, _ in files if r.endswith('.txt'))
        b = sum(s for _, _, s in files)
        ds = any(r.startswith('images/') for r, _, _ in files)
        t = (f'파일 {len(files):,}개 (이미지 {img:,} · 라벨 txt {txt:,}) · {b / 1e9:.2f}GB'
             + ('\n데이터셋 형식(images/) — 올린 뒤 웹에서 바로 프로젝트를 만들 수 있습니다' if ds
                else '\n이미지만 든 폴더 — 올린 뒤 웹의 "이미지 폴더 가져오기" 로 변환합니다'))
        if broken:
            t += f'\n⚠ 실제 파일이 없는 깨진 링크 {len(broken):,}개는 빼고 보냅니다 (예: {broken[0]})'
        self.summary.setText(t)

    def _run(self):
        url, user, name = self.server.text().strip(), self.user.text().strip(), self.name.text().strip()
        if not url or not user or not name:
            QMessageBox.warning(self, '서버로 보내기', '서버 주소·내 이름·서버에 둘 이름을 적으세요')
            return
        if not self._files:
            QMessageBox.warning(self, '서버로 보내기', '보낼 파일이 없습니다')
            return
        self.st.setValue('server_url', url)
        self.st.setValue('user_name', user)
        self._stop = False
        self._running = True
        self.btn_run.setText('멈추기')
        self.btn_run.clicked.disconnect()
        self.btn_run.clicked.connect(self._halt)
        self.btn_close.setEnabled(False)
        self.bar.show()
        t0 = time.time()
        files = self._files

        def go(p):
            return su.upload(url, name, user, files, progress=lambda *a: p(a), should_stop=lambda: self._stop)

        b0 = [None]

        def show(a):
            b, tb, n, tn, _rel = a
            if b0[0] is None:
                b0[0] = b                        # 이어 보낼 때 이미 받은 만큼은 속도에서 뺀다
            self.bar.setValue(int(1000 * b / max(tb, 1)))
            sp = (b - b0[0]) / max(time.time() - t0, 1e-3)
            left = (tb - b) / sp if sp > 0 else 0
            self.prog.setText(f'{n:,}/{tn:,}개 · {b / 1e9:.2f}/{tb / 1e9:.2f}GB · {sp / 1e6:.1f}MB/s'
                              + (f' · 남은 시간 약 {int(left // 60)}분 {int(left % 60)}초' if b < tb and sp > 0 else ''))
        w = FnWorker(go, self)
        w.progress.connect(show)
        w.done.connect(self._done)
        w.failed.connect(self._failed)
        self._workers.append(w)
        w.start()

    def _halt(self):
        self._stop = True
        self.btn_run.setEnabled(False)
        self.prog.setText(self.prog.text() + ' · 멈추는 중…')

    def _reset_btn(self):
        self._running = False
        self.btn_run.setEnabled(True)
        self.btn_run.setText('이어 보내기')
        self.btn_run.clicked.disconnect()
        self.btn_run.clicked.connect(self._run)
        self.btn_close.setEnabled(True)

    def _done(self, r):
        self._reset_btn()
        self.btn_run.setText('보내기')
        self.bar.setValue(1000)
        QMessageBox.information(
            self, '서버로 보냈습니다',
            f"서버 {r['path']}\n파일 {r['n_files']:,}개 · 이미지 {r['n_images']:,}장"
            + (f" · 이미 있던 {r['skipped']:,}개 건너뜀" if r.get('skipped') else '')
            + ('\n\n웹의 새 프로젝트에서 이 폴더를 고르면 됩니다.' if r['is_dataset']
               else '\n\n웹의 새 프로젝트 → 이미지 폴더 가져오기로 변환하세요.'))
        self.accept()

    def _failed(self, e):
        self._reset_btn()
        if self._stop:
            self.prog.setText(self.prog.text().replace(' · 멈추는 중…', '') + ' · 멈춤 — 받은 것은 서버에 남아 이어 보낼 수 있습니다')
            return
        QMessageBox.critical(self, '서버로 보내기 실패', e + '\n\n같은 이름으로 다시 보내면 이어서 올립니다.')

    def reject(self):
        if self._running:
            return
        super().reject()
