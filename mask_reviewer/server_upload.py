"""작업자 PC 의 폴더를 마스크 검수 웹 서버로 올린다 (웹 서버의 /api/uploads).

    python -m mask_reviewer upload SRC --server http://서버:8785 [--name 이름] [--user 이름] [--no-review]

- 파일 내용을 보내므로, 링크로 된 이미지도 서버에는 실제 파일로 간다.
- 끊기면 같은 이름으로 다시 하면 이미 올라간 파일(크기가 같은 것)은 건너뛴다.
- 서버에서는 `<가져오기 폴더>/<이름>/` 에 놓인다. 데이터셋 형식이면 웹에서 바로 프로젝트를 만들고,
  이미지만 든 폴더면 웹의 "이미지 폴더 가져오기" 로 변환한다.
표준 라이브러리만 쓴다 (Qt·requests 없이).
"""
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from .dataset import AUTO_DIR, IMG_EXTS, REVIEWED_DIR, STATE_FILE

EXTS = set(IMG_EXTS) | {'.tif', '.tiff', '.webp', '.txt', '.yaml', '.yml', '.csv', '.json'}
REVIEW_PARTS = (REVIEWED_DIR, AUTO_DIR, STATE_FILE)      # 검수 결과 (빼고 보낼 수 있음)
SKIP_DIRS = {'.thumb_cache', '__pycache__'}


class UploadError(Exception):
    pass


class Cancelled(UploadError):
    pass


def norm_server(url):
    u = (url or '').strip().rstrip('/')
    if u and '://' not in u:
        u = 'http://' + u
    return u


def collect(src, include_review=True):
    """보낼 파일 목록. (files[(상대 경로, 절대 경로, 크기)], broken[상대 경로]) — broken = 가리키는 파일이 없는 링크."""
    src = os.path.abspath(src)
    files, broken = [], []
    for d, dirs, fs in os.walk(src, followlinks=True):
        rel_d = os.path.relpath(d, src)
        dirs[:] = sorted(x for x in dirs if not x.startswith('.') and x not in SKIP_DIRS
                         and (include_review or rel_d != '.' or x not in REVIEW_PARTS))
        for f in sorted(fs):
            if f.startswith('.') or os.path.splitext(f)[1].lower() not in EXTS:
                continue
            if not include_review and rel_d == '.' and f in REVIEW_PARTS:
                continue
            p = os.path.join(d, f)
            rel = os.path.relpath(p, src).replace(os.sep, '/')
            try:
                files.append((rel, p, os.path.getsize(p)))
            except OSError:
                broken.append(rel)
    return files, broken


def has_review(src):
    return any(os.path.exists(os.path.join(src, x)) for x in REVIEW_PARTS)


def _call(server, method, path, user, body=None, data=None, length=None, timeout=60):
    url = norm_server(server) + path
    headers = {'X-User': urllib.parse.quote(user or '')}
    if body is not None:
        data = json.dumps(body).encode()
        headers['Content-Type'] = 'application/json'
    elif data is not None:
        headers['Content-Type'] = 'application/octet-stream'
        if length is not None:
            headers['Content-Length'] = str(length)
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read().decode()).get('detail') or str(e)
        except Exception:  # noqa: BLE001
            msg = str(e)
        raise UploadError(f'{e.code}: {msg}') from None
    except (urllib.error.URLError, OSError) as e:
        raise UploadError(f'서버에 연결하지 못했습니다 ({url}): {getattr(e, "reason", e)}') from None
    return json.loads(raw.decode()) if raw else {}


def server_info(server, user=''):
    """연결 확인 — 올린 폴더가 놓일 서버 경로 등."""
    return _call(server, 'GET', '/api/uploads', user, timeout=10)


def upload(server, name, user, files, workers=4, progress=None, should_stop=None, retries=3):
    """files 를 서버의 name 폴더로. progress(보낸 바이트, 전체 바이트, 보낸 파일 수, 전체 파일 수, 방금 보낸 상대 경로).
    should_stop() 이 참이면 멈춘다 (받은 것은 서버에 남아 이어 올릴 수 있음). 끝나면 서버의 finish 결과."""
    total = sum(s for _, _, s in files)
    st = _call(server, 'POST', '/api/uploads', user, body={'name': name, 'n_files': len(files), 'total_bytes': total})
    name = st['name']
    have = st.get('have') or {}
    todo = [f for f in files if have.get(f[0]) != f[2]]
    lock = threading.Lock()
    done = {'b': total - sum(s for _, _, s in todo), 'n': len(files) - len(todo)}
    if progress:
        progress(done['b'], total, done['n'], len(files), '')
    q = '/api/uploads/' + urllib.parse.quote(name, safe='') + '/file?path='

    def one(f):
        rel, path, size = f
        for k in range(retries):
            if should_stop and should_stop():
                raise Cancelled('멈췄습니다')
            try:
                with open(path, 'rb') as fh:
                    _call(server, 'PUT', q + urllib.parse.quote(rel, safe=''), user, data=fh, length=size, timeout=300)
                break
            except UploadError as e:
                if k == retries - 1 or str(e)[:3] in ('400', '409', '413', '507'):
                    raise UploadError(f'{rel}: {e}') from None
                time.sleep(1 + 2 * k)
        with lock:
            done['b'] += size
            done['n'] += 1
            if progress:
                progress(done['b'], total, done['n'], len(files), rel)

    with ThreadPoolExecutor(max(1, workers)) as ex:
        futs = [ex.submit(one, f) for f in todo]
        try:
            for fu in as_completed(futs):
                fu.result()
        except BaseException:
            for fu in futs:
                fu.cancel()
            raise
    r = _call(server, 'POST', '/api/uploads/' + urllib.parse.quote(name, safe='') + '/finish', user, timeout=120)
    r['resumed'] = st.get('resumed', False)
    r['skipped'] = len(files) - len(todo)
    return r


def cancel(server, name, user):
    """끝내지 않은 올리기를 서버에서 지운다."""
    return _call(server, 'DELETE', '/api/uploads/' + urllib.parse.quote(name, safe=''), user)
