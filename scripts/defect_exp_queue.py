#!/usr/bin/env python3
"""결함 모델 실험 큐 — 작업 목록(TSV)을 GPU 마다 일꾼 하나로 순서대로 학습 → last·best 평가(덤프)까지 돌린다.

  python scripts/defect_exp_queue.py JOBS.tsv [--gpus 0 1] [--runs D/runs] [--state STATE.json] [--epochs 100]
                                    [--only 이름 …] [--retry-failed] [--dry-run]
  python scripts/defect_exp_queue.py REFS.tsv --eval-only [...]       학습 없이 평가만
  python scripts/defect_exp_queue.py --status --state STATE.json      상태 표
  python scripts/defect_exp_queue.py --drain  --state STATE.json      지금 작업까지만 하고 멈춤
  python scripts/defect_exp_queue.py --stop   --state STATE.json      지금 멈춤 (학습은 다음에 --resume 으로 이어 감)

작업 목록 (탭 구분, '#' 줄·빈 줄·첫 열이 name/tag 인 머리줄은 건너뜀):
  학습  : name  data_yaml  pre(raw|fn|fn2|zn)  seed  tests  extra  [tests_best]
  평가만: tag   weights    tests  imgsz  extra_eval
  tests 는 defect_eval.sh --tests 값(공백 구분), extra 는 train_defects.py 에, extra_eval 은 defect_eval.sh 에 덧붙는다.
  tests_best 는 best.pt 평가의 test (비우면 tests 와 같음, '-' 면 best.pt 평가를 하지 않음).

학습 레시피는 defect_train.sh 와 같다 (yolo26s-seg, Dice 1.0, cls-pw 0.5, mask-ratio 2, imgsz 640, batch 16) — 다른 점은
--patience 0(조기 종료 끔), --workers 4, --seed, 평가를 last·best 둘 다 --dump 로 하는 것.
  학습: lim.sh -m 20 -g G -L train-gpuG -W 100000 -- PY scripts/train_defects.py DATA --name N --runs RUNS --device 0 [--pre --pre-layer X] …
        로그는 RUNS/N.log 에 이어 쓴다.
  평가: lim.sh -m 8 -g G -L train-gpuG -W 100000 -- scripts/defect_eval.sh TAG W --imgsz 640 --device 0 --tests '…' --dump  (RUNS 환경변수 = --runs)
        TAG = N (last.pt, epoch 고정), N_best (best.pt). 평가만 목록은 TAG = tag.
        defect_train.sh 는 반대(N = best.pt, N_last = last.pt)이니 요약에 넘길 때 섞지 않는다.
같은 GPU 의 학습·평가는 같은 lim 잠금(train-gpuG)을 쓴다 — 다른 사람이 그 잠금을 잡고 있으면 lim 안에서 기다린다.

이어 가기 (상태 파일 STATE.json, 기본은 작업 목록 옆 state.json):
  - 상태 '완료' 는 건너뛴다. '실패' 는 --retry-failed 일 때만 다시 한다 (학습이 끝난 작업은 평가만).
  - RUNS/N/weights/last.pt 가 있고 학습이 안 끝났으면 --resume 으로 이어 간다. 학습이 끝났으면(results.csv 의 epoch 수 = args.yaml epochs) 평가만.
  - RUNS/N 폴더는 있는데 last.pt 가 없으면 RUNS/N_failed_<k> 로 옮기고 새로 시작한다 (지우지 않음).
  - 학습이 시작돼 args.yaml 이 생기면 batch 를 본다. 16 이 아니거나, 로그에 첫 epoch OOM 자동 축소("Reducing to batch=")가
    찍히면(args.yaml 은 16 으로 남는다) 그 학습을 끝내고(PID 로) 실패로 둔다.
  - 학습이 끝나면 results.csv 의 마지막 epoch 가 args.yaml epochs 에 닿았는지 확인한다 (resume 으로 겹친 행은 한 번만 센다).
  - 끝의 final_eval half/float 오류("weight type (torch.cuda.HalfTensor)")는 defect_train.sh 처럼 무해로 통과.
  - 같은 train 캐시를 쓰는 학습이 동시에 데이터 캐시를 만들지 않게, 학습 시작은 한 번에 하나씩("Starting training" 이 찍힐 때까지) 한다.
  - 작업마다 run 잠금(~/.cache/defect_exp_queue/)을 잡고 lim 에 물려준다 — 실행기가 강제로 죽어 lim·학습이 고아로 남거나
    다른 상태 파일의 실행기가 같은 run 을 잡으면, 그 프로세스가 끝날 때까지 기다린 뒤 run 폴더를 다시 보고 할 일을 정한다.
  - --stop(SIGTERM) 이면 돌던 lim 에 SIGTERM 을 보내고 그 작업을 '중단' 으로 둔다 → 다시 띄우면 이어 간다.
    SIGHUP 은 nohup 으로 띄웠으면(무시 상태) 그대로 무시한다.
상태 값: 대기 / 학습 / 평가 / 완료 / 실패 / 중단 / 건너뜀(평가만 목록의 가중치가 아직 없음 — 다시 띄우면 다시 본다).
큐가 도는 동안 scripts/ 의 학습·평가 스크립트와 lim.sh 를 고치지 않는다 (bash 는 실행 중에 파일을 읽고, 파이썬은 작업마다
새로 읽는다). 고쳐야 하면 --drain 으로 지금 작업을 끝낸 뒤 고치고 다시 띄운다. 실행기는 작업을 가져갈 때마다 이 파일들
(train_defects.py·defect_train.sh·defect_eval.sh·eval_defects.py·defect_models.py·preprocess_torch.py·defect_losses.py·이 스크립트·lim.sh)의
md5 를 시작 때와 비교해, 바뀌었으면 새 작업을 받지 않고 지금 작업만 끝낸 뒤 멈춘다 (--status 에 표시).
파이썬 표준 라이브러리만 쓴다.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
HOME = os.path.expanduser('~')
PY = os.environ.get('PY', os.path.join(HOME, 'anaconda3/envs/yolo_mask_reviewer/bin/python'))
LIM = os.environ.get('LIM', os.path.join(HOME, 'jhw/claude-harness/bin/lim.sh'))
LIM_LOCK_DIR = os.path.join(HOME, '.cache/lim')
RUNS_DEFAULT = os.path.join(HOME, 'jhw/data/SL_defects/runs')
BATCH = 16
IMGSZ = 640
HARMLESS = 'weight type (torch.cuda.HalfTensor)'
START_MARK = 'Starting training for'
OOM_MARK = 'Reducing to batch='           # ultralytics 첫 epoch OOM 자동 축소 (args.yaml 은 그대로 남음)
START_HOLD_S = 900          # 학습 시작 직렬화의 최대 대기
LIM_WAIT_MIN = '100000'
PRES = ('raw', 'fn', 'fn2', 'zn')

DONE, FAILED, SKIPPED = '완료', '실패', '건너뜀'


def now():
    return datetime.datetime.now().strftime('%F %T')


def say(msg):
    print(f'[queue] {now()} {msg}', flush=True)


# ---------------------------------------------------------------- 작업 목록

def read_tsv(path, eval_only):
    jobs = []
    for ln, raw in enumerate(open(path, encoding='utf-8'), 1):
        line = raw.rstrip('\n')
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        f = [x.strip() for x in line.split('\t')]
        if f[0] in ('name', 'tag'):
            continue
        if eval_only:
            f += [''] * (5 - len(f))
            tag, w, tests, imgsz, extra = f[:5]
            if not (tag and w and tests):
                sys.exit(f'{path}:{ln}: tag·weights·tests 가 필요하다')
            jobs.append(dict(kind='eval', key='eval:' + tag, name=tag, weights=os.path.expanduser(w), tests=tests,
                             imgsz=imgsz or str(IMGSZ), extra=shlex.split(extra)))
        else:
            f += [''] * (7 - len(f))
            name, data, pre, seed, tests, extra, tests_best = f[:7]
            if not (name and data and pre and seed and tests):
                sys.exit(f'{path}:{ln}: name·data_yaml·pre·seed·tests 가 필요하다')
            if pre not in PRES:
                sys.exit(f'{path}:{ln}: pre 는 {"/".join(PRES)}: {pre}')
            if not seed.isdigit():
                sys.exit(f'{path}:{ln}: seed 가 정수가 아님: {seed}')
            jobs.append(dict(kind='train', key='train:' + name, name=name, data=os.path.expanduser(data), pre=pre,
                             seed=seed, tests=tests, extra=shlex.split(extra), tests_best=tests_best or tests))
    keys = [j['key'] for j in jobs]
    dup = {k for k in keys if keys.count(k) > 1}
    if dup:
        sys.exit(f'{path}: 이름이 겹친다: {sorted(dup)}')
    return jobs


# ---------------------------------------------------------------- 상태 파일

class State:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.d = json.load(open(path, encoding='utf-8')) if os.path.exists(path) else {}
        self.d.setdefault('jobs', {})

    def get(self, key):
        with self.lock:
            return dict(self.d['jobs'].get(key, {}))

    def update(self, key, **kw):
        with self.lock:
            j = self.d['jobs'].setdefault(key, {})
            j.update(kw)
            self._write()
            return dict(j)

    def set_top(self, **kw):
        with self.lock:
            self.d.update(kw)
            self._write()

    def _write(self):
        self.d['updated'] = now()
        tmp = f'{self.path}.tmp{os.getpid()}'
        with open(tmp, 'w', encoding='utf-8') as fo:
            json.dump(self.d, fo, ensure_ascii=False, indent=1)
            fo.flush()
            os.fsync(fo.fileno())
        os.replace(tmp, self.path)


# ---------------------------------------------------------------- run 폴더 조사

def yaml_scalar(path, key):
    """args.yaml 의 최상위 'key: 값' 을 문자열로 (표준 라이브러리만)."""
    try:
        for line in open(path, encoding='utf-8'):
            m = re.match(rf'^{re.escape(key)}:\s*(.*?)\s*$', line)
            if m:
                return m.group(1).strip('\'"')
    except OSError:
        pass
    return None


def n_epochs_done(run):
    """results.csv 의 마지막 epoch 번호 (resume 으로 같은 epoch 행이 겹쳐도 한 번만 센다)."""
    p = os.path.join(run, 'results.csv')
    done = 0
    try:
        for line in list(open(p, encoding='utf-8'))[1:]:
            try:
                done = max(done, int(float(line.split(',', 1)[0])))
            except ValueError:
                pass
    except OSError:
        pass
    return done


def train_finished(run):
    """results.csv 의 epoch 수가 args.yaml epochs 에 닿았고 last.pt 가 있으면 학습이 끝난 것."""
    ep = yaml_scalar(os.path.join(run, 'args.yaml'), 'epochs')
    return (ep is not None and ep.isdigit() and n_epochs_done(run) >= int(ep)
            and os.path.exists(os.path.join(run, 'weights', 'last.pt')))


CODE_FILES = [os.path.join(HERE, f) for f in ('train_defects.py', 'defect_train.sh', 'defect_eval.sh', 'eval_defects.py',
                                              'defect_models.py', 'preprocess_torch.py', 'defect_losses.py', 'defect_val.py', 'defect_balance.py', 'defect_distill.py',
                                              'defect_exp_queue.py')] + [LIM]


def code_digest():
    """큐가 쓰는 학습·평가 코드와 lim.sh 의 md5 (없는 파일은 None)."""
    out = {}
    for f in CODE_FILES:
        try:
            out[f] = hashlib.md5(open(f, 'rb').read()).hexdigest()
        except OSError:
            out[f] = None
    return out


def move_failed(run):
    k = 1
    while os.path.exists(f'{run}_failed_{k}'):
        k += 1
    dst = f'{run}_failed_{k}'
    shutil.move(run, dst)
    return dst


def log_tail_has(path, text, n=5):
    try:
        with open(path, 'rb') as fo:
            fo.seek(0, 2)
            fo.seek(max(0, fo.tell() - 65536))
            lines = fo.read().decode('utf-8', 'replace').splitlines()
        return any(text in x for x in lines[-n:])
    except OSError:
        return False


def log_since_has(path, offset, text):
    try:
        with open(path, 'rb') as fo:
            fo.seek(offset)
            return text in fo.read().decode('utf-8', 'replace')
    except OSError:
        return False


class LogScan:
    """로그에서 offset 뒤에 text 가 나왔는지 — 매번 새로 붙은 부분만 읽는다."""

    def __init__(self, path, offset, text):
        self.path, self.pos, self.text, self.found = path, offset, text, False

    def has(self):
        if self.found:
            return True
        try:
            with open(self.path, 'rb') as fo:
                fo.seek(max(0, self.pos - len(self.text.encode()) - 8))
                buf = fo.read()
                self.pos = fo.tell()
            self.found = self.text in buf.decode('utf-8', 'replace')
        except OSError:
            pass
        return self.found


def ref_unfinished(weights):
    """평가만 목록의 .pt 가 학습 중인 run 의 것이면 사유 문자열 (RUNS/N/weights/x.pt 와 RUNS/N.log 를 본다)."""
    if not weights.endswith('.pt'):
        return None
    wdir = os.path.dirname(os.path.abspath(weights))
    run = os.path.dirname(wdir)
    if os.path.basename(wdir) != 'weights' or not os.path.exists(os.path.join(run, 'args.yaml')):
        return None
    if train_finished(run):
        return None
    log = run + '.log'
    if os.path.exists(log) and log_since_has(log, 0, 'epochs completed in'):
        return None   # 조기 종료(EarlyStopping)로 끝난 run
    age = time.time() - max(os.path.getmtime(weights), os.path.getmtime(os.path.join(run, 'args.yaml')))
    if age < 1800:
        return f'학습 중으로 보임 (끝난 표시 없음, 가중치 {age / 60:.0f}분 전 갱신)'
    return None


def flock_free(path):
    """잠금 파일을 지금 아무도 안 잡았는지 (잡았다 바로 놓는다)."""
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError:
        return True
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def run_lock_path(target):
    """run(또는 RUNS/tag) 마다 하나인 잠금 파일. 실행기·상태 파일이 달라도 같은 run 이면 같은 파일."""
    d = os.path.join(HOME, '.cache', 'defect_exp_queue')
    os.makedirs(d, exist_ok=True)
    t = os.path.realpath(target)
    h = hashlib.md5(t.encode()).hexdigest()[:10]
    return os.path.join(d, re.sub(r'[^A-Za-z0-9_.-]', '_', os.path.basename(t))[:120] + f'_{h}.lock')


def lim_lock_free(gpu):
    """lim 잠금 train-gpuG 가 지금 비었는지."""
    return flock_free(os.path.join(LIM_LOCK_DIR, f'train-gpu{gpu}.lock'))


# ---------------------------------------------------------------- 명령

def train_cmd(job, gpu, runs, epochs, resume):
    c = [LIM, '-m', '20', '-g', str(gpu), '-L', f'train-gpu{gpu}', '-W', LIM_WAIT_MIN, '-n', f'q-train-gpu{gpu}', '--',
         PY, os.path.join(HERE, 'train_defects.py'), job['data'], '--name', job['name'], '--runs', runs, '--device', '0']
    if job['pre'] != 'raw':
        c += ['--pre', '--pre-layer', job['pre']]
    c += ['--base', 'yolo26s-seg.pt', '--dice', '1.0', '--cls-pw', '0.5', '--mask-ratio', '2',
          '--imgsz', str(IMGSZ), '--batch', str(BATCH), '--epochs', str(epochs), '--patience', '0', '--workers', '4',
          '--seed', job['seed']] + job['extra']
    if resume:
        c.append('--resume')
    return c


def eval_targets(job, run):
    """학습 작업의 평가 대상 (TAG, 가중치, tests): last.pt → best.pt (tests_best 가 '-' 면 best 는 뺀다)."""
    t = [(job['name'], os.path.join(run, 'weights', 'last.pt'), job['tests'])]
    if job['tests_best'] != '-':
        t.append((job['name'] + '_best', os.path.join(run, 'weights', 'best.pt'), job['tests_best']))
    return t


def eval_cmd(tag, weights, tests, imgsz, gpu, extra):
    return [LIM, '-m', '8', '-g', str(gpu), '-L', f'train-gpu{gpu}', '-W', LIM_WAIT_MIN, '-n', f'q-eval-gpu{gpu}', '--',
            'bash', os.path.join(HERE, 'defect_eval.sh'), tag, weights, '--imgsz', str(imgsz), '--device', '0',
            '--tests', tests, '--dump'] + list(extra)


# ---------------------------------------------------------------- 실행기

class Queue:
    def __init__(self, a, jobs):
        self.a = a
        self.jobs = jobs
        self.runs = os.path.abspath(os.path.expanduser(a.runs))
        self.st = State(a.state)
        self.stop = threading.Event()
        self.qlock = threading.Lock()
        self.start_mutex = threading.Lock()     # 학습 시작(데이터 캐시 단계) 직렬화
        self.claimed = set()
        self.procs = {}                          # gpu → Popen
        self.env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', PY=PY, RUNS=self.runs, OMP_NUM_THREADS='4')
        self.drain_file = a.state + '.drain'
        self.code0 = code_digest()
        self.code_changed = None

    # 다음 작업을 원자적으로 가져간다
    def next_job(self):
        with self.qlock:
            if self.stop.is_set() or os.path.exists(self.drain_file) or self.code_changed:
                return None
            ch = [f for f, h in code_digest().items() if h != self.code0.get(f)]
            if ch:   # 실행 중에 코드가 바뀌면 앞뒤 작업의 코드가 달라지므로 새 작업을 받지 않는다
                self.code_changed = ch
                self.st.set_top(code_changed=f'{now()} ' + ' '.join(os.path.basename(f) for f in ch))
                say('학습·평가 코드가 바뀜 (' + ', '.join(os.path.basename(f) for f in ch) + ') — 새 작업을 받지 않는다. 다시 띄우면 이어 간다')
                return None
            for j in self.jobs:
                if j['key'] in self.claimed:
                    continue
                s = self.st.get(j['key']).get('status')
                if s == DONE or (s == FAILED and not self.a.retry_failed):
                    continue
                self.claimed.add(j['key'])
                return j
        return None

    def hold_run_lock(self, gpu, target, label):
        """run 잠금을 잡는다 (fd 를 돌려줌, 멈춤 신호면 None). 잡혀 있으면 놓일 때까지 기다린다.
        fd 는 lim 에 물려주므로 실행기가 강제로 죽어도 고아 lim·학습이 끝날 때까지 잠금이 남는다."""
        fd = os.open(run_lock_path(target), os.O_RDWR | os.O_CREAT, 0o644)
        told = False
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fd
            except OSError:
                if not told:
                    say(f'{label}: 다른 프로세스(고아 lim·학습 또는 다른 실행기)가 같은 run 을 잡고 있어 기다린다 gpu{gpu}')
                    told = True
            if self.stop.is_set():
                os.close(fd)
                return None
            time.sleep(10)

    def run_proc(self, gpu, cmd, log, on_tick=None, keep_fd=None):
        """lim 명령을 띄우고 끝날 때까지 기다린다. on_tick(proc) 은 5초마다. keep_fd 는 자식에 물려줄 run 잠금."""
        if self.stop.is_set():
            return -signal.SIGTERM
        with open(log, 'a', encoding='utf-8') as fo:
            fo.write(f'[defect_queue] {now()} gpu={gpu} {shlex.join(cmd)}\n')
        fo = open(log, 'ab')
        # lim.sh 가 fd 6·7·8·9 를 다시 열므로 잠금 fd 는 높은 번호로 복제해 물려준다 (같은 잠금을 공유)
        hi = fcntl.fcntl(keep_fd, fcntl.F_DUPFD, 200) if keep_fd is not None else None
        try:
            p = subprocess.Popen(cmd, cwd=REPO, env=self.env, stdout=fo, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True,
                                 pass_fds=(hi,) if hi is not None else ())
        finally:
            fo.close()
            if hi is not None:
                os.close(hi)
        self.procs[gpu] = p
        if self.stop.is_set():   # 띄우는 사이에 멈춤 신호가 온 경우
            self.kill(p, '실행기 멈춤')
        try:
            while p.poll() is None:
                if on_tick:
                    on_tick(p)
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            self.procs.pop(gpu, None)
        return p.returncode

    def kill(self, p, why):
        if p.poll() is None:
            say(f'PID {p.pid} 에 SIGTERM ({why})')
            try:
                os.kill(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def interrupted(self, key, phase):
        self.st.update(key, status='중단', end=now(), reason=f'{phase} 중 멈춤 — 다시 띄우면 이어 간다')
        say(f'{key} 중단 ({phase})')

    def fail(self, key, reason):
        self.st.update(key, status=FAILED, end=now(), reason=reason)
        say(f'{key} 실패 — {reason}')

    # ---------------- 학습 작업
    def do_train(self, j, gpu):
        run = os.path.join(self.runs, j['name'])
        fd = self.hold_run_lock(gpu, run, j['name'])
        if fd is None:
            return self.interrupted(j['key'], 'run 잠금 대기')
        try:
            return self._do_train(j, gpu, fd)
        finally:
            os.close(fd)

    def _do_train(self, j, gpu, fd):
        key, name = j['key'], j['name']
        run = os.path.join(self.runs, name)
        log = run + '.log'
        last = os.path.join(run, 'weights', 'last.pt')
        prev = self.st.get(key)
        trained = prev.get('trained') or train_finished(run)
        self.st.update(key, status='학습' if not trained else '평가', gpu=gpu, start=prev.get('start') or now(),
                       end=None, reason=None, kind='train', run=run)
        if not trained:
            if not os.path.exists(j['data']):
                return self.fail(key, f'데이터 yaml 없음: {j["data"]}')
            # 잠금이 빌 때까지는 시작 직렬화 없이 기다린다 (다른 GPU 의 시작을 막지 않게)
            if not lim_lock_free(gpu):
                say(f'{name}: lim 잠금 train-gpu{gpu} 를 다른 작업이 잡고 있어 기다린다')
            while not lim_lock_free(gpu) and not self.stop.is_set():
                time.sleep(10)
            if self.stop.is_set():
                return self.interrupted(key, '학습 대기')
            trained = train_finished(run)   # 기다리는 사이 run 이 바뀌었을 수 있으니 다시 본다
        if not trained:
            resume = os.path.exists(last)
            if not resume and os.path.exists(run):
                dst = move_failed(run)
                say(f'{name}: last.pt 없는 run 폴더 → {dst}')
                with open(log, 'a', encoding='utf-8') as fo:
                    fo.write(f'[defect_queue] {now()} last.pt 없는 run 폴더를 {dst} 로 옮기고 새로 시작\n')
            cmd = train_cmd(j, gpu, self.runs, self.a.epochs, resume)
            say(f'{name} 학습 {"이어 감(--resume)" if resume else "시작"} gpu{gpu}')
            off = os.path.getsize(log) if os.path.exists(log) else 0
            t0 = time.time()
            info = dict(batch_ok=None, batch_bad=None, holding=False)
            oom_scan = LogScan(log, off, OOM_MARK)
            start_scan = LogScan(log, off, START_MARK)
            self.start_mutex.acquire()
            info['holding'] = True

            def check_batch(p, final=False):
                if info['batch_ok'] is None:
                    ay = os.path.join(run, 'args.yaml')
                    if os.path.exists(ay) and os.path.getmtime(ay) >= t0 - 1:
                        b = yaml_scalar(ay, 'batch')
                        if b is None and not final and time.time() - os.path.getmtime(ay) < 60:
                            pass   # 막 만들어져 아직 비었을 수 있다 — 다음 tick 에 다시 읽는다
                        elif b == str(BATCH):
                            info['batch_ok'] = True
                            self.st.update(key, batch=int(b))
                        else:
                            info['batch_ok'] = False
                            info['batch_bad'] = f'args.yaml batch {b} ≠ {BATCH}'
                            if p is not None:
                                self.kill(p, f'{name} batch {b} ≠ {BATCH}')
                if info['batch_bad'] is None and oom_scan.has():
                    info['batch_bad'] = f'첫 epoch OOM 자동 축소("{OOM_MARK}" 로그) — batch {BATCH} 가 아님'
                    if p is not None:
                        self.kill(p, f'{name} OOM batch 축소')

            def tick(p):
                if info['holding'] and (start_scan.has() or time.time() - t0 > START_HOLD_S):
                    info['holding'] = False
                    self.start_mutex.release()
                check_batch(p)
                ep = n_epochs_done(run)
                if ep != self.st.get(key).get('epochs'):
                    self.st.update(key, epochs=ep)

            try:
                rc = self.run_proc(gpu, cmd, log, tick, keep_fd=fd)
            finally:
                if info['holding']:
                    self.start_mutex.release()
            self.st.update(key, epochs=n_epochs_done(run))
            check_batch(None, final=True)   # 학습이 첫 tick 전에 끝난 경우까지 한 번 더 본다
            if info['batch_bad'] is not None:
                return self.fail(key, info['batch_bad'] + ' — 학습을 끝냄')
            if rc != 0:
                if self.stop.is_set():
                    return self.interrupted(key, '학습')
                if not log_tail_has(log, HARMLESS):
                    return self.fail(key, f'학습 rc={rc} — {log} 끝부분 확인' + (' (lim 잠금·메모리 대기 초과)' if rc == 75 else ''))
                with open(log, 'a', encoding='utf-8') as fo:
                    fo.write('[defect_queue] 끝의 final_eval half/float 오류는 무해 — 계속\n')
            if not os.path.exists(last):
                return self.fail(key, f'학습이 끝났는데 last.pt 없음: {last}')
            if not train_finished(run):
                ep = yaml_scalar(os.path.join(run, 'args.yaml'), 'epochs')
                return self.fail(key, f'학습이 끝났는데 results.csv 마지막 epoch {n_epochs_done(run)} < epochs {ep}')
            self.st.update(key, trained=True, train_end=now())
            say(f'{name} 학습 끝 (epoch {n_epochs_done(run)})')
        # ---- 평가: last(epoch 고정) → best
        self.st.update(key, status='평가')
        ev = dict(prev.get('eval') or {})
        for tag, w, tests in eval_targets(j, run):
            if ev.get(tag) == 'ok':
                continue
            if not os.path.exists(w):
                ev[tag] = f'가중치 없음'
                self.st.update(key, eval=ev)
                continue
            say(f'{name} 평가 {tag} gpu{gpu}')
            rc = self.run_proc(gpu, eval_cmd(tag, w, tests, IMGSZ, gpu, []), log, keep_fd=fd)
            if rc != 0 and self.stop.is_set():
                return self.interrupted(key, f'평가 {tag}')
            ev[tag] = 'ok' if rc == 0 else f'rc={rc}'
            self.st.update(key, eval=ev)
        want = {t for t, _, _ in eval_targets(j, run)}
        bad = {t: v for t, v in ev.items() if t in want and v != 'ok'}
        if bad:
            return self.fail(key, '평가 실패: ' + ', '.join(f'{t} {v}' for t, v in bad.items()) + f' — {self.runs}/eval_*_TAG.log 확인')
        self.st.update(key, status=DONE, end=now(), reason=None)
        say(f'{name} 완료')

    # ---------------- 평가만 작업
    def do_eval(self, j, gpu):
        key, tag, w = j['key'], j['name'], j['weights']
        if not os.path.exists(w):
            self.st.update(key, kind='eval', status=SKIPPED, gpu=gpu, end=now(), reason=f'가중치 없음: {w}')
            return say(f'{tag} 건너뜀 — 가중치 없음')
        why = ref_unfinished(w)
        if why:
            self.st.update(key, kind='eval', status=SKIPPED, gpu=gpu, end=now(), reason=why)
            return say(f'{tag} 건너뜀 — {why}')
        fd = self.hold_run_lock(gpu, os.path.join(self.runs, tag), tag)
        if fd is None:
            return self.interrupted(key, 'run 잠금 대기')
        try:
            self.st.update(key, kind='eval', status='평가', gpu=gpu, start=now(), end=None, reason=None, weights=w)
            say(f'{tag} 평가 gpu{gpu}')
            rc = self.run_proc(gpu, eval_cmd(tag, w, j['tests'], j['imgsz'], gpu, j['extra']),
                               os.path.join(self.runs, tag + '.log'), keep_fd=fd)
        finally:
            os.close(fd)
        if rc != 0:
            if self.stop.is_set():
                return self.interrupted(key, '평가')
            return self.fail(key, f'평가 rc={rc} — {self.runs}/eval_*_{tag}.log 확인')
        self.st.update(key, status=DONE, end=now(), reason=None)
        say(f'{tag} 완료')

    def worker(self, gpu):
        while True:
            j = self.next_job()
            if j is None:
                return
            try:
                (self.do_train if j['kind'] == 'train' else self.do_eval)(j, gpu)
            except Exception as e:   # 한 작업의 예외로 큐가 멈추지 않게
                self.fail(j['key'], f'실행기 예외: {type(e).__name__}: {e}')

    def on_signal(self, signum, _frame):
        if not self.stop.is_set():
            say(f'신호 {signum} — 돌던 작업을 멈추고 끝낸다')
        self.stop.set()
        for p in list(self.procs.values()):
            self.kill(p, '실행기 멈춤')

    def run(self):
        os.makedirs(self.runs, exist_ok=True)
        # 상태에 남은 '학습'·'평가' 는 앞 실행기가 갑자기 죽은 흔적 — 다시 가져갈 수 있게 '중단' 으로
        for j in self.jobs:
            s = self.st.get(j['key']).get('status')
            if s in ('학습', '평가'):
                self.st.update(j['key'], status='중단', reason='앞 실행기가 끝나지 않고 죽음')
            elif not s:
                self.st.update(j['key'], status='대기', kind=j['kind'])
            elif s == DONE or (s == FAILED and not self.a.retry_failed):
                say(f'{j["name"]} 건너뜀 (상태 {s})')
        signal.signal(signal.SIGTERM, self.on_signal)
        signal.signal(signal.SIGINT, self.on_signal)
        if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:   # nohup 으로 띄웠으면 무시 상태를 그대로 둔다
            signal.signal(signal.SIGHUP, self.on_signal)
        ts = [threading.Thread(target=self.worker, args=(g,), name=f'gpu{g}', daemon=True) for g in self.a.gpus]
        for t in ts:
            t.start()
        while any(t.is_alive() for t in ts):
            for t in ts:
                t.join(timeout=1)
        say('큐 끝' + (' (멈춤)' if self.stop.is_set() else ' (drain)' if os.path.exists(self.drain_file)
                      else ' (코드 바뀜)' if self.code_changed else ''))
        print_status(self.st.d, [j['key'] for j in self.jobs])


# ---------------------------------------------------------------- 상태 보기 · dry-run

def print_status(d, keys=None):
    jobs = d.get('jobs', {})
    keys = keys or list(jobs)
    cnt = {}
    print(f'{"작업":58s} {"상태":4s} gpu  ep  {"시작":19s} {"끝":19s} 비고')
    for k in keys:
        j = jobs.get(k, {})
        s = j.get('status', '대기')
        cnt[s] = cnt.get(s, 0) + 1
        ev = j.get('eval') or {}
        note = j.get('reason') or ' '.join(f'{t}:{v}' for t, v in ev.items() if v != 'ok')
        print(f'{k:58s} {s:4s} {str(j.get("gpu", "-")):>3s} {str(j.get("epochs", "-")):>3s}  '
              f'{(j.get("start") or "-"):19s} {(j.get("end") or "-"):19s} {note}')
    print('합계: ' + ', '.join(f'{s} {n}' for s, n in cnt.items()) + f' (갱신 {d.get("updated", "-")})')


def dry_run(q):
    for j in q.jobs:
        s = q.st.get(j['key'])
        status = s.get('status', '대기')
        print(f'# {j["key"]}  상태={status}')
        if status == DONE or (status == FAILED and not q.a.retry_failed):
            print('  → 건너뜀')
            continue
        if j['kind'] == 'eval':
            why = 'weights 없음' if not os.path.exists(j['weights']) else ref_unfinished(j['weights'])
            print('  → 건너뜀: ' + why if why else '  ' + shlex.join(eval_cmd(j['name'], j['weights'], j['tests'], j['imgsz'], 'G', j['extra'])))
            continue
        run = os.path.join(q.runs, j['name'])
        last = os.path.join(run, 'weights', 'last.pt')
        if s.get('trained') or train_finished(run):
            print('  학습 끝 — 평가만')
        else:
            resume = os.path.exists(last)
            if not resume and os.path.exists(run):
                print(f'  run 폴더에 last.pt 없음 → {run}_failed_<k> 로 옮기고 새로 시작')
            print('  ' + shlex.join(train_cmd(j, 'G', q.runs, q.a.epochs, resume)))
        for tag, w, tests in eval_targets(j, run):
            print('  ' + shlex.join(eval_cmd(tag, w, tests, IMGSZ, 'G', [])))
        if j['tests_best'] == '-':
            print('  (best.pt 평가 안 함)')


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('jobs', nargs='?', help='작업 목록 TSV')
    ap.add_argument('--eval-only', action='store_true', help='목록이 평가만 목록 (tag weights tests imgsz extra_eval)')
    ap.add_argument('--gpus', nargs='+', type=int, default=[0, 1], help='GPU 번호 (nvidia-smi), GPU 마다 일꾼 하나')
    ap.add_argument('--runs', default=RUNS_DEFAULT, help='run·평가 결과 폴더 (defect_eval.sh 의 RUNS)')
    ap.add_argument('--state', help='상태 파일 (기본: 작업 목록 옆 state.json)')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--only', nargs='+', help='이 이름(name/tag)만')
    ap.add_argument('--retry-failed', action='store_true', help="'실패' 작업도 다시 (학습이 끝난 작업은 평가만)")
    ap.add_argument('--dry-run', action='store_true', help='할 일과 명령만 출력')
    ap.add_argument('--status', action='store_true', help='상태 표만 출력')
    ap.add_argument('--stop', action='store_true', help='돌고 있는 실행기를 지금 멈춤 (SIGTERM)')
    ap.add_argument('--drain', action='store_true', help='지금 작업까지만 하고 멈추게 함')
    a = ap.parse_args()
    if not a.state:
        if not a.jobs:
            ap.error('--state 나 작업 목록이 필요하다')
        a.state = os.path.join(os.path.dirname(os.path.abspath(a.jobs)), 'state.json')
    a.state = os.path.abspath(os.path.expanduser(a.state))
    pidf = a.state + '.pid'

    def runner_pid():
        """돌고 있는 실행기 PID — 상태 잠금이 실제로 잡혀 있고 그 PID 가 이 스크립트일 때만."""
        if flock_free(a.state + '.lock'):
            return None
        try:
            pid = int(open(pidf).read().split()[0])
            with open(f'/proc/{pid}/cmdline', 'rb') as fo:
                if b'defect_exp_queue' not in fo.read():
                    return None
            return pid
        except (OSError, ValueError, IndexError):
            return None

    if a.status:
        d = json.load(open(a.state, encoding='utf-8')) if os.path.exists(a.state) else {}
        pid = runner_pid()
        print(f'실행기: {"PID " + str(pid) if pid else "안 돎"}' + (' (drain 요청됨)' if os.path.exists(a.state + '.drain') else ''))
        if d.get('code_changed'):
            print(f'코드 바뀜으로 새 작업을 멈춘 적 있음: {d["code_changed"]}')
        return print_status(d)
    if a.stop or a.drain:
        pid = runner_pid()
        if not pid:
            sys.exit('돌고 있는 실행기가 없다')
        if a.drain:
            open(a.state + '.drain', 'w').close()
            return print(f'drain 요청 — PID {pid} 는 지금 작업이 끝나면 멈춘다')
        os.kill(pid, signal.SIGTERM)
        return print(f'PID {pid} 에 SIGTERM — 돌던 lim 작업을 끝내고 멈춘다 (학습은 다음 실행에서 --resume)')
    if not a.jobs:
        ap.error('작업 목록이 필요하다')

    jobs = read_tsv(a.jobs, a.eval_only)
    if a.only:
        miss = set(a.only) - {j['name'] for j in jobs}
        if miss:
            sys.exit(f'--only 에 목록에 없는 이름: {sorted(miss)}')
        jobs = [j for j in jobs if j['name'] in a.only]
    for p in (LIM, PY):
        if not os.path.exists(p):
            sys.exit(f'없음: {p}')
    os.makedirs(os.path.dirname(a.state), exist_ok=True)
    q = Queue(a, jobs)
    if a.dry_run:
        return dry_run(q)

    lockf = open(a.state + '.lock', 'w')
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit(f'같은 상태 파일로 실행기가 이미 돈다 (PID {runner_pid()})')
    if os.path.exists(q.drain_file):
        os.remove(q.drain_file)
    with open(pidf, 'w') as fo:
        fo.write(f'{os.getpid()}\n')
    q.st.d.pop('code_changed', None)
    say(f'시작 PID {os.getpid()} — 작업 {len(jobs)}개, gpus {a.gpus}, runs {q.runs}, state {a.state}, epochs {a.epochs}')
    try:
        q.run()
    finally:
        try:
            os.remove(pidf)
        except OSError:
            pass


if __name__ == '__main__':
    main()
