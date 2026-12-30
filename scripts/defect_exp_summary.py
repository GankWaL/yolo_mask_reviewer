#!/usr/bin/env python3
"""여러 구성 × seed 의 결함 모델 평가를 한 md 로 묶는다 — seed 평균, 운영점 맞춤, 프레임 짝 부트스트랩 95% 구간.

  python scripts/defect_exp_summary.py --config "fn=fn_s0,fn_s1" --config "raw=raw_s0,raw_s1" --ref "p23=p23_20261211" \\
      --baseline fn --tests newtest fieldtest [--runs RUNS] [--over 0.05 fieldtest=0.5] [--match-miss-to TAG] \\
      [--agnostic-tests 이름 …] [--boot 10000] [--boot-seed 0] [--step 0.01] --out FILE.md

입력: defect_eval.sh 가 RUNS 에 남긴 파일 (TAG 마다, test 마다)
  frames_<t>_<TAG>.csv, insts_<t>_<TAG>.csv   defect_eval.sh --dump (eval_defects.py --dump-frames/--dump-insts). 있으면 모든 표·부트스트랩.
  rates_agn_<t>_<TAG>.csv                      덤프가 없을 때 conf C 프레임 미검·과검과 운영점(0.05 격자, ‡ 표시).
  eval_<t>_<TAG>.csv, eval_agn_<t>_<TAG>.csv   AP50 (ALL·클래스별, 불량 유무), 덤프가 없을 때 conf 0.3 재현율.
  eval_<t>_<TAG>.log                           덤프가 없을 때 not_defect 검출 수 (conf ≥ 0.3).
  --config 이름=TAG1,TAG2  seed 별 TAG 묶음 (값 = seed 평균, 괄호에 seed 별 값). --ref 이름=TAG  seed 없는 참고 모델.
  --baseline 이름          부트스트랩 Δ 와 운영점 (b) 의 기준 (--config 나 --ref 이름).
  --match-miss-to TAG      운영점 (b) 의 목표 미검 건수를 이 TAG 의 conf C 미검 건수로 (기본: baseline 의 conf C 미검 건수, seed 평균).
  --over X [test=X …]      운영점 (a) 의 과검 상한 (기본 0.05). test=X 로 test 별 값.
  ④ AP50 은 종류 무관을 먼저, 클래스별 값에 정답 수를 붙인다. 결함 프레임 20개 미만인 클래스는 ⚠ (우열 판단에 쓰지 않음),
                           4범주 단순 평균은 맨 끝에 참고로만 둔다 (2026-12-29).
  --agnostic-tests         클래스별 표를 생략할 test. 정답 클래스가 defect 하나인 1클래스 test(옛 고정식 사람 라벨 등)는 주지 않아도
                           자동으로 생략한다 (그런 test 의 클래스 일치 값 = 모델 0번 클래스만 본 값이라 뜻이 없음).

프레임 미검·과검은 rates_agn 의 level=frame·class=ALL 행과 같다 (덤프의 has_defect·max_conf 로 다시 센 것; eval_defects.py 설명).
부트스트랩: test 의 프레임을 복원추출해 같은 표본으로 모든 모델을 다시 세고 (짝), "구성 − baseline" 의 seed 평균 지표 차이의
백분위 95% 구간을 낸다. 운영점 conf 도 표본마다 다시 고른다 (b 의 목표 건수도 표본의 baseline 에서 다시 셈).
baseline 과 덤프·프레임 목록이 같은 구성만 넣고, 덤프가 없거나 프레임이 다른 구성은 그 행만 '-' (아래에 이름과 이유).
운영점 지표는 계단식이라 횟수가 적으면 구간 끝이 난수에 따라 흔들린다 (fieldtest 2,000회에서 ±0.01~0.02) → 기본 10,000회.
"""
import argparse
import csv
import datetime as dt
import os
import re
import sys

import numpy as np

TEST_NAMES = {'newtest': 'lab test (newtest)', 'oldtest': '저번 test', 'val': 'val', 'fieldtest': '현장 test (fieldtest)'}
CLASSES = ['spot', 'waterstain', 'scratch', 'streak']
# 표본이 적은 클래스 표시: 결함 프레임이 이보다 적으면 AP 가 결함 몇 개에 좌우돼 모델 우열을 가리지 못한다
MIN_FRAMES = 20


def read_rows(path, tag):
    if not os.path.exists(path):
        return None
    rows = list(csv.DictReader(open(path, encoding='utf-8')))
    sel = [r for r in rows if r.get('model') == tag]
    return sel or rows


def ffmt(v, nd=3):
    return '-' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:.{nd}f}'


def nfmt(v):
    return '-' if v is None else (f'{v:.0f}' if abs(v - round(v)) < 1e-9 else f'{v:.1f}')


class Tag:
    """TAG 하나 × test 하나의 결과."""

    def __init__(self, runs, t, tag, conf, grid):
        self.tag, self.conf = tag, conf
        f = lambda k, ext='csv': os.path.join(runs, f'{k}_{t}_{tag}.{ext}')  # noqa: E731
        fr = read_rows(f('frames'), tag)
        self.ins = read_rows(f('insts'), tag)
        self.ev, self.eva = read_rows(f('eval'), tag), read_rows(f('eval_agn'), tag)
        ra = read_rows(f('rates_agn'), tag)
        self.rates = {}
        for r in ra or []:
            if r['level'] == 'frame' and r['class'] in ('ALL', 'defect'):
                self.rates[round(float(r['conf']), 3)] = r
        self.log_nd = None
        lp = f('eval', 'log')
        if os.path.exists(lp):
            m = re.search(r'검출 (\d+)개 \(id \[[^\]]*\], conf ≥ [\d.]+ 는 (\d+)개\)', open(lp, encoding='utf-8').read())
            self.log_nd = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
        # 정답 클래스 이름 (1클래스 test 자동 판정용): 덤프 헤더 → eval CSV → insts 순
        self.gt_classes = None
        if fr:
            self.gt_classes = {k[5:] for k in fr[0] if k.startswith('n_gt_') and k != 'n_gt_nd'}
        elif self.ev:
            self.gt_classes = {r['class'] for r in self.ev if r['class'] != 'ALL'}
        elif self.ins:
            self.gt_classes = {r['cls'] for r in self.ins}
        self.frames = None
        if fr:
            self.frames = [r['frame'] for r in fr]
            self.pos = np.array([int(r['has_defect']) for r in fr], bool)
            self.mc = np.array([float(r['max_conf']) for r in fr])
            self.mcnd = np.array([float(r.get('max_conf_nd') or 0) for r in fr])
            self.idx = np.searchsorted(grid, self.mc, side='right')   # conf grid[g] 에서 검출 있음 ⇔ g < idx
        if not self.frames and not self.rates:
            print(f'경고: {t} {tag}: frames_·rates_agn_ CSV 가 다 없다 ({runs}) — 표에 "-"', file=sys.stderr)

    # conf C 의 프레임 미검·과검 (건수, 분모)
    def at_conf(self):
        if self.frames:
            neg = ~self.pos
            return (int((self.pos & (self.mc < self.conf)).sum()), int(self.pos.sum()),
                    int((neg & (self.mc >= self.conf)).sum()), int(neg.sum()))
        r = self.rates.get(round(self.conf, 3))
        return (int(r['n_miss']), int(r['n_pos']), int(r['n_over']), int(r['n_neg'])) if r else None

    def recall(self, cls):
        """conf C 인스턴스 재현율: cls = 클래스 이름(클래스 일치) / 'ALL'(클래스 일치 전체) / 'ANY'(종류 무관 매칭)."""
        if self.ins is not None:
            col = 'matched_conf_any' if cls == 'ANY' else 'matched_conf'
            rs = [r for r in self.ins if cls in ('ALL', 'ANY') or r['cls'] == cls]
            return (sum(float(r[col]) >= self.conf for r in rs) / len(rs)) if rs else None
        if abs(self.conf - 0.3) > 1e-9:
            return None
        rows = self.eva if cls == 'ANY' else self.ev
        key = 'ALL' if cls == 'ANY' else cls
        r = next((r for r in rows or [] if r['class'] == key), None)
        return float(r['R']) if r and int(r['n_gt']) else None

    def ap(self, cls, agn=False):
        r = next((r for r in (self.eva if agn else self.ev) or [] if r['class'] == ('ALL' if agn else cls)), None)
        return float(r['AP50']) if r and int(r['n_gt']) else None

    def nd(self):
        """(nd 검출 ≥ C 이 실결함 인스턴스와 IoU ≥ 0.5 로 겹친 수, 그중 종류 무관으로도 놓친 수, 미검 프레임 중 nd 검출 ≥ C 있는 수,
        무결함 프레임 중 nd 검출 ≥ C 있는 수, 로그의 nd 검출 ≥ 0.3 총수)."""
        out = [None] * 4 + [self.log_nd[1] if self.log_nd else None]
        if self.ins is not None:
            hit = [r for r in self.ins if float(r['nd_conf']) >= self.conf]
            out[0], out[1] = len(hit), sum(float(r['matched_conf_any']) < self.conf for r in hit)
        if self.frames:
            nd = self.mcnd >= self.conf
            out[2] = int((self.pos & (self.mc < self.conf) & nd).sum())
            out[3] = int((~self.pos & nd).sum())
        return out


def grid_counts(tg, W, G):
    """W (B, n) 프레임 가중(복원추출 횟수) → 격자마다 (미검 건수, 과검 건수) (B, G), 결함·무결함 프레임 수 (B,)."""
    n = len(tg.idx)
    oh = np.zeros((n, G + 1)); oh[np.arange(n), tg.idx] = 1
    pos = W[:, tg.pos] @ oh[tg.pos]                    # (B, G+1): idx 별 결함 프레임 가중
    neg = W[:, ~tg.pos] @ oh[~tg.pos]
    npos, nneg = pos.sum(1), neg.sum(1)
    miss = np.cumsum(pos, 1)[:, :G]                     # grid g 미검: idx ≤ g
    over = nneg[:, None] - np.cumsum(neg, 1)[:, :G]     # grid g 과검: idx > g
    return miss, over, npos, nneg


def op_points(miss, over, npos, nneg, xover, target, grid):
    """(a) 과검률 ≤ xover 인 가장 낮은 conf 의 미검률, (b) 미검 건수 ≤ target 인 가장 높은 conf 의 과검률. 각 (값, conf, 범위 밖 여부)."""
    B, G = miss.shape
    ok = over / np.maximum(nneg, 1)[:, None] <= xover + 1e-12
    ga = np.where(ok.any(1), ok.argmax(1), G - 1)
    okb = miss <= np.asarray(target)[..., None] + 1e-9 if np.ndim(target) else miss <= target + 1e-9
    nb = okb.sum(1)                                       # miss 는 conf 에 대해 늘기만 하므로 앞쪽 연속 구간
    gb = np.where(nb > 0, nb - 1, 0)
    r = np.arange(B)
    a = (miss[r, ga] / np.maximum(npos, 1), grid[ga], ~ok.any(1))
    b = (over[r, gb] / np.maximum(nneg, 1), grid[gb], nb == 0)
    return a, b


def op_from_rates(tg, xover, target):
    """덤프가 없을 때 rates_agn 0.05 격자로 운영점."""
    cs = sorted(tg.rates)
    if not cs:
        return None, None
    rs = [tg.rates[c] for c in cs]
    ok = [c for c, r in zip(cs, rs) if float(r['over']) <= xover + 1e-12]
    ca = ok[0] if ok else cs[-1]
    okb = [c for c, r in zip(cs, rs) if int(r['n_miss']) <= target + 1e-9]
    cb = okb[-1] if okb else cs[0]
    return ((float(tg.rates[ca]['miss']), ca, not ok), (float(tg.rates[cb]['over']), cb, not okb))


def cell(vals, fmt=ffmt, counts=None, den=None, marks=None):
    """seed 값 목록 → '평균 [건수/분모] (s0 · s1)'."""
    vals = [v for v in vals]
    if not vals or any(v is None for v in vals):
        return '-'
    s = fmt(float(np.mean(vals)))
    if counts is not None:
        s += f' [{nfmt(float(np.mean(counts)))}/{nfmt(float(np.mean(den)))}]' if den is not None else f' [{nfmt(float(np.mean(counts)))}]'
    if len(vals) > 1:
        s += ' (' + ' · '.join(fmt(v) for v in vals) + ')'
    if marks and any(marks):
        s += ' ' + ''.join(sorted(set(m for m in marks if m)))
    return s


def table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', action='append', default=[], help='이름=TAG1,TAG2,… (seed 묶음)')
    ap.add_argument('--ref', action='append', default=[], help='이름=TAG (seed 없는 참고 모델)')
    ap.add_argument('--baseline', required=True)
    ap.add_argument('--tests', nargs='+', default=['newtest', 'fieldtest'])
    ap.add_argument('--runs', default=os.path.expanduser('~/jhw/data/SL_defects/runs'))
    ap.add_argument('--agnostic-tests', nargs='*', default=[])
    ap.add_argument('--over', nargs='+', default=['0.05'], help='운영점 (a) 과검 상한: X [test=X …]')
    ap.add_argument('--match-miss-to', default=None)
    ap.add_argument('--conf', type=float, default=0.3)
    ap.add_argument('--step', type=float, default=0.01, help='운영점 conf 격자 간격 (덤프가 있을 때)')
    ap.add_argument('--boot', type=int, default=10000)
    ap.add_argument('--boot-seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    groups = []                                               # (이름, [TAG], seed 묶음 여부)
    for s, is_cfg in [(s, True) for s in a.config] + [(s, False) for s in a.ref]:
        name, tags = s.split('=', 1)
        groups.append((name, [x for x in tags.split(',') if x], is_cfg))
    gnames = [g[0] for g in groups]
    if a.baseline not in gnames:
        sys.exit(f'--baseline {a.baseline} 이 --config/--ref 에 없다 ({gnames})')
    over_x = {'*': 0.05}
    for o in a.over:
        k, v = o.split('=', 1) if '=' in o else ('*', o)
        over_x[k] = float(v)
    G = int(round(1 / a.step)) - 1
    grid = np.array([round(a.step * k, 6) for k in range(1, G + 1)])
    if not np.any(np.isclose(grid, a.conf)):
        sys.exit(f'--conf {a.conf} 가 격자(--step {a.step})에 없다')
    runs = os.path.expanduser(a.runs)

    L = [f'# 결함 모델 실험 요약 — 구성 × seed', '',
         f'- 프레임 미검 = 결함 프레임 중 conf ≥ t 결함 검출 0건, 과검 = 무결함 프레임 중 검출 ≥ 1건 (not_defect 검출 제외, 종류 무관 = rates_agn frame·ALL). [건수/분모]',
         f'- 운영점 (a) = 과검 ≤ X 가 되는 가장 낮은 conf 의 미검, (b) = 미검 건수 ≤ 기준({a.match_miss_to or a.baseline} conf {a.conf} 미검 건수)인 가장 높은 conf 의 과검 (= 실결함 유지 수 맞춤). conf 격자 {a.step}, ‡ = 덤프 없어 0.05 격자, † = 조건을 못 맞춰 격자 끝값.',
         f'- seed 묶음 값 = seed 별 값의 평균, (괄호) = seed 별 값. 재현율 = 정답 인스턴스 중 conf ≥ {a.conf} 검출과 IoU ≥ 0.5 로 짝 지어진 비율 (종류 무관 = 클래스 무시 매칭).',
         f'- Δ = 구성 − {a.baseline} (seed 평균끼리), 95% 구간 = 프레임 짝 부트스트랩 {a.boot}회 (seed {a.boot_seed}) 백분위, * = 구간이 0 을 벗어남. 운영점 (a)·(b) 구간 끝은 계단식 값이라 난수 오차가 있다 (횟수가 적을수록 큼).',
         f'- 작성 {dt.date.today().isoformat()} · RUNS `{runs}` · 구성: ' + '; '.join(f'{n} = {",".join(t)}' for n, t, _ in groups), '']

    for t in a.tests:
        xo = over_x.get(t, over_x['*'])
        T = {g: [Tag(runs, t, tag, a.conf, grid) for tag in tags] for g, tags, _ in groups}
        all_tags = [x for g in gnames for x in T[g]]
        # 1클래스 test (정답 클래스가 defect 하나): 클래스 일치 값은 모델 0번 클래스만 본 값이라 뜻이 없다 → 자동으로 클래스별 표 생략
        one_cls = any(x.gt_classes == {'defect'} for x in all_tags)
        agn = t in a.agnostic_tests or one_cls
        # 운영점 (b) 목표 건수
        if a.match_miss_to:
            mt = Tag(runs, t, a.match_miss_to, a.conf, grid)
            target_tags = [mt]
        else:
            target_tags = T[a.baseline]
        tc = [x.at_conf() for x in target_tags]
        if any(c is None for c in tc):
            sys.exit(f'{t}: 운영점 (b) 기준 TAG 의 conf {a.conf} 미검 건수가 없다')
        target = float(np.mean([c[0] for c in tc]))
        L += [f'## {TEST_NAMES.get(t, t)}', '']
        c0 = next((c for c in (x.at_conf() for x in all_tags) if c), None)
        L += [(f'결함 프레임 {c0[1]} · 무결함 프레임 {c0[3]} · ' if c0 else '')
              + f'운영점 (a) 과검 상한 {xo} · (b) 목표 미검 건수 {nfmt(target)}'
              + (' · 1클래스 test (정답 클래스 defect 하나) — 클래스별 칸 생략, 종류 무관 값만' if one_cls
                 else ' · --agnostic-tests — 클래스별 칸 생략' if agn else ''), '']

        # 표본 하나(전체)에서의 값 → seed 별
        W1 = None
        pt = {}
        for g in gnames:
            res = []
            for x in T[g]:
                if x.at_conf() is None:
                    res.append(dict(m=None, np=None, o=None, nn=None, opa=None, opb=None)); continue
                m, np_, o, nn = x.at_conf()
                if x.frames:
                    W1 = np.ones((1, len(x.idx)))
                    mi, ov, npos, nneg = grid_counts(x, W1, G)
                    (av, ac, af), (bv, bc, bf) = op_points(mi, ov, npos, nneg, xo, target, grid)
                    opa, opb = (float(av[0]), float(ac[0]), '†' if af[0] else ''), (float(bv[0]), float(bc[0]), '†' if bf[0] else '')
                else:
                    ra, rb = op_from_rates(x, xo, target)
                    opa = (ra[0], ra[1], '‡' + ('†' if ra[2] else '')) if ra else None
                    opb = (rb[0], rb[1], '‡' + ('†' if rb[2] else '')) if rb else None
                res.append(dict(m=m, np=np_, o=o, nn=nn, opa=opa, opb=opb))
            pt[g] = res

        L += ['### ① conf {:.2f} 프레임 · ② 운영점'.format(a.conf), '']
        rows = []
        for g in gnames:
            R_ = pt[g]
            ok_a = all(r['opa'] for r in R_); ok_b = all(r['opb'] for r in R_)
            okc = all(r['m'] is not None for r in R_)
            rows.append([g, ', '.join(x.tag for x in T[g]),
                         cell([r['m'] / max(1, r['np']) for r in R_], counts=[r['m'] for r in R_], den=[r['np'] for r in R_]) if okc else '-',
                         cell([r['o'] / max(1, r['nn']) for r in R_], counts=[r['o'] for r in R_], den=[r['nn'] for r in R_]) if okc else '-',
                         cell([r['opa'][0] for r in R_], marks=[r['opa'][2] for r in R_]) if ok_a else '-',
                         cell([r['opa'][1] for r in R_], fmt=lambda v: f'{v:.2f}') if ok_a else '-',
                         cell([r['opb'][0] for r in R_], marks=[r['opb'][2] for r in R_]) if ok_b else '-',
                         cell([r['opb'][1] for r in R_], fmt=lambda v: f'{v:.2f}') if ok_b else '-'])
        L += table(['구성', 'TAG', f'미검 @{a.conf}', f'과검 @{a.conf}', f'(a) 미검 @과검≤{xo}', '(a) conf',
                    f'(b) 과검 @미검≤{nfmt(target)}', '(b) conf'], rows) + ['']

        L += [f'### ③ 인스턴스 재현율 (conf {a.conf})', '']
        cols = ([] if agn else CLASSES + ['ALL']) + ['ANY']
        hdr = ([] if agn else [*CLASSES, '4범주 (클래스 일치)']) + ['종류 무관']
        L += table(['구성'] + hdr, [[g] + [cell([x.recall(c) for x in T[g]]) for c in cols] for g in gnames]) + ['']

        L += ['### ④ AP50', '']
        hdr = ['종류 무관']
        if not agn:
            ins = next((x.ins for x in all_tags if x.ins is not None), None)
            for c in CLASSES:
                rs = [r for r in ins or [] if r['cls'] == c]
                nf = len({r['frame'] for r in rs})
                hdr.append(c if ins is None else f'{c} ({len(rs)}개·{nf}프레임)' + (' ⚠' if nf < MIN_FRAMES else ''))
            hdr.append('(참고) 단순 평균')
        L += table(['구성'] + hdr, [[g, cell([x.ap(None, agn=True) for x in T[g]])]
                                     + ([] if agn else [cell([x.ap(c) for x in T[g]]) for c in CLASSES + ['ALL']]) for g in gnames])
        L += ([] if agn else ['', f'- ⚠ = 결함 프레임 {MIN_FRAMES}개 미만이라 결함 몇 개에 값이 흔들린다 (우열 판단에 쓰지 않음). '
                                  '단순 평균은 이런 클래스도 같은 비중으로 센다.']) + ['']

        L += [f'### ⑤ not_defect 로 흡수 (conf {a.conf})', '']
        nds = {g: [x.nd() for x in T[g]] for g in gnames}
        L += table(['구성', '실결함 인스턴스에 겹친 nd 검출', '그중 종류 무관으로도 놓침', '미검 프레임 중 nd 검출 있음', '무결함 프레임 중 nd 검출 있음', 'nd 검출 총수 (로그, ≥ 0.3)'],
                   [[g] + [cell([v[k] for v in nds[g]], fmt=nfmt) for k in range(5)] for g in gnames]) + ['']

        L += [f'### 짝 부트스트랩 Δ (구성 − {a.baseline})', '']
        # baseline 과 덤프·프레임 목록이 같은 구성만 넣고, 나머지는 이름만 '생략' 으로 적는다
        bt = T[a.baseline]
        ref = bt[0].frames if bt and bt[0].frames else None
        def why_not(tags):
            if not all(x.frames for x in tags):
                return '덤프(frames_) 없음'
            return '' if all(x.frames == ref for x in tags) else '프레임 목록이 baseline 과 다름'
        if ref is None or why_not(bt):
            L += [f'- 생략: baseline {a.baseline} 의 {why_not(bt) if ref else "덤프(frames_) 없음"}.', '']
            continue
        skip = {g: why_not(T[g]) for g in gnames if g != a.baseline}
        ok_g = [g for g in gnames if g != a.baseline and not skip[g]]
        n = len(ref)
        rng = np.random.default_rng(a.boot_seed)
        W = np.zeros((a.boot, n))
        for b in range(a.boot):
            W[b] = np.bincount(rng.integers(0, n, n), minlength=n)
        Wall = np.vstack([np.ones((1, n)), W])               # 0 행 = 전체 표본 (점 추정)
        cnt = {id(x): grid_counts(x, Wall, G) for g in [a.baseline] + ok_g for x in T[g]}
        gi = int(np.flatnonzero(np.isclose(grid, a.conf))[0])
        # (b) 의 목표 건수: 표본마다 기준 TAG 에서 다시 센다. --match-miss-to 의 덤프가 없거나 프레임이 다르면 (b) 열만 '-'
        mt_ok = not a.match_miss_to or (mt.frames and mt.frames == ref)
        tgt_b = None
        if mt_ok:
            for x in target_tags:
                if id(x) not in cnt:
                    cnt[id(x)] = grid_counts(x, Wall, G)
            tgt_b = np.mean([cnt[id(x)][0][:, gi] for x in target_tags], 0)   # 표본마다 목표 미검 건수

        def metrics(g):
            vals = []
            for x in T[g]:
                mi, ov, npos, nneg = cnt[id(x)]
                (av, _, _), (bv, _, _) = op_points(mi, ov, npos, nneg, xo, tgt_b if mt_ok else 0, grid)
                vals.append(np.stack([mi[:, gi] / np.maximum(npos, 1), ov[:, gi] / np.maximum(nneg, 1), av, bv]))
            return np.mean(vals, 0)                          # (4, B+1)

        base = metrics(a.baseline)
        rows = []
        for g in gnames:
            if g == a.baseline:
                continue
            if skip[g]:
                rows.append([g] + ['-'] * 4)
                continue
            d = metrics(g) - base
            cells = []
            for k in range(4):
                if k == 3 and not mt_ok:
                    cells.append('-'); continue
                lo, hi = np.percentile(d[k, 1:], [2.5, 97.5])
                star = ' *' if lo > 0 or hi < 0 else ''
                cells.append(f'{d[k, 0]:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}')
            rows.append([g] + cells)
        L += table(['구성', f'미검 @{a.conf}', f'과검 @{a.conf}', f'(a) 미검 @과검≤{xo}', '(b) 과검 @실결함 유지'], rows)
        L += ['', f'- 표본 프레임 {n}, 부트스트랩 {a.boot}회. 운영점은 표본마다 다시 고른 conf 의 값.']
        L += [f'- 생략: {g} ({w})' for g, w in skip.items() if w]
        if not mt_ok:
            L += [f'- (b) 생략: --match-miss-to {a.match_miss_to} 의 덤프가 없거나 프레임이 baseline 과 다르다.']
        L += ['']

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('md:', a.out)


if __name__ == '__main__':
    main()
