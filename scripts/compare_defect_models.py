#!/usr/bin/env python3
"""결함 모델 비교표·그림을 md 로 만든다 — defect_eval.sh 가 남긴 CSV 를 읽는다 (2026-11-12).

  python scripts/compare_defect_models.py "A=p23_20261108" "SLF=slf_20261110" "640 Dice=base_20261108:y26s_640_dice" \\
      --out ~/jhw/data/SL_defects/docs/defect_model_comparison_<주제>_<날짜>.md [--tests newtest oldtest] [--conf 0.3]

모델 인자는 `표시 이름=TAG[:CSV 안 model 이름]`. TAG 는 defect_eval.sh 의 TAG (파일 RUNS/{eval,eval_agn,rates,rates_agn,rates_anyclass}_<test>_<TAG>.csv).
한 CSV 에 모델이 여럿이면(예전 base_20261108) `:model` 로 고른다. 첫 모델을 기준(보통 현재 1순위)으로 두는 것을 권한다.

만드는 것 (모두 test 별):
  §1 conf C 요약        불량 유무 프레임 미검/과검, 종류 무관 AP50/F1 — 모델 비교의 기준 (4범주 단순 평균은 쓰지 않는다)
  §2 같은 과검에서 미검  conf 스윕을 과검 기준으로 선형 보간한 프레임·패치 미검 (--over). 스윕 범위 밖이면 끝값에 † 표시
  §3 conf 스윕           불량 유무 프레임 미검 / 과검 (--sweep)
  §4 종류별 AP50 / F1    클래스별. 결함 프레임이 20개 미만인 클래스는 ⚠ (우열 판단에 쓰지 않음), 단순 평균은 맨 끝에 참고로만
  §5 종류별 프레임       미검(클래스 일치) · 미검(검출 클래스 무관) · 과검 · 혼동 (conf C)
  그림 2장 (미검-과검 곡선, conf C 막대) — PNG 는 --fig-dir 에 저장하고 md 안에는 base64 로 넣는다.
결론·해석은 표를 보고 사람이 md 위쪽에 적는다.

용어: 미검율 = 결함 있는 단위 중 검출 0건, 과검율 = 결함 없는 단위 중 검출 ≥ 1건, 혼동 = 다른 종류 결함만 있는 단위에 그 종류를 낸 비율.
단위: 프레임(제품 양·불 판정, manifest frame 열) / 패치(모델 입력 타일·패치).
"""
import argparse
import base64
import csv
import datetime as dt
import os
import re
import sys

import numpy as np

TEST_NAMES = {'newtest': '새 기준 test', 'oldtest': '저번 test', 'val': 'val', 'fieldtest': '현장 test'}
# 표본이 적은 클래스 표시: 결함 프레임이 이보다 적으면 AP 가 결함 몇 개에 좌우돼 모델 우열을 가리지 못한다
MIN_FRAMES = 20
COLORS = ['#2878d0', '#7b52ae', '#ea6a35', '#2a9d6f', '#c9a227', '#d0457a', '#5b6b7a']


def tname(t):
    return TEST_NAMES.get(t, t)


def read_csv(path, model):
    if not os.path.exists(path):
        return None
    rows = list(csv.DictReader(open(path, encoding='utf-8')))
    models = sorted({r['model'] for r in rows})
    if model is None:
        if len(models) > 1:
            sys.exit(f'{path}: 모델이 여럿 {models} — "이름=TAG:모델명" 으로 고른다')
        return rows
    sel = [r for r in rows if r['model'] == model]
    if not sel:
        sys.exit(f'{path}: model {model} 없음 (있는 것 {models})')
    return sel


def ckey(c):
    return round(float(c), 3)


class Model:
    def __init__(self, spec, runs, tests):
        if '=' not in spec:
            sys.exit(f'모델 인자는 이름=TAG[:모델명]: {spec}')
        self.name, rest = spec.split('=', 1)
        self.tag, _, sub = rest.partition(':')
        sub = sub or None
        self.weights = ''
        self.d = {}
        for t in tests:
            f = lambda kind: os.path.join(runs, f'{kind}_{t}_{self.tag}.csv')  # noqa: E731
            ev, eva = read_csv(f('eval'), sub), read_csv(f('eval_agn'), sub)
            ra, raa, rac = read_csv(f('rates'), sub), read_csv(f('rates_agn'), sub), read_csv(f('rates_anyclass'), sub)
            missing = [k for k, v in (('eval', ev), ('eval_agn', eva), ('rates', ra), ('rates_agn', raa), ('rates_anyclass', rac))
                       if v is None]
            if len(missing) == 5:
                print(f'경고: {self.name} ({self.tag}) 의 {t} 결과 없음', file=sys.stderr)
            elif missing:
                print(f'경고: {self.name} ({self.tag}) 의 {t} 에 {", ".join(missing)} CSV 없음 — 그 칸은 -', file=sys.stderr)
            self.d[t] = {
                'eval': {r['class']: r for r in ev or []},
                'eval_agn': {r['class']: r for r in eva or []},
                'rates': {(r['level'], r['class'], ckey(r['conf'])): r for r in ra or []},
                'rates_agn': {(r['level'], 'ALL' if r['class'] in ('ALL', 'defect') else r['class'], ckey(r['conf'])): r
                              for r in raa or []},
                'rates_any': {(r['level'], r['class'], ckey(r['conf'])): r for r in rac or []},
            }
            log = os.path.join(runs, f'eval_{t}_{self.tag}.log')
            if not self.weights and os.path.exists(log):
                for ln in open(log, encoding='utf-8'):
                    m = re.match(r'== (\S+): (.+) \(클래스', ln)
                    if m and (sub is None or m.group(1) == sub):
                        self.weights = m.group(2)
                        break

    def ev(self, t, cls, key, agn=False):
        r = self.d[t]['eval_agn' if agn else 'eval'].get(cls)
        return float(r[key]) if r and r.get(key) not in (None, '') else None

    def rate(self, t, kind, level, cls, conf, key):
        r = self.d[t][kind].get((level, cls, ckey(conf)))
        return float(r[key]) if r and r.get(key) not in (None, '') else None

    def sweep(self, t, level):
        """불량 유무 conf 스윕 [(conf, over, miss)] (conf 오름차순)."""
        out = [(k[2], float(r['over']), float(r['miss'])) for k, r in self.d[t]['rates_agn'].items()
               if k[0] == level and k[1] == 'ALL']
        return sorted(out)

    def miss_at_over(self, t, level, over):
        s = self.sweep(t, level)
        if not s:
            return None, False
        o = np.array([x[1] for x in s])[::-1]   # conf 내림차순 → 과검 오름차순
        m = np.array([x[2] for x in s])[::-1]
        return float(np.interp(over, o, m)), not (o.min() <= over <= o.max())


# ---------------------------------------------------------------- 표
def f3(v):
    return '-' if v is None else f'{v:.3f}'


def bold_best(vals, lower):
    """vals: [값 또는 None] → 최고 위치 집합 (모델 2개 이상일 때만)."""
    ok = [v for v in vals if v is not None]
    if len(ok) < 2:
        return set()
    b = min(ok) if lower else max(ok)
    return {i for i, v in enumerate(vals) if v is not None and abs(v - b) < 1e-9}


def column(vals, lower, fmt=f3):
    best = bold_best(vals, lower)
    return [f'**{fmt(v)}**' if i in best else fmt(v) for i, v in enumerate(vals)]


def pair_column(a, b, lower_a, lower_b):
    ca, cb = column(a, lower_a), column(b, lower_b)
    return [f'{x} / {y}' for x, y in zip(ca, cb)]


def table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(r) + ' |' for r in rows]
    return '\n'.join(out)


def transpose(cols):
    return [list(r) for r in zip(*cols)]


def classes_of(models, t):
    for m in models:
        cs = [c for c in m.d[t]['eval'] if c != 'ALL']
        if cs:
            return cs
    for m in models:
        cs = sorted({k[1] for k in m.d[t]['rates'] if k[1] != 'ALL'})
        if cs:
            return cs
    return []


def test_info(models, t):
    for m in models:
        fr = m.d[t]['rates_agn'].get(('frame', 'ALL', 0.3)) or next(
            (r for k, r in m.d[t]['rates_agn'].items() if k[0] == 'frame' and k[1] == 'ALL'), None)
        pa = next((r for k, r in m.d[t]['rates_agn'].items() if k[0] == 'patch' and k[1] == 'ALL'), None)
        if fr and pa:
            return (int(fr['n_pos']), int(fr['n_neg']), int(pa['n_pos']), int(pa['n_neg']))
    return None


# ---------------------------------------------------------------- 그림
def setup_font(plt):
    from matplotlib import font_manager as fm
    fams = {f.name for f in fm.fontManager.ttflist}
    for f in ['Noto Sans CJK KR', 'Noto Sans CJK JP', 'NanumGothic', 'Noto Serif CJK KR']:
        if f in fams:
            plt.rcParams['font.family'] = f
            break
    plt.rcParams['axes.unicode_minus'] = False


def fig_curves(models, tests, conf, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    setup_font(plt)
    panels = [(t, lv) for t in tests for lv in ('frame', 'patch')]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5.0), facecolor='white', squeeze=False)
    for ax, (t, lv) in zip(axes[0], panels):
        xmax = ymax = 0.0
        for i, m in enumerate(models):
            s = m.sweep(t, lv)
            if not s:
                continue
            col = COLORS[i % len(COLORS)]
            ax.plot([o for _, o, _ in s], [mi for _, _, mi in s], color=col, lw=2, label=m.name)
            p = [x for x in s if abs(x[0] - conf) < 1e-6]
            if p:
                ax.plot(p[0][1], p[0][2], 'o', color=col, mec='white', ms=8, zorder=5)
            xmax = max(xmax, max((o for c, o, _ in s if c >= 0.1), default=0))
            ymax = max(ymax, max((mi for c, _, mi in s if c <= 0.6), default=0))
        ax.set_xlim(0, max(0.02, xmax * 1.05))
        ax.set_ylim(0, max(0.05, ymax * 1.05))
        ax.set_xlabel('과검율 (결함 없는 단위 중 검출 ≥1)')
        ax.set_ylabel('미검율 (결함 있는 단위 중 검출 0)')
        ax.set_title(f'{tname(t)} · {"프레임" if lv == "frame" else "패치"}', loc='left', fontweight='bold')
        ax.grid(alpha=0.3)
        for k in ('top', 'right'):
            ax.spines[k].set_visible(False)
    axes[0][0].legend(frameon=False)
    fig.suptitle(f'불량 유무 미검-과검 (conf 스윕, 점 = conf {conf}) — 왼쪽 아래일수록 좋음', x=0.01, ha='left', fontweight='bold')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_bars(models, tests, conf, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    setup_font(plt)
    fig, axes = plt.subplots(1, 2, figsize=(14, 1.2 + 0.4 * len(models) * len(tests)), facecolor='white')
    for ax, key, title in zip(axes, ('miss', 'over'), ('프레임 미검율', '프레임 과검율')):
        labels, vals, cols = [], [], []
        for i, m in enumerate(models):
            for j, t in enumerate(tests):
                labels.append(f'{m.name} · {tname(t)}')
                vals.append(m.rate(t, 'rates_agn', 'frame', 'ALL', conf, key))
                cols.append(COLORS[i % len(COLORS)] + ('ff' if j == 0 else '88'))
        y = np.arange(len(labels))[::-1]
        ax.barh(y, [v or 0.0 for v in vals], color=cols)
        for yy, v in zip(y, vals):
            ax.text(v or 0.0, yy, ' 결과 없음' if v is None else f' {v:.3f}', va='center', fontsize=9)
        ax.set_yticks(y)
        ax.set_yticklabels(labels if key == 'miss' else [''] * len(labels))
        ax.set_xlim(0, max([v for v in vals if v is not None] + [0.01]) * 1.2)
        ax.set_title(f'{title} (conf {conf}, 불량 유무) — 낮을수록 좋음', loc='left', fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        for k in ('top', 'right'):
            ax.spines[k].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('models', nargs='+', help='표시 이름=TAG[:CSV model 이름]')
    ap.add_argument('--tests', nargs='+', default=['newtest', 'oldtest'])
    ap.add_argument('--conf', type=float, default=0.3, help='운영 임계 (rov confidence_threshold)')
    ap.add_argument('--over', type=float, nargs='+', default=[0.02, 0.03, 0.05, 0.10], help='§2 과검 기준')
    ap.add_argument('--sweep', type=float, nargs='+', default=[0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40])
    ap.add_argument('--runs', default=os.path.expanduser('~/jhw/data/SL_defects/runs'))
    ap.add_argument('--out', required=True, help='md 경로')
    ap.add_argument('--title', default=None)
    ap.add_argument('--fig-dir', default=None, help='그림 PNG 저장 폴더 (기본 OUT 옆 fig/)')
    ap.add_argument('--no-fig', action='store_true')
    a = ap.parse_args()

    tests = a.tests
    models = [Model(s, a.runs, tests) for s in a.models]
    C = a.conf
    out_path = os.path.abspath(os.path.expanduser(a.out))
    stem = os.path.splitext(os.path.basename(out_path))[0]
    names = [m.name for m in models]
    L = []
    L.append(f'# {a.title or "결함 모델 비교 — " + " vs ".join(names)}\n')
    L.append(f'작성 {dt.date.today().isoformat()}. `yolo_mask_reviewer/scripts/compare_defect_models.py` 로 만든 표다 '
             f'(CSV 폴더 `{a.runs.replace(os.path.expanduser("~"), "~")}`).\n')
    L.append('## 결론\n\n- (표를 보고 적는다)\n')

    # 비교 조건
    L.append('## 비교 조건\n')
    L.append(table(['모델', 'TAG', '가중치'], [[m.name, f'`{m.tag}`', f'`{m.weights.replace(os.path.expanduser("~"), "~")}`'
                                                if m.weights else '-'] for m in models]))
    rows = []
    for t in tests:
        info = test_info(models, t)
        rows.append([tname(t), f'`{t}`'] + ([f'{info[0]:,} / {info[1]:,}', f'{info[2]:,} / {info[3]:,}'] if info else ['-', '-']))
    L.append('\n' + table(['test', '파일 이름', '프레임 결함 / 무결함', '패치 결함 / 무결함'], rows))
    L.append('\n- 미검율 = 결함 있는 단위 중 검출 0건, 과검율 = 결함 없는 단위 중 검출 ≥ 1건. 불량 유무는 클래스를 묻지 않는다(`--agnostic`).'
             '\n- 굵은 글씨 = 그 열에서 가장 좋은 값.\n')

    fig_refs = {}
    if not a.no_fig:
        fig_dir = os.path.abspath(os.path.expanduser(a.fig_dir or os.path.join(os.path.dirname(out_path), 'fig')))
        os.makedirs(fig_dir, exist_ok=True)
        p_bar, p_cur = os.path.join(fig_dir, f'{stem}_bar.png'), os.path.join(fig_dir, f'{stem}_curves.png')
        fig_bars(models, tests, C, p_bar)
        fig_curves(models, tests, C, p_cur)
        fig_refs = {'fig-bar': p_bar, 'fig-curves': p_cur}

    # §1
    L.append(f'## 1. 요약 (conf {C})\n')
    if fig_refs:
        L.append('![conf 미검·과검][fig-bar]\n')
    cols = [names]
    hdr = ['모델']
    for t in tests:
        hdr += [f'불량 프레임 미검 / 과검 ({tname(t)})', f'종류 무관 AP50 / F1 ({tname(t)})']
        cols.append(pair_column([m.rate(t, 'rates_agn', 'frame', 'ALL', C, 'miss') for m in models],
                                [m.rate(t, 'rates_agn', 'frame', 'ALL', C, 'over') for m in models], True, True))
        cols.append(pair_column([m.ev(t, 'ALL', 'AP50', agn=True) for m in models],
                                [m.ev(t, 'ALL', 'F1', agn=True) for m in models], False, False))
    L.append(table(hdr, transpose(cols)) + '\n')
    L.append('- 모델 우열은 이 표와 §4 의 클래스별 값으로 본다. 4범주 단순 평균은 몇 개 없는 클래스가 같은 비중을 가져 기준으로 쓰지 않는다.\n')

    # §2
    L.append('## 2. 같은 과검에서 미검 (불량 유무)\n')
    if fig_refs:
        L.append('![미검-과검 곡선][fig-curves]\n')
    L.append('conf 를 바꿔 과검을 맞췄을 때의 미검 (conf 스윕 사이 선형 보간, `†` = 스윕(conf 0.05\\~0.95) 범위 밖이라 끝값).\n')
    for lv, lvn in (('frame', '프레임'), ('patch', '패치')):
        hdr, cols = ['모델'], [names]
        for t in tests:
            for o in a.over:
                hdr.append(f'{tname(t)} 과검 {o:g}')
                res = [m.miss_at_over(t, lv, o) for m in models]
                txt = column([r[0] for r in res], True)
                cols.append([s + ('†' if r[1] and r[0] is not None else '') for s, r in zip(txt, res)])
        L.append(f'**{lvn} 단위**\n\n' + table(hdr, transpose(cols)) + '\n')

    # §3
    L.append('## 3. conf 스윕 — 불량 유무 프레임 미검 / 과검\n')
    for t in tests:
        rows = []
        for c in a.sweep:
            rows.append([f'{c:.2f}'] + pair_column([m.rate(t, 'rates_agn', 'frame', 'ALL', c, 'miss') for m in models],
                                                    [m.rate(t, 'rates_agn', 'frame', 'ALL', c, 'over') for m in models], True, True))
        L.append(f'**{tname(t)}**\n\n' + table(['conf'] + names, rows) + '\n')

    # §4
    L.append('## 4. 종류별 AP50 / F1 (F1 은 평가 때 conf 0.3, IoU 0.5)\n')
    for t in tests:
        cls = classes_of(models, t)
        if not cls:
            continue
        n_row = ['인스턴스 수'] + [next((str(m.d[t]['eval'][c]['n_gt']) for m in models if c in m.d[t]['eval']), '-') for c in cls + ['ALL']]
        nf = {c: next((int(r['n_pos']) for m in models for k, r in m.d[t]['rates'].items() if k[0] == 'frame' and k[1] == c), None)
              for c in cls}
        f_row = ['결함 프레임 수'] + ['-' if nf[c] is None else str(nf[c]) for c in cls] + ['']
        low = {c for c in cls if nf[c] is not None and nf[c] < MIN_FRAMES}
        cols = [names]
        for c in cls + ['ALL']:
            p = [m.ev(t, c, 'AP50') for m in models], [m.ev(t, c, 'F1') for m in models]
            cols.append([f'{f3(x)} / {f3(y)}' for x, y in zip(*p)] if c in low or c == 'ALL' else pair_column(*p, False, False))
        L.append(f'**{tname(t)}**\n\n' + table(['모델'] + [c + (' ⚠' if c in low else '') for c in cls] + ['(참고) 단순 평균'],
                                              [n_row, f_row] + transpose(cols)) + '\n')
    L.append(f'- ⚠ = 결함 프레임 {MIN_FRAMES}개 미만. 결함 몇 개에 값이 크게 흔들려 우열 판단에 쓰지 않는다 (굵은 글씨도 없음).\n')

    # §5
    L.append(f'## 5. 종류별 프레임 (conf {C})\n')
    L.append('- 미검(클래스 일치) = 그 종류 결함 프레임에 그 종류 검출 0건. 미검(검출 클래스 무관) = 아무 종류로도 못 잡음.'
             '\n- 과검 = 무결함 프레임에 그 종류 검출. 혼동 = 다른 종류 결함만 있는 프레임에 그 종류를 냄.\n')
    for t in tests:
        cls = classes_of(models, t)
        if not cls:
            continue
        n_row = ['결함 프레임 수', ''] + [next((str(int(r['n_pos'])) for m in models
                                         for r in [m.d[t]['rates'].get(('frame', c, ckey(C)))] if r), '-') for c in cls]
        rows = [n_row]
        for label, kind, key in (('미검 (클래스 일치)', 'rates', 'miss'), ('미검 (검출 클래스 무관)', 'rates_any', 'miss'),
                                 ('과검', 'rates', 'over'), ('혼동', 'rates', 'confuse')):
            cols = [[label] + [''] * (len(models) - 1), names]
            cols += [column([m.rate(t, kind, 'frame', c, C, key) for m in models], True) for c in cls]
            rows += transpose(cols)
        L.append(f'**{tname(t)}**\n\n' + table(['지표', '모델'] + cls, rows) + '\n')

    # 그림 (base64 내장)
    if fig_refs:
        rel = ', '.join(os.path.relpath(p, os.path.dirname(out_path)) for p in fig_refs.values())
        L.append(f'<!-- 그림 원본: {rel} (아래는 base64 내장본) -->\n')
        for k, p in fig_refs.items():
            L.append(f'[{k}]: data:image/png;base64,{base64.b64encode(open(p, "rb").read()).decode()}\n')

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    print('md:', out_path)
    for p in fig_refs.values():
        print('fig:', p)


if __name__ == '__main__':
    main()
