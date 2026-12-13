"""Report figures from the result markdown tables (learning curve; K sweep on the 136 held-out objects)."""
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, 'outputs', 'results_v2')
OUT = os.path.join(os.path.dirname(HERE), 'Reports', 'final', 'figures')
os.makedirs(OUT, exist_ok=True)
# validated categorical slots 1-3 (light surface); aqua is < 3:1 contrast -> every series also has a marker + direct label
COL = {'M_v1': '#2a78d6', 'P_full': '#eb6834', 'P_base_allvox': '#1baf7a'}
MRK = {'M_v1': 'o', 'P_full': 's', 'P_base_allvox': '^'}
NAME = {'M_v1': 'MLP + gate (midterm)', 'P_full': 'proposed head', 'P_base_allvox': 'proposed, pre-registered'}
INK, MUTED, GRID = '#1f1f1e', '#6b6a64', '#e4e3df'
num = r'([+-]?\d+\.\d+)'
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                     'font.family': 'serif'})


def parse_lc(K):
    txt = open(os.path.join(RES, 'learning_curve.md')).read().split(f'## K = {K}')[1].split('## K')[0]
    d = {}
    for line in txt.splitlines():
        m = re.match(rf'\| (\S+) \| [\d.]+ \| (\d+) \| [\d.]+ \| {num} \[{num}, {num}\] \| [\d.]+ \| {num} \[{num}, {num}\] \|', line)
        if m:
            d.setdefault(m[1], []).append(tuple(float(x) for x in m.groups()[1:]))
    return d


def style(ax):
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.axhline(0, color=MUTED, lw=0.8, ls='--')
    ax.set_axisbelow(True)


def learning_curve():
    d = parse_lc(16)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5))
    for ax, j, lab in [(axes[0], 1, r'$\Delta R_w$ vs. consensus ($K{=}16$)'),
                       (axes[1], 4, r'$\Delta$Spearman vs. consensus')]:
        style(ax)
        for m in ['M_v1', 'P_full', 'P_base_allvox']:
            rows = d[m]
            x = [r[0] for r in rows]
            y, lo, hi = [r[j] for r in rows], [r[j + 1] for r in rows], [r[j + 2] for r in rows]
            ax.fill_between(x, lo, hi, color=COL[m], alpha=0.12, lw=0)
            ax.plot(x, y, color=COL[m], lw=2, marker=MRK[m], ms=5, mec='white', mew=1)
        ax.axvline(26, color=MUTED, lw=0.6, ls=':')
        ax.text(27.5, ax.get_ylim()[1] * 0.97, '40-object study\n(~26 train)', color=MUTED, fontsize=6.5, va='top')
        ax.set_xlabel('training objects per fold')
        ax.set_ylabel(lab)
        ax.set_xticks([16, 34, 56, 84, 112])
    # direct labels on the right panel's last points (identity never by colour alone)
    for m, dy in [('M_v1', 0.012), ('P_full', -0.003), ('P_base_allvox', -0.016)]:
        last = d[m][-1]
        axes[1].annotate(NAME[m], (last[0], last[4]), xytext=(4, dy * 400), textcoords='offset points',
                         fontsize=6.5, color=INK, va='center')
    axes[1].set_xlim(10, 150)
    handles = [plt.Line2D([], [], color=COL[m], marker=MRK[m], lw=2, mec='white', label=NAME[m]) for m in COL]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(OUT, 'learning_curve.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(OUT, 'learning_curve.png'), dpi=200, bbox_inches='tight')


def k_sweep():
    txt = open(os.path.join(RES, 'main_P_full', 'report_new136.md')).read()
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    style(ax)
    for i, m in enumerate(['M_v1', 'P_full', 'P_base_allvox']):
        xs, ys, es = [], [], []
        for j, K in enumerate([4, 8, 16]):
            sec = txt.split(f'## K = {K} ')[1].split('## K')[0]
            line = next(l for l in sec.splitlines() if l.startswith(f'| {m}|ens |'))
            dd, lo, hi = map(float, re.search(rf'\| {num} \[{num}, {num}\] \| [\d.]+ \|$', line).groups())
            xs.append(j + (i - 1) * 0.18); ys.append(dd); es.append((dd - lo, hi - dd))
        ax.errorbar(xs, ys, yerr=list(zip(*es)), color=COL[m], marker=MRK[m], ms=5, mec='white', mew=1, lw=0,
                    elinewidth=1.5, capsize=0, label=NAME[m])
    ax.set_xticks([0, 1, 2], ['K = 4', 'K = 8', 'K = 16'])
    ax.set_ylabel(r'$\Delta R_w$ vs. consensus [95% CI]')
    ax.set_ylim(-0.03, 0.26)
    fig.legend(frameon=False, fontsize=6.5, loc='upper center', ncol=2, bbox_to_anchor=(0.55, 1.06))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(os.path.join(OUT, 'k_sweep.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(OUT, 'k_sweep.png'), dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    learning_curve()
    k_sweep()
    print('wrote', OUT)
