"""Figures for the final report (Reports/final/figures/fig_*.pdf).

Numbers are copied from the result summaries under ScaleUp/outputs/results_v2/ (file named next to each block);
the teaser reads per-candidate labels and picks directly from the pooled R_full run.
Run in the trellis environment to render the mesh panels at 1024 px:
    python Reports/final/scripts/make_figures.py
"""
from functools import cached_property, lru_cache
import importlib.util
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.dirname(HERE)
PROJ = os.path.dirname(os.path.dirname(FINAL))
RES = os.path.join(PROJ, 'ScaleUp', 'outputs', 'results_v2')
REN = os.path.join(PROJ, 'FeasibilityCheck', 'outputs', 'eval', 'lowcfg', 'renders')
OUT = os.path.join(FINAL, 'figures')

BLUE, ORANGE, GREEN = '#2a78d6', '#eb6834', '#1baf7a'  # Figure 4 series colors
COL = {'M_v1': BLUE, 'P_full': GREEN, 'P_base_allvox': '#7B61A8', 'R_full': ORANGE,
       'cons': '#8a8984', 'random': '#cfcec9', 'oracle': '#3d3d3a'}
MRK = {'M_v1': 'o', 'P_full': 's', 'P_base_allvox': '^', 'R_full': 'D'}
NAME = {'M_v1': 'MLP', 'P_full': 'SetTF', 'P_base_allvox': 'Set-transformer (consensus base)',
        'R_full': 'RelHead', 'cons': 'consensus', 'random': 'random seed', 'oracle': 'best of 16 (GT)'}
INK, MUTED, GRID = '#1f1f1e', '#6b6a64', '#e4e3df'
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                     'font.family': 'Times New Roman', 'mathtext.fontset': 'custom',
                     'mathtext.rm': 'Times New Roman', 'mathtext.it': 'Times New Roman:italic',
                     'mathtext.bf': 'Times New Roman:bold', 'mathtext.cal': 'Times New Roman:italic',
                     'axes.titlesize': 8, 'axes.titleweight': 'semibold',
                     'axes.titlecolor': INK, 'legend.fontsize': 7.2, 'pdf.fonttype': 42})


def save(fig, name, preview_dpi=240):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + '.pdf'), bbox_inches='tight', pad_inches=0.02)
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=preview_dpi, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def style(ax, zero=True):
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    if zero:
        ax.axhline(0, color=MUTED, lw=0.8, ls='--')


def white_rgb(path):
    im = Image.open(path).convert('RGBA')
    bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(bg, im).convert('RGB'))


def shared_crop(images, padding=0.08):
    """Use one crop for all rear views of an object to preserve relative size."""
    mask = np.logical_or.reduce([np.any(im < 245, axis=2) for im in images])
    ys, xs = np.nonzero(mask)
    side = int(np.ceil(max(np.ptp(xs), np.ptp(ys)) * (1 + 2 * padding)))
    height, width = images[0].shape[:2]
    side = min(side, height, width)
    x = np.clip((xs.min() + xs.max() - side) // 2, 0, width - side)
    y = np.clip((ys.min() + ys.max() - side) // 2, 0, height - side)
    return [im[y:y + side, x:x + side] for im in images]


class ReportRenders:
    """Reproduce the evaluation alignment and camera with a higher render resolution."""

    def __init__(self):
        sys.path.insert(0, os.path.join(PROJ, 'FeasibilityCheck'))
        from pilot.common import GT_DIR, SAMPLES_DIR
        self.gt_dir = GT_DIR
        self.samples = os.path.join(SAMPLES_DIR, 'lowcfg')

    @cached_property
    def renderer(self):
        from pilot.render import Renderer
        return Renderer()

    def input(self, obj):
        return white_rgb(os.path.join(self.gt_dir, obj, 'input.png'))

    @lru_cache
    def rear(self, obj, seed=None):
        from pilot.align import align
        from pilot.meshio import load_npz, load_trellis_glb, normalize_unit_box, sample_surface

        obj_dir = os.path.join(self.gt_dir, obj)
        mesh = load_npz(os.path.join(obj_dir, 'gt_mesh.npz'))
        with open(os.path.join(obj_dir, 'cameras.json')) as f:
            camera = json.load(f)['cameras']['heldout_03']
        if seed is not None:
            seed = int(seed)
            target = sample_surface(mesh.verts, mesh.faces, 4096, seed=1)
            mesh = load_trellis_glb(os.path.join(self.samples, obj, f'seed_{seed:02d}.glb'))
            mesh = mesh.transformed(normalize_unit_box(mesh.verts))
            source = sample_surface(mesh.verts, mesh.faces, 4096, seed=300 + seed)
            mesh = mesh.transformed(align(source, target)['M'])
        rgb, _ = self.renderer.render(mesh, dict(camera, resolution=1024))
        return np.rint(rgb * 255).astype(np.uint8)


# --------------------------------------------------------------------------------------------- teaser
def teaser(renders, obj='michelangelo'):
    d = pd.read_csv(os.path.join(RES, 'pooled_R_full', 'per_pool_metrics.csv'))
    d = d[(d.K == 16) & (d.repeat == 0) & (d.object == obj)]
    q = json.load(open(os.path.join(RES, 'pooled_R_full', 'pools.json')))[obj]['q']

    def idx(method):
        cd = d[d.method == method].cd_sel.iloc[0]
        return int(np.argmin([abs(x - cd) for x in q]))
    selected = idx('R_full|ens')
    # Two flat samples from this pool, including the one selected by consensus.
    seeds = [1, idx('A_cons_v1'), selected]
    images = shared_crop([renders.input(obj)]) + shared_crop([renders.rear(obj, seed) for seed in seeds])
    titles = ['Input image', 'Sampled mesh', 'Sampled mesh', 'Selected mesh']
    fig, axes = plt.subplots(1, 4, figsize=(6.4, 1.65), gridspec_kw={'wspace': 0.12})
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.86)
    for ax, im, title in zip(axes, images, titles):
        colour = ORANGE if title == 'Selected mesh' else INK
        ax.imshow(im, interpolation='none')
        ax.set_title(title, color=colour, fontsize=10, pad=3)
        ax.axis('off')
    axes[-1].add_patch(Rectangle((0.01, 0.01), 0.98, 0.98, transform=axes[-1].transAxes,
                                 fill=False, ec=ORANGE, lw=1.4))
    save(fig, 'fig_teaser', preview_dpi=500)
    return selected


# ------------------------------------------------------------------------- held-out gains, three test sets
# dR_w vs consensus [95% CI]. new136: main_*/report_new136.md; batch 3: B3_SUMMARY.md (B3-confirm);
# all 250: B3_SUMMARY.md "Pooled held-out estimate".
HELD = {
    '136 new objects\n(test set 1)': {
        'M_v1': {4: (0.107, 0.044, 0.165), 8: (0.121, 0.057, 0.188), 16: (0.127, 0.040, 0.215)},
        'P_full': {4: (0.123, 0.041, 0.201), 8: (0.129, 0.051, 0.207), 16: (0.108, 0.024, 0.192)},
        'P_base_allvox': {4: (0.118, 0.039, 0.195), 8: (0.102, 0.020, 0.190), 16: (0.078, -0.004, 0.158)}},
    'batch 3, 114 objects\n(test set 2, confirmatory)': {
        'M_v1': {4: (0.061, -0.037, 0.143), 8: (0.024, -0.057, 0.114), 16: (0.079, -0.002, 0.173)},
        'P_full': {4: (0.099, -0.000, 0.176), 8: (0.090, -0.002, 0.187), 16: (0.119, 0.007, 0.239)},
        'P_base_allvox': {4: (0.105, 0.004, 0.185), 8: (0.102, 0.011, 0.198), 16: (0.136, 0.022, 0.255)}},
    'both test sets,\n250 objects': {
        'M_v1': {4: (0.091, 0.037, 0.139), 8: (0.085, 0.033, 0.140), 16: (0.109, 0.044, 0.174)},
        'P_full': {4: (0.114, 0.050, 0.175), 8: (0.115, 0.050, 0.175), 16: (0.112, 0.043, 0.178)},
        'P_base_allvox': {4: (0.113, 0.050, 0.171), 8: (0.102, 0.035, 0.167), 16: (0.100, 0.030, 0.165)}},
}


def heldout():
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 1.5), sharey=True)
    for ax, (title, dd) in zip(axes, HELD.items()):
        style(ax)
        for i, m in enumerate(['M_v1', 'P_full', 'P_base_allvox']):
            for j, K in enumerate([4, 8, 16]):
                y, lo, hi = dd[m][K]
                x = j + (i - 1) * 0.22
                ax.plot([x, x], [lo, hi], color=COL[m], lw=2, solid_capstyle='round')
                ax.plot(x, y, marker=MRK[m], color=COL[m], ms=5, mec='white', mew=1, ls='none')
        ax.set_xticks([0, 1, 2], ['K = 4', 'K = 8', 'K = 16'])
        ax.set_xlim(-0.55, 2.55)
        ax.set_title(title, pad=3)
    axes[0].set_ylabel('$\\Delta R_w$ vs. consensus [95% CI]')
    lab = dict(NAME, P_base_allvox='SetHead-pre (pre-registered primary at $K{=}16$)')
    handles = [plt.Line2D([], [], color=COL[m], marker=MRK[m], lw=2, mec='white', label=lab[m])
               for m in ['M_v1', 'P_full', 'P_base_allvox']]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout(w_pad=0.6)
    save(fig, 'fig_heldout')


# --------------------------------------------------------------------- pooled learning curve (289 objects)
# RELATION_SUMMARY.md, "Learning curve": (dR_w K=16 [CI], dSpearman K=16 [CI]) vs consensus.
LC_N = [46, 92, 139, 185]
LC = {
    'M_v1': [((-0.011, -0.071, 0.049), (0.077, 0.044, 0.107)), ((0.052, -0.019, 0.133), (0.094, 0.063, 0.126)),
             ((0.074, 0.000, 0.158), (0.100, 0.068, 0.131)), ((0.037, -0.060, 0.137), (0.104, 0.071, 0.136))],
    'P_full': [((0.025, -0.049, 0.089), (0.081, 0.052, 0.110)), ((0.073, -0.005, 0.157), (0.097, 0.067, 0.126)),
               ((0.092, 0.013, 0.176), (0.108, 0.079, 0.136)), ((0.032, -0.047, 0.108), (0.106, 0.075, 0.137))],
    'R_full': [((0.011, -0.050, 0.072), (0.095, 0.062, 0.127)), ((0.132, 0.049, 0.217), (0.139, 0.104, 0.172)),
               ((0.090, 0.013, 0.174), (0.145, 0.108, 0.180)), ((0.094, 0.028, 0.161), (0.143, 0.104, 0.179))],
}


def learning_curve():
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 1.45))
    for ax, j, lab, ttl in [(axes[0], 1, '$\\Delta$Spearman', '(a) ranking quality vs. consensus, $K{=}16$'),
                            (axes[1], 0, '$\\Delta R_w$', '(b) selection gain vs. consensus, $K{=}16$')]:
        ax.set_title(ttl, pad=3)
        style(ax)
        for m in ['M_v1', 'P_full', 'R_full']:
            y = [r[j][0] for r in LC[m]]
            lo, hi = [r[j][1] for r in LC[m]], [r[j][2] for r in LC[m]]
            ax.fill_between(LC_N, lo, hi, color=COL[m], alpha=0.13, lw=0)
            ax.plot(LC_N, y, color=COL[m], lw=2, marker=MRK[m], ms=5, mec='white', mew=1)
        ax.set_xticks(LC_N, [str(n) for n in LC_N])
        ax.set_xlim(36, 196)
        ax.set_xlabel('training objects per fold', labelpad=1)
        ax.set_ylabel(lab)
    handles = [plt.Line2D([], [], color=COL[m], marker=MRK[m], lw=2, mec='white', label=NAME[m])
               for m in ['M_v1', 'P_full', 'R_full']]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.1))
    axes[0].annotate('RelHead', (185, LC['R_full'][-1][1][0]), xytext=(4, 6), textcoords='offset points',
                     fontsize=6.3, color=INK, ha='right')
    fig.tight_layout(w_pad=1.5)
    save(fig, 'fig_learning_curve')


# --------------------------------------------------------------- mesh quality of the selected candidate
# PROJECT_SUMMARY.md 6.8 (mean CD-L2 x1e-4 by category, pooled CV, 289 objects, K = 16) and
# METRICS_SUMMARY.md (gap-weighted recovery per metric).
CAT = {'All': [22.37, 16.80, 15.53, 8.88], 'Symmetric': [11.10, 9.84, 8.54, 5.14],
       'Hidden back': [23.83, 17.36, 15.84, 9.19], 'Thin parts': [31.71, 23.50, 23.00, 12.45]}
REC = {'cons': [0.41, 0.39, 0.39, 0.36, 0.33], 'M_v1': [0.45, 0.44, 0.44, 0.42, 0.42],
       'P_full': [0.44, 0.43, 0.44, 0.42, 0.41], 'R_full': [0.51, 0.48, 0.47, 0.45, 0.43]}
METRICS = ['CD-L2\n(label)', 'CD-L1', 'F-score\n@0.05', 'IoU,\nunseen', 'LPIPS,\nunseen']


def per_object_reduction():
    """CD reductions relative to each object's pool mean, averaged over CV repeats at K = 16."""
    out = {}
    for key, run, meth in [('cons', 'pooled_R_full', 'A_cons_v1'), ('M_v1', 'pooled_M_v1', 'M_v1|ens'),
                           ('P_full', 'pooled_P_full', 'P_full|ens'),
                           ('R_full', 'pooled_R_full', 'R_full|ens'), ('oracle', 'pooled_R_full', 'oracle')]:
        d = pd.read_csv(os.path.join(RES, run, 'per_pool_metrics.csv'))
        d = d[(d.K == 16) & (d.method == meth)]
        g = d.groupby('object').agg(sel=('cd_sel', 'mean'), mean=('cd_mean', 'first'))
        out[key] = 100 * (1 - g.sel / g['mean']).values
    return out


def quality():
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.30), gridspec_kw={'width_ratios': [1, 1.15]})
    ax = axes[0]
    style(ax, zero=False)
    series = ['random', 'cons', 'R_full', 'oracle']
    w = 0.2
    for i, key in enumerate(series):
        positions = np.arange(len(CAT)) + (i - 1.5) * w
        values = [row[i] for row in CAT.values()]
        ax.bar(positions, values, w, color=COL[key], ec='white', lw=0.65)
        if key == 'R_full':
            for x, value, group in zip(positions, values, CAT.values()):
                # Clear the adjacent bars while keeping the label close to RelHead.
                adjacent_top = max(group[i - 1:i + 2])
                ax.annotate(f'{value:.1f}', (x, adjacent_top), xytext=(0, 3),
                            textcoords='offset points', ha='center', va='bottom',
                            fontsize=7, fontweight='bold', color='#a43c15')
    ax.set_xticks(range(len(CAT)), list(CAT), fontsize=7.5)
    ax.tick_params(axis='x', length=0)
    ax.set_ylabel('Mean CD-L2 ($\\times10^{-4}$)')
    ax.set_title('(a) Mean error by object category', pad=6)
    ax.set_ylim(0, 36)
    ax.set_yticks([0, 10, 20, 30])

    ax = axes[1]
    style(ax, zero=False)
    red = per_object_reduction()
    styles = {'cons': ('-', 1.4), 'M_v1': ('-.', 1.4), 'P_full': (':', 1.75),
              'R_full': ('-', 2.0), 'oracle': ('--', 1.15)}
    ax.axvspan(-60, 0, color=INK, alpha=0.045, lw=0, zorder=0)
    ax.axvline(0, color=MUTED, lw=0.75, ls='--', zorder=1)
    handles = [Patch(facecolor=COL['random'], label='Random seed')]
    for key in styles:
        r = np.sort(red[key])
        ls, lw = styles[key]
        (line,) = ax.step(np.r_[min(-60, r[0] - 1), r, 100],
                          np.r_[0, 100 * np.arange(1, r.size + 1) / r.size, 100],
                          where='post', color=COL[key], lw=lw, ls=ls,
                          label='Consensus' if key == 'cons' else NAME[key])
        handles.append(line)

    worse = {key: 100 * (red[key] < 0).mean() for key in ('cons', 'R_full')}
    for key, value in worse.items():
        ax.plot(0, value, marker='o', ms=4.5, color=COL[key], mec='white', mew=0.6, zorder=5)
    ax.text(-55, 66, 'Worse than random', fontsize=7.5, fontweight='bold', color=INK, va='top')
    ax.text(-55, 57, f"Consensus  {worse['cons']:.0f}%\nRelHead  {worse['R_full']:.0f}%",
            fontsize=7.3, linespacing=1.25, color=INK, va='top')
    ax.set_xlim(-60, 100)
    ax.set_ylim(0, 104)
    ax.set_xticks([-50, -25, 0, 25, 50, 75, 100])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel('Error reduction vs. random seed (%)', labelpad=2)
    ax.set_ylabel('Objects at or below threshold (%)')
    ax.set_title('(b) Distribution of per-object gains', pad=6)
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 1), handlelength=2, columnspacing=1.55, fontsize=7.7)
    fig.tight_layout(rect=(0, 0, 1, 0.89), w_pad=1.5)
    save(fig, 'fig_quality')


def cascade_cost():
    """Plot the bake-inclusive comparison using the cascade summary's cost model."""
    script = os.path.join(PROJ, 'ScaleUp', 'scripts', '15_cascade_summary.py')
    spec = importlib.util.spec_from_file_location('cascade_summary', script)
    summary = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(summary)

    errors, _ = summary.load()
    with open(os.path.join(summary.CD, 'stage_times.json')) as stages:
        with open(os.path.join(summary.CD, 'feature_times.json')) as features:
            cost, _, _ = summary.costs(json.load(stages), json.load(features))

    fig, ax = plt.subplots(figsize=(5.4, 2.45))
    style(ax, zero=False)
    for name, color, marker, policies, symbol, offset in [
        ('Full best-of-$K$', BLUE, 'o', [('random', 1, 1)] + [('full_bestof', k, k) for k in (2, 4, 8, 16)],
         'K', (0, 7)),
        ('Cascade $16 \\to m$, all-pairs alignment', ORANGE, 's', [('cascade_R', 16, m) for m in (1, 2, 4)],
         'm', (0, -8)),
    ]:
        times = [cost(*policy) for policy in policies]
        cd = [errors[f'{policy}|{n}|{m}'].mean() * summary.S for policy, n, m in policies]
        ax.plot(times, cd, color=color, marker=marker, markersize=6, mec='white', mew=0.8, lw=2, label=name)
        for index, ((_, _, m), time, error) in enumerate(zip(policies, times, cd)):
            label = f'${symbol}={m}$'
            label_offset, alignment = offset, 'center'
            if index == len(policies) - 1:
                label += f'\n{time:.0f} s'
                if symbol == 'm':
                    label_offset, alignment = (7, 0), 'left'
            ax.annotate(label, (time, error), xytext=label_offset, textcoords='offset points',
                        ha=alignment, va='bottom' if label_offset[1] > 0 else 'top',
                        color=INK, fontsize=8)

    ax.set_xscale('log', base=2)
    ticks = [32, 64, 128, 256, 512]
    ax.set_xticks(ticks, labels=[str(tick) for tick in ticks])
    ax.set_xlim(25, 650)
    ax.set_ylim(11.4, 23.0)
    ax.set_yticks([12, 14, 16, 18, 20, 22])
    ax.set_xlabel('Time per object, including texture baking (s, log scale)')
    ax.set_ylabel(r'Mean CD-L2 ($\times 10^{-4}$)')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.19), ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, 'fig_cascade_cost')


# ------------------------------------------------- qualitative, compact (selection rule of 19_qualitative.py)
def qualitative(renders):
    import glob
    ev = pd.read_csv(os.path.join(os.path.dirname(REN), 'results.csv'))
    cd = ev.pivot(index='object', columns='seed', values='cd_l2')
    cat = ev.drop_duplicates('object').set_index('object').category
    rows = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(RES, 'cascade', 'picks', 'rows_r0_f*.csv'))])
    pick = lambda p, N, m: rows[(rows.policy == p) & (rows.N == N) & (rows.m == m)].set_index('object').sel_ids  # noqa
    casc = pick('cascade_R', 16, 4).astype(int)
    objs = sorted(casc.index)
    med = {o: int(np.argsort(cd.loc[o].values)[7]) for o in objs}
    rel = pd.Series({o: 1 - cd.loc[o, casc[o]] / cd.loc[o, med[o]] for o in objs})
    chosen = []
    for c in ['hidden_back', 'symmetric', 'thin_parts']:
        r = rel[[o for o in objs if cat[o] == c]].sort_values()
        chosen.append((r.index[int(round(0.9 * (len(r) - 1)))], c.replace('_', '-') + ', strong case'))
    r = rel.sort_values()
    chosen.append((r.index[len(r) // 2], 'median case'))

    cols = ['Input image', 'Typical sample', 'Cascade 16→4', 'Oracle pick', 'Ground truth']
    fig, axes = plt.subplots(len(chosen), len(cols) + 1, figsize=(5.9, 3.15),
                             gridspec_kw={'width_ratios': [0.92] + [1] * len(cols),
                                          'wspace': 0.03, 'hspace': 0.27})
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.05)
    for a in axes.ravel():
        a.axis('off')
    for n, (o, _) in enumerate(chosen):
        seeds = [None, med[o], casc[o], int(cd.loc[o].values.argmin()), None]
        imgs = shared_crop([renders.input(o)]) + shared_crop([renders.rear(o, s) for s in seeds[1:]])
        for j, im in enumerate(imgs):
            ax = axes[n, j + 1]
            ax.imshow(im, interpolation='none')
            if seeds[j] is not None:
                ax.text(0.5, -0.04, f'{cd.loc[o, seeds[j]] * 1e4:.1f}', transform=ax.transAxes, ha='center',
                        va='top', fontsize=7, color=INK, fontweight='bold' if j == 2 else 'normal')
            if n == 0:
                ax.set_title(cols[j], fontsize=8.5, color=ORANGE if j == 2 else INK, pad=3)
        axes[n, 0].text(0.97, 0.5, o.replace('_', ' ').capitalize(), transform=axes[n, 0].transAxes,
                        ha='right', va='center', fontsize=8.1, color=INK)
    save(fig, 'fig_qualitative', preview_dpi=500)
    return chosen


# ----------------------------------------------------------------- training curves (scripts/loss_curves.py)
def loss_curves():
    path = os.path.join(FINAL, 'data', 'loss_curves.json')
    if not os.path.exists(path):
        print('no', path)
        return None
    runs = json.load(open(path))['runs']
    fig, (train_ax, val_ax) = plt.subplots(1, 2, figsize=(6.75, 1.85))
    train_end, val_end = 1000, 400
    minimum_label_offsets = {'M_v1': (0, 10), 'P_full': (3, -9), 'R_full': (-3, -9)}
    stats = {}

    def smooth(v, w=5):
        return np.array([np.convolve(np.pad(x, (w // 2, w // 2), mode='edge'), np.ones(w) / w, mode='valid')
                         for x in v])

    for m in ['M_v1', 'P_full', 'R_full']:
        rs = [r for r in runs if r['config'] == m]
        if not rs:
            continue
        tl = np.array([r['train_loss'] for r in rs])
        w = 25
        sm = np.array([np.convolve(t, np.ones(w) / w, mode='valid') for t in tl])
        xs = np.arange(w, tl.shape[1] + 1)
        train_mean, train_sd = sm.mean(0), sm.std(0)
        early_train = xs <= train_end
        train_ax.fill_between(xs[early_train], (train_mean - train_sd)[early_train],
                              (train_mean + train_sd)[early_train], color=COL[m], alpha=0.15, lw=0)
        train_ax.plot(xs[early_train], train_mean[early_train], color=COL[m], lw=1.6)
        es = np.array(rs[0]['eval_step'])[1:]          # drop the untrained step-0 evaluation
        validation = smooth(np.array([r['val_loss'] for r in rs])[:, 1:])
        vl, val_sd = validation.mean(0), validation.std(0)
        early_val = es <= val_end
        val_ax.fill_between(es[early_val], (vl - val_sd)[early_val], (vl + val_sd)[early_val],
                            color=COL[m], alpha=0.13, lw=0)
        val_ax.plot(es[early_val], vl[early_val], color=COL[m], lw=1.6)
        minimum = int(vl.argmin())
        step = es[minimum]
        val_ax.plot(step, vl[minimum], marker=MRK[m], color=COL[m], ms=5.5, mec='white', mew=0.8, zorder=5,
                    scalex=False, scaley=False)
        val_ax.annotate(f'{step}', (step, vl[minimum]), xytext=minimum_label_offsets[m],
                        textcoords='offset points', ha='center', va='center', fontsize=7, color=INK)

        vs = smooth(np.array([r['val_score'] for r in rs])[:, 1:]).mean(0)
        best = int(np.median([r['best_step'] for r in rs]))
        bi = int(np.argmin(abs(es - best)))
        stats[m] = dict(params=rs[0]['n_params'], best_step_median=best,
                        best_val_mean=float(np.mean([r['best_val'] for r in rs])),
                        stop_median=int(np.median([r['stop_step'] for r in rs])),
                        final_train=float(train_mean[-1]), min_val_loss=float(vl[minimum]),
                        min_val_loss_step=int(step), final_val_loss=float(vl[-1]),
                        val_score_at_best=float(vs[bi]), final_val_score=float(vs[-1]))
    for ax, title, end in [(train_ax, '(a) training loss', train_end), (val_ax, '(b) validation loss', val_end)]:
        style(ax, zero=False)
        ax.set_title(title, pad=3)
        ax.set_xlabel('training step', labelpad=1)
        ax.set_xlim(0, end)
        ax.set_xticks(np.linspace(0, end, 5))
    val_ax.margins(y=0.13)
    train_ax.axhline(np.log(2), color=MUTED, lw=0.7, ls=':')
    train_ax.text(train_end - 10, np.log(2) + 0.004, 'chance (ln 2)', ha='right', va='bottom',
                  fontsize=6.5, color=MUTED)
    handles = [plt.Line2D([], [], color=COL[m], marker=MRK[m], lw=1.6, mec='white', label=NAME[m])
               for m in ['M_v1', 'P_full', 'R_full']]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout(w_pad=1.0)
    save(fig, 'fig_loss_curves')
    json.dump(stats, open(os.path.join(FINAL, 'data', 'loss_curve_stats.json'), 'w'), indent=1)
    return stats


if __name__ == '__main__':
    renders = ReportRenders()
    print('teaser selected seed', teaser(renders), flush=True)
    heldout()
    learning_curve()
    quality()
    cascade_cost()
    print('qualitative', qualitative(renders))
    print('loss curves', loss_curves())
    print('written to', OUT)
