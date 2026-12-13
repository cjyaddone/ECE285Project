"""Tables and figures from a results run (outputs/results/<tag>) -> outputs/results/<tag>/report/ and figures/.

Tables (markdown): main comparison (Exp 2), paired comparisons (Q1-Q3), view aggregation ablation (Exp 4),
K-sweep, per-object metrics, feature-quality correlations (Exp 1), pose validation summary.
Figures: Exp-1 correlation heatmap + scatter, loss curves, predicted-vs-true rank, gate weights, qualitative grids.
All numbers are computed from the saved per-pool metrics; nothing is typed in by hand.
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FC = os.path.join(os.path.dirname(HERE), 'FeasibilityCheck')
sys.path[:0] = [FC, HERE]
from ranker.features import CAND_NAMES, handcrafted_scores, pool_features  # noqa: E402
from ranker.metrics import aggregate, paired_diff  # noqa: E402

GRAY, BLUE, ORANGE, AQUA, YELLOW, MAGENTA = '#8a8984', '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4'
INK, INK2 = '#0b0b0b', '#52514e'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#b5b4ae', 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e5e0', 'grid.linewidth': 0.6, 'savefig.dpi': 160,
                     'figure.facecolor': 'white'})

LABEL = {
    'random': 'Random', 'oracle': 'Oracle (GT, eval only)',
    'A_fid_iou': 'A: input-view silhouette IoU', 'A_fid_lpips': 'A: input-view LPIPS',
    'A_fid_ranksum': 'A: fidelity rank-sum (IoU+LPIPS)', 'A_cons3d': 'A: 3D consensus (medoid CD)',
    'A_cons_uniform': 'A: multi-view consensus, uniform', 'A_cons_invunc': 'A: multi-view consensus, inv.-uncertainty',
    'A_fid+cons_uniform': 'A: fidelity + uniform consensus', 'A_fid+cons_invunc': 'A: fidelity + inv.-unc. consensus',
    'A_fid+cons3d+invunc': 'A: fidelity + 3D + inv.-unc. consensus',
    'B_mlp': 'B: MLP ranker', 'B+_mlp_zscore': 'B+: MLP + within-pool z-scores', 'C_attn': 'C: cross-sample attention',
    'D_attn_gate': 'D: attention + learned gate',
    'E4_mlp_uniform': 'MLP, uniform view weights', 'E4_mlp_invunc': 'MLP, fixed inv.-unc. weights',
    'E4_mlp_gate': 'MLP, learned gate (no attention)', 'E4_attn_uniform': 'Attention, uniform view weights',
    'E4_attn_invunc': 'Attention, fixed inv.-unc. weights',
}
MAIN = ['random', 'A_fid_iou', 'A_fid_lpips', 'A_fid_ranksum', 'A_cons3d', 'A_cons_uniform', 'A_cons_invunc',
        'A_fid+cons_uniform', 'A_fid+cons_invunc', 'A_fid+cons3d+invunc', 'B_mlp', 'B+_mlp_zscore', 'C_attn',
        'D_attn_gate', 'oracle']
E4 = ['E4_mlp_uniform', 'E4_mlp_invunc', 'E4_mlp_gate', 'E4_attn_uniform', 'E4_attn_invunc', 'D_attn_gate']


def load_rows(rdir):
    rows = list(csv.DictReader(open(os.path.join(rdir, 'per_pool_metrics.csv'))))
    num = ['cd_sel', 'cd_mean', 'cd_best', 'regret', 'gain', 'gap', 'R', 'spearman', 'pair_acc', 'top1']
    for r in rows:
        for k in num:
            r[k] = float(r[k]) if r[k] not in ('', 'nan') else np.nan
        r['K'], r['seed'], r['subset'] = int(r['K']), int(r['seed']), int(r['subset'])
    return rows


def per_object(rows, method, K):
    """Average over seeds and subsets -> one metric dict per object (objects in sorted order)."""
    acc = defaultdict(list)
    for r in rows:
        if r['method'] == method and r['K'] == K:
            acc[r['object']].append(r)
    out = []
    for o in sorted(acc):
        rs = acc[o]
        d = {k: float(np.nanmean([x[k] for x in rs])) for k in
             ['cd_sel', 'cd_mean', 'cd_best', 'regret', 'gain', 'gap', 'spearman', 'pair_acc', 'top1']}
        d['R'] = d['gain'] / d['gap'] if d['gap'] > 0 else np.nan
        d.update(object=o, category=rs[0]['category'])
        out.append(d)
    return out


def random_rows(rows, K):
    base = per_object(rows, 'oracle', K)
    return [dict(b, cd_sel=b['cd_mean'], regret=b['cd_mean'] - b['cd_best'], gain=0.0, R=0.0, spearman=0.0,
                 pair_acc=0.5, top1=1.0 / K) for b in base]


def method_rows(rows, m, K):
    return random_rows(rows, K) if m == 'random' else per_object(rows, m, K)


def seed_spread(rows, m, K):
    """Std over head seeds of the gap-weighted recovery (learned models)."""
    seeds = sorted({r['seed'] for r in rows if r['method'] == m})
    if len(seeds) < 2:
        return np.nan
    vals = []
    for s in seeds:
        rs = [r for r in rows if r['method'] == m and r['K'] == K and r['seed'] == s]
        vals.append(np.nansum([r['gain'] for r in rs]) / np.nansum([r['gap'] for r in rs]))
    return float(np.std(vals))


def fmt_ci(a, k, p=2):
    lo, hi = a[k + '_ci']
    return f"{a[k]:.{p}f} [{lo:.{p}f}, {hi:.{p}f}]"


def main_table(rows, methods, K, title):
    L = [f'### {title} (K = {K}, {len(method_rows(rows, "oracle", K))} test objects)', '',
         '| selector | CD-L2 sel. (1e-4) | regret (1e-4) | gap recovered R_w [95% CI] | median R | '
         'Spearman [95% CI] | pair acc. | top-1 | seed std R_w |', '|---|---|---|---|---|---|---|---|---|']
    for m in methods:
        pr = method_rows(rows, m, K)
        if not pr:
            continue
        a = aggregate(pr, n_boot=5000)
        rw = f"{a['R_w']:.2f} [{a['R_w_ci'][0]:.2f}, {a['R_w_ci'][1]:.2f}]"
        ss = seed_spread(rows, m, K)
        L.append(f"| {LABEL.get(m, m)} | {a['cd_sel'] * 1e4:.2f} | {a['regret'] * 1e4:.2f} | {rw} | "
                 f"{a['R_med']:.2f} | {fmt_ci(a, 'spearman')} | {a['pair_acc']:.3f} | {a['top1']:.2f} | "
                 f"{'' if np.isnan(ss) else f'{ss:.2f}'} |")
    return L


def paired_table(rows, pairs, K):
    L = ['| comparison | dR_w [95% CI] | P(d<=0) | dSpearman [95% CI] | P(d<=0) | d regret (1e-4) |',
         '|---|---|---|---|---|---|']
    for a, b in pairs:
        ra, rb = method_rows(rows, a, K), method_rows(rows, b, K)
        if not ra or not rb:
            continue
        d1, c1, p1 = paired_diff(ra, rb, 'R_w')
        d2, c2, p2 = paired_diff(ra, rb, 'spearman')
        d3 = np.mean([x['regret'] for x in ra]) - np.mean([x['regret'] for x in rb])
        L.append(f"| {LABEL.get(a, a)} - {LABEL.get(b, b)} | {d1:+.2f} [{c1[0]:+.2f}, {c1[1]:+.2f}] | {p1:.2f} | "
                 f"{d2:+.3f} [{c2[0]:+.3f}, {c2[1]:+.3f}] | {p2:.2f} | {d3 * 1e4:+.2f} |")
    return L


def best_A(rows, K=16):
    cands = [m for m in MAIN if m.startswith('A_')]
    return max(cands, key=lambda m: aggregate(method_rows(rows, m, K), n_boot=10)['R_w'])


# ---------------------------------------------------------------- Exp 1: feature-quality correlation
def exp1(pools, cond, figdir):
    feats, names = [], None
    per_obj = {}
    for o, info in pools.items():
        f = dict(np.load(os.path.join(HERE, 'outputs', 'features', cond, f'{o}.npz')))
        pf = pool_features(f)
        q = np.array(info['q'])
        vn = [str(v) for v in f['view_names']]
        cols = {'in_iou (+)': pf['cand'][:, 0], 'in_lpips (-)': pf['cand'][:, 1], 'cd3d consensus (-)': pf['cand'][:, 2]}
        for vi, v in enumerate(vn):
            cols[f'sil_dis {v}'] = pf['view'][:, vi, 0]
        for vi, v in enumerate(vn):
            cols[f'dep_dis {v}'] = pf['view'][:, vi, 1]
        hs = handcrafted_scores(pf)
        cols['cons uniform (-)'] = -hs['cons_uniform']
        cols['cons inv.-unc. (-)'] = -hs['cons_invunc']
        names = list(cols)
        # Spearman(feature, CD): positive = feature grows with error
        per_obj[o] = [spearmanr(cols[n], q)[0] for n in names]
    objs = sorted(per_obj, key=lambda o: (pools[o]['category'], o))
    M = np.array([per_obj[o] for o in objs])
    fig, ax = plt.subplots(figsize=(11, 0.22 * len(objs) + 1.8))
    im = ax.imshow(M, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    ax.set_xticks(range(len(names)), names, rotation=70, ha='right', fontsize=7)
    ax.set_yticks(range(len(objs)), [f"{o} ({pools[o]['category'][:4]})" for o in objs], fontsize=7)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cb.set_label('Spearman(feature, GT CD-L2)')
    ax.set_title('Exp 1: within-pool rank correlation of each GT-free feature with true geometric error\n'
                 'red = feature increases with error (good for a discrepancy), blue = decreases', fontsize=9,
                 color=INK, loc='left')
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, 'exp1_feature_correlation.png'))
    plt.close(fig)
    mean = np.nanmean(M, 0)
    pos = (M > 0).mean(0)
    table = ['| feature | mean Spearman with CD | median | frac. objects > 0 |', '|---|---|---|---|']
    for n, m, md, p in zip(names, mean, np.nanmedian(M, 0), pos):
        table.append(f'| {n} | {m:+.3f} | {md:+.3f} | {p:.2f} |')
    ci = names.index('cons inv.-unc. (-)')
    return table, {o: per_obj[o][ci] for o in objs}


def exp1_scatter(pools, cond, figdir, rho_cons):
    objs = sorted(pools, key=lambda o: rho_cons[o])
    pick = objs[-3:][::-1] + objs[:3]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    for ax, o in zip(axes.ravel(), pick):
        f = dict(np.load(os.path.join(HERE, 'outputs', 'features', cond, f'{o}.npz')))
        hs = handcrafted_scores(pool_features(f))
        q = np.array(pools[o]['q'])
        x = -hs['cons_invunc']
        ax.scatter(x, q * 1e4, s=22, color=BLUE, edgecolor='white', linewidth=0.8, zorder=3)
        k = int(np.argmax(hs['cons_invunc']))
        ax.scatter([x[k]], [q[k] * 1e4], s=60, facecolor='none', edgecolor=ORANGE, linewidth=1.6, zorder=4,
                   label='selected by consensus')
        kb = int(np.argmin(q))
        ax.scatter([x[kb]], [q[kb] * 1e4], s=60, marker='s', facecolor='none', edgecolor=AQUA, linewidth=1.6,
                   zorder=4, label='oracle best')
        ax.set_title(f"{o} ({pools[o]['category']}), rho = {rho_cons[o]:+.2f}", fontsize=9, color=INK, loc='left')
        ax.set_xlabel('inv.-uncertainty consensus discrepancy (GT-free)')
        ax.set_ylabel('GT CD-L2 (1e-4)')
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle('Exp 1: consensus discrepancy vs true error - 3 best (top) and 3 worst (bottom) objects',
                 fontsize=10, color=INK, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, 'exp1_consensus_scatter.png'))
    plt.close(fig)


# ---------------------------------------------------------------- training curves
def loss_curves(rdir, figdir):
    logs = json.load(open(os.path.join(rdir, 'train_logs.json')))
    models = ['B_mlp', 'C_attn', 'D_attn_gate']
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for ax, m in zip(axes, models):
        for l in [x for x in logs if x['model'] == m]:
            c = np.array(l['curve'])
            if not len(c):
                continue
            ax.plot(c[:, 0], c[:, 1], color=BLUE, lw=1, alpha=0.35)
            ax.plot(c[:, 0], c[:, 2], color=ORANGE, lw=1, alpha=0.35)
        ax.plot([], [], color=BLUE, lw=2, label='train loss (full pools)')
        ax.plot([], [], color=ORANGE, lw=2, label='validation loss (held-out objects)')
        ax.set_title(LABEL[m], fontsize=9, color=INK, loc='left')
        ax.set_xlabel('step')
    axes[0].set_ylabel('pairwise logistic loss')
    axes[0].axhline(np.log(2), color=GRAY, lw=1, ls='--')
    axes[0].text(5, np.log(2) + 0.01, 'chance (log 2)', fontsize=7, color=INK2)
    axes[0].legend(fontsize=7, frameon=False, loc='lower left')
    fig.suptitle('Training / validation loss, every fold x seed (one line each); curves end at early stopping',
                 fontsize=10, color=INK, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, 'loss_curves.png'))
    plt.close(fig)
    lines = ['| model | params | stop step (median) | best val. Spearman (mean) |', '|---|---|---|---|']
    for m in sorted({l['model'] for l in logs}):
        ls = [l for l in logs if l['model'] == m]
        lines.append(f"| {LABEL.get(m, m)} | {ls[0]['n_params']} | {np.median([l['stopped_step'] for l in ls]):.0f} | "
                     f"{np.mean([l['best_val_spearman'] for l in ls]):.3f} |")
    return lines


# ---------------------------------------------------------------- rank plots
def rank_plots(rdir, pools, figdir, methods):
    sc = np.load(os.path.join(rdir, 'test_scores.npz'))
    objs = sorted(pools, key=lambda o: (pools[o]['category'], o))
    n = len(objs)
    cols = 8
    rws = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rws, cols, figsize=(1.6 * cols, 1.7 * rws), sharex=True, sharey=True)
    colors = [GRAY, AQUA]
    for ax, o in zip(axes.ravel(), objs):
        q = np.array(pools[o]['q'])
        tr = np.argsort(np.argsort(q))
        for c, m in zip(colors, methods):
            keys = [k for k in sc.files if k.startswith(m + '|') and k.endswith('|' + o)]
            if not keys:
                continue
            s = np.mean([np.argsort(np.argsort(-sc[k])) for k in keys], 0)  # mean predicted rank over seeds
            ax.scatter(tr, s, s=7, color=c, edgecolor='none', alpha=0.9)
        ax.plot([0, 15], [0, 15], color='#d0cfc9', lw=0.8, zorder=0)
        ax.set_title(o, fontsize=7, color=INK, pad=2)
        ax.tick_params(labelsize=6)
    for ax in axes.ravel()[n:]:
        ax.axis('off')
    fig.supxlabel('true rank (0 = lowest CD)', fontsize=8, color=INK2)
    fig.supylabel('predicted rank (0 = selected)', fontsize=8, color=INK2)
    h = [plt.Line2D([], [], marker='o', ls='', color=c, label=LABEL[m]) for c, m in zip(colors, methods)]
    fig.legend(handles=h, loc='upper right', fontsize=7, frameon=False, ncol=2)
    fig.suptitle('Predicted vs true rank on held-out objects (K = 16)', fontsize=10, color=INK, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(figdir, 'rank_pred_vs_true.png'))
    plt.close(fig)


# ---------------------------------------------------------------- gate weights
def gate_plots(rdir, pools, cond, figdir, model='D_attn_gate'):
    g = np.load(os.path.join(rdir, 'gate_weights.npz'))
    keys = [k for k in g.files if k.startswith(model + '|')]
    if not keys:
        return []
    objs = sorted(pools, key=lambda o: (pools[o]['category'], o))
    vn = None
    W, U, rows_kv = [], [], []
    for o in objs:
        f = dict(np.load(os.path.join(HERE, 'outputs', 'features', cond, f'{o}.npz')))
        vn = [str(v) for v in f['view_names']]
        pf = pool_features(f)
        ws = np.stack([g[k] for k in keys if k.endswith('|' + o)])          # [seeds,K,V]
        W.append(ws.mean((0, 1)))
        u = 0.5 * (pf['U_sil'] / pf['U_sil'].mean() + pf['U_dep'] / pf['U_dep'].mean())
        U.append(u)
        for s in range(ws.shape[0]):
            for k in range(ws.shape[1]):
                rows_kv.append((spearmanr(ws[s, k], u)[0], spearmanr(ws[s, k], pf['view'][k, :, 0])[0]))
    W, U = np.array(W), np.array(U)
    fig, axes = plt.subplots(1, 3, figsize=(12, 0.2 * len(objs) + 2.2), gridspec_kw={'width_ratios': [1, 1, 0.9]})
    for ax, M, t, cm in [(axes[0], W, 'learned gate weight (mean over candidates, seeds)', 'Blues'),
                         (axes[1], U, 'view disagreement U_v (pool-normalised)', 'Oranges')]:
        im = ax.imshow(M, cmap=cm, aspect='auto')
        ax.set_xticks(range(len(vn)), vn, rotation=60, ha='right', fontsize=7)
        ax.set_yticks(range(len(objs)), objs, fontsize=7)
        ax.grid(False)
        ax.set_title(t, fontsize=9, color=INK, loc='left')
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.01)
    r = np.array([spearmanr(W[i], U[i])[0] for i in range(len(objs))])
    ax = axes[2]
    ax.barh(range(len(objs)), r, color=[ORANGE if x > 0 else BLUE for x in r], height=0.7)
    ax.set_yticks(range(len(objs)), objs, fontsize=7)
    ax.invert_yaxis()
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.set_xlim(-1, 1)
    ax.set_title('Spearman(gate weight, U_v) per object\norange = emphasises uncertain views', fontsize=9,
                 color=INK, loc='left')
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, 'gate_weights.png'))
    plt.close(fig)
    rk = np.array(rows_kv)
    view_mean = W.mean(0)
    lines = [f'- Gate weight per view, mean over objects: ' + ', '.join(f'{v} {w:.3f}' for v, w in zip(vn, view_mean)),
             f'- Uniform weight would be {1 / len(vn):.3f}; max/min mean view weight ratio {view_mean.max() / view_mean.min():.2f}',
             f'- Object-level Spearman(mean gate weight, U_v): mean {np.nanmean(r):+.2f}; positive (emphasises '
             f'uncertain views) on {np.mean(r > 0):.0%} of objects',
             f'- Candidate-level Spearman(w_kv, U_v): mean {np.nanmean(rk[:, 0]):+.2f}; '
             f'Spearman(w_kv, own sil. discrepancy): mean {np.nanmean(rk[:, 1]):+.2f}',
             f'- Mean normalised entropy of w_k: {np.mean(-(W * np.log(W)).sum(1) / np.log(len(vn))):.3f} (1 = uniform)']
    return lines


# ---------------------------------------------------------------- qualitative
def qualitative(rdir, pools, cond, figdir, rows, a_method, d_method='D_attn_gate'):
    sc = np.load(os.path.join(rdir, 'test_scores.npz'))
    dR = {}
    for o in pools:
        q = np.array(pools[o]['q'])
        kd = [k for k in sc.files if k.startswith(d_method + '|') and k.endswith('|' + o)]
        if not kd:
            continue
        sd = np.mean([np.argsort(np.argsort(sc[k])) for k in kd], 0)
        f = dict(np.load(os.path.join(HERE, 'outputs', 'features', cond, f'{o}.npz')))
        sa = handcrafted_scores(pool_features(f))[a_method[2:]]
        gap = q.mean() - q.min()
        dR[o] = ((q.mean() - q[int(np.argmax(sd))]) / gap, (q.mean() - q[int(np.argmax(sa))]) / gap, sd, sa)
    if not dR:
        return []
    order = sorted(dR, key=lambda o: dR[o][0])
    picks = [('success', order[-1]), ('success', order[-2]), ('failure', order[0]), ('failure', order[1])]
    out = []
    for kind, o in picks:
        q = np.array(pools[o]['q'])
        Rd, Ra, sd, sa = dR[o]
        kd, ka, kb = int(np.argmax(sd)), int(np.argmax(sa)), int(np.argmin(q))
        f = dict(np.load(os.path.join(HERE, 'outputs', 'features', cond, f'{o}.npz')))
        rdir_r = os.path.join(FC, 'outputs', 'eval', cond, 'renders', o)
        fig, axes = plt.subplots(2, 17, figsize=(17 * 0.95, 2.4))
        gin = os.path.join(rdir_r, 'gt_input.png')
        grear = os.path.join(rdir_r, 'gt_heldout_03.png')
        for r, p in enumerate([gin, grear]):
            axes[r, 0].imshow(Image.open(p)) if os.path.exists(p) else None
            axes[r, 0].set_title('GT' if r == 0 else '', fontsize=7)
        order_k = np.argsort(q)
        for c, k in enumerate(order_k):
            for r, view in enumerate(['input', 'heldout_03']):
                p = os.path.join(rdir_r, f'seed_{int(f["seeds"][k]):02d}_{view}.png')
                if os.path.exists(p):
                    axes[r, c + 1].imshow(Image.open(p))
            tag = []
            if k == kb: tag.append('oracle')
            if k == kd: tag.append('D')
            if k == ka: tag.append('A')
            axes[0, c + 1].set_title(f'{q[k] * 1e4:.1f}' + ('\n' + '+'.join(tag) if tag else ''), fontsize=7,
                                     color=AQUA if 'D' in tag else (ORANGE if 'A' in tag else INK2))
        for ax in axes.ravel():
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
        axes[0, 0].set_ylabel('input view', fontsize=7)
        axes[1, 0].set_ylabel('rear view', fontsize=7)
        fig.suptitle(f'{kind}: {o} ({pools[o]["category"]}). Candidates sorted by GT CD-L2 (1e-4, label). '
                     f'D (3-seed ensemble pick) R = {Rd:+.2f}, best hand-crafted ({LABEL[a_method]}) R = {Ra:+.2f}. '
                     f'Renders are GT-aligned (visualisation only).', fontsize=8, color=INK, x=0.005, ha='left')
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fn = f'qualitative_{kind}_{o}.png'
        fig.savefig(os.path.join(figdir, fn))
        plt.close(fig)
        out.append(f'- `{fn}`: {kind}, {o} ({pools[o]["category"]}): D 3-seed-ensemble pick R = {Rd:+.2f}, {LABEL[a_method]} R = {Ra:+.2f}')
    return out


def k_sweep(rows, methods, Ks):
    L = ['| selector | ' + ' | '.join(f'R_w K={K}' for K in Ks) + ' | ' + ' | '.join(f'Spearman K={K}' for K in Ks)
         + ' |', '|---' * (1 + 2 * len(Ks)) + '|']
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    colors = {'A': GRAY, 'B': BLUE, 'C': ORANGE, 'D': AQUA}
    for m in methods:
        vals, sp = [], []
        for K in Ks:
            a = aggregate(method_rows(rows, m, K), n_boot=2000)
            vals.append((a['R_w'], *a['R_w_ci'])); sp.append(a['spearman'])
        L.append(f'| {LABEL.get(m, m)} | ' + ' | '.join(f'{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]' for v in vals) + ' | '
                 + ' | '.join(f'{s:.3f}' for s in sp) + ' |')
        v = np.array(vals)
        c = colors.get(m[0], MAGENTA)
        ax.plot(Ks, v[:, 0], marker='o', ms=5, lw=2, color=c, label=LABEL.get(m, m))
        ax.fill_between(Ks, v[:, 1], v[:, 2], color=c, alpha=0.12, lw=0)
    ax.set_xscale('log', base=2)
    ax.set_xticks(Ks, [str(k) for k in Ks])
    ax.set_xlabel('candidates K (random subsets of the 16-sample pool)')
    ax.set_ylabel('gap recovered R_w')
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.legend(fontsize=7, frameon=False)
    ax.set_title('Gap recovery vs K (95% object-bootstrap CI)', fontsize=9, color=INK, loc='left')
    fig.tight_layout()
    return L, fig


def per_object_table(rows, pools, a_m, floors):
    ms = [a_m, 'B_mlp', 'C_attn', 'D_attn_gate']
    pr = {m: {r['object']: r for r in method_rows(rows, m, 16)} for m in ms}
    L = ['| object | category | E[q] (1e-4) | best (1e-4) | gap (1e-4) | gap / upright floor | '
         + ' | '.join(f'R {LABEL[m].split(":")[0]}' for m in ms) + ' | ' +
         ' | '.join(f'rho {LABEL[m].split(":")[0]}' for m in ms) + ' |', '|---' * (6 + 2 * len(ms)) + '|']
    for o in sorted(pools, key=lambda o: (pools[o]['category'], o)):
        q = np.array(pools[o]['q'])
        fl = floors.get(o)
        gf = f'{(q.mean() - q.min()) / fl:.1f}' if fl else 'n/a'
        L.append(f"| {o} | {pools[o]['category']} | {q.mean() * 1e4:.2f} | {q.min() * 1e4:.2f} | "
                 f"{(q.mean() - q.min()) * 1e4:.2f} | {gf} | "
                 + ' | '.join(f"{pr[m][o]['R']:+.2f}" if o in pr[m] else '' for m in ms) + ' | '
                 + ' | '.join(f"{pr[m][o]['spearman']:+.2f}" if o in pr[m] else '' for m in ms) + ' |')
    return L


def category_table(rows, pools, methods):
    cats = sorted({p['category'] for p in pools.values()})
    L = ['| selector | ' + ' | '.join(f'R_w {c}' for c in cats) + ' |', '|---' * (1 + len(cats)) + '|']
    for m in methods:
        pr = method_rows(rows, m, 16)
        cells = []
        for c in cats:
            rs = [r for r in pr if r['category'] == c]
            cells.append(f"{sum(r['gain'] for r in rs) / sum(r['gap'] for r in rs):.2f} (n={len(rs)})")
        L.append(f'| {LABEL.get(m, m)} | ' + ' | '.join(cells) + ' |')
    return L


def load_floors(cond, objs):
    out = {}
    for o in objs:
        p = os.path.join(FC, 'outputs', 'eval', cond, 'objects', f'{o}.json')
        if os.path.exists(p):
            j = json.load(open(p))
            fl = j.get('noise_floor_upright', {}).get('cd_l2')  # upright (tilt-limited) alignment floor
            if fl:
                out[o] = fl
    return out


def pose_summary():
    p = os.path.join(HERE, 'outputs', 'validation', 'pose_validation.csv')
    if not os.path.exists(p):
        return []
    rs = list(csv.DictReader(open(p)))
    L = ['| condition | category | objects | median pose err (deg) | 90th pct (deg) | median |elev. err| (deg) | '
         'mean IoU GT-free | mean IoU GT-pose | Spearman GT-free vs GT-pose IoU (mean over objects) |',
         '|---|---|---|---|---|---|---|---|---|']
    for cond in ['lowcfg', 'default']:
        for cat in ['symmetric', 'hidden_back', 'thin_parts']:
            sub = [r for r in rs if r['condition'] == cond and r['category'] == cat and r['object'] != 'coffeemaker']
            if not sub:
                continue
            pe = np.array([float(r['pose_err_deg']) for r in sub])
            ee = np.abs([float(r['elev_err_deg']) for r in sub])
            objs = sorted({r['object'] for r in sub})
            rho = [spearmanr([float(r['in_iou_gtfree']) for r in sub if r['object'] == o],
                             [float(r['in_iou_gtpose']) for r in sub if r['object'] == o])[0] for o in objs]
            L.append(f"| {cond} | {cat} | {len(objs)} | {np.median(pe):.1f} | {np.percentile(pe, 90):.1f} | "
                     f"{np.median(ee):.1f} | {np.mean([float(r['in_iou_gtfree']) for r in sub]):.3f} | "
                     f"{np.mean([float(r['in_iou_gtpose']) for r in sub]):.3f} | {np.nanmean(rho):+.2f} |")
    cm = [r for r in rs if r['object'] == 'coffeemaker']
    if cm:
        L.append(f"\nCoffeemaker (excluded): median pose error {np.median([float(r['pose_err_deg']) for r in cm]):.0f} deg "
                 f"against its GT alignment, consistent with the known front/back-flipped GT alignment.")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='main')
    ap.add_argument('--condition', default='lowcfg')
    args = ap.parse_args()
    rdir = os.path.join(HERE, 'outputs', 'results', args.tag)
    figdir = os.path.join(rdir, 'figures')
    os.makedirs(figdir, exist_ok=True)
    rows = load_rows(rdir)
    pools = json.load(open(os.path.join(rdir, 'pools.json')))
    Ks = sorted({r['K'] for r in rows})
    a_m = best_A(rows)
    md = [f'# Results tables - run `{args.tag}` (condition `{args.condition}`)', '',
          'Generated by `scripts/04_report.py` from `per_pool_metrics.csv`. R_w = gap-weighted oracle-gap recovery '
          '(sum of gains / sum of gaps over objects); CIs are 95% object-level bootstrap. Learned models: metrics '
          'averaged over all head seeds per object, then aggregated. Every learned-model number is on objects held out '
          'from training (5-fold leave-objects-out).', '']
    md += ['## Phase 1: GT-free pose recovery validation', ''] + pose_summary() + ['']
    md += main_table(rows, MAIN, 16, 'Exp 2: all selectors') + ['']
    md += ['### Paired comparisons (K = 16, object bootstrap)', '',
           f'Best training-free selector by R_w: **{LABEL[a_m]}**.', '']
    pairs = [('B_mlp', a_m), ('B+_mlp_zscore', a_m), ('C_attn', a_m), ('D_attn_gate', a_m),
             ('C_attn', 'B_mlp'), ('C_attn', 'B+_mlp_zscore'), ('D_attn_gate', 'C_attn'),
             ('D_attn_gate', 'B+_mlp_zscore'), ('D_attn_gate', 'E4_attn_uniform'), ('D_attn_gate', 'E4_attn_invunc'),
             ('E4_mlp_gate', 'E4_mlp_uniform'), ('E4_mlp_gate', 'E4_mlp_invunc'), ('A_cons_invunc', 'A_cons_uniform')]
    md += paired_table(rows, pairs, 16) + ['']
    md += main_table(rows, ['A_cons_uniform', 'A_cons_invunc'] + E4, 16, 'Exp 4: view aggregation') + ['']
    md += ['### By category (K = 16)', ''] + category_table(rows, pools, ['A_cons_invunc', a_m, 'B_mlp', 'B+_mlp_zscore',
                                                                          'C_attn', 'D_attn_gate']) + ['']
    L, fig = k_sweep(rows, [a_m, 'B_mlp', 'C_attn', 'D_attn_gate'], Ks)
    fig.savefig(os.path.join(figdir, 'k_sweep.png')); plt.close(fig)
    md += ['### K sweep (random subsets of each pool; models trained once with subset augmentation)', ''] + L + ['']
    md += ['## Per-object results (K = 16)', ''] + per_object_table(rows, pools, a_m, load_floors(args.condition, pools))
    t1, rho_cons = exp1(pools, args.condition, figdir)
    exp1_scatter(pools, args.condition, figdir, rho_cons)
    md += ['', '## Exp 1: GT-free features vs GT CD-L2 (within-pool Spearman; + = feature grows with error)', ''] + t1
    md += ['', '## Training', ''] + loss_curves(rdir, figdir)
    rank_plots(rdir, pools, figdir, [a_m, 'D_attn_gate'])
    md += ['', '## Learned view weights (Model D)', ''] + gate_plots(rdir, pools, args.condition, figdir)
    md += ['', '## Qualitative examples', ''] + qualitative(rdir, pools, args.condition, figdir, rows, a_m)
    open(os.path.join(rdir, 'results_tables.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
