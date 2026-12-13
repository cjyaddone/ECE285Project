"""Cascade summary (PLAN_CASCADE.md): quality vs compute for best-of-K and cascaded best-of-N sampling.

Inputs: outputs/results_v2/cascade/rows_r*_f*.csv (13_cascade_eval.py), stage_times.json (14_time_stages.py),
feature_times.json (16_time_features.py).
Outputs: outputs/results_v2/CASCADE_SUMMARY.md, Reports/final/figures/cascade_pareto.{pdf,png}
Per object, values are averaged over subsets (in the rows) and over the 2 CV repeats; CIs are object bootstraps.
"""
import glob
import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CD = os.path.join(HERE, 'outputs', 'results_v2', 'cascade')
FIG = os.path.join(os.path.dirname(HERE), 'Reports', 'final', 'figures')
NB = 4000
S = 1e4                                                   # CD reported x 1e-4


def load(sub=''):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(CD, sub, 'rows_r*_f*.csv')))])
    d['key'] = d.policy + '|' + d.N.astype(str) + '|' + d.m.astype(str)
    g = d.groupby(['key', 'object', 'category'], as_index=False)[['q_sel', 'q_mean', 'q_min']].mean()
    W = g.pivot(index='object', columns='key', values='q_sel')
    obj = g.drop_duplicates('object').set_index('object').loc[W.index]
    return W, obj


def costs(st, ft, glb=True, ss='lowcfg_ss'):
    c1 = st['stage1']['mean_s']
    c2 = st['stage2']['mean_s'] + st['decode']['mean_s'] + (st['glb']['mean_s'] if glb else 0.0)

    def F(cond, n):
        f = ft[cond]
        return n * f['per_cand_s'] + n * (n - 1) / 2 * f['per_pair_s'] if n > 1 else 0.0

    def cost(policy, N, m):
        if policy == 'random':
            return c1 + c2
        if policy in ('full_bestof', 'oracle_bestof'):
            return N * (c1 + c2) + F('lowcfg', N)
        return N * c1 + F(ss, N) + m * c2 + F('lowcfg', m)
    return cost, c1, c2


def boot(fn, n, seed=0):
    rng = np.random.default_rng(seed)
    v = np.array([fn(rng.integers(0, n, n)) for _ in range(NB)])
    return np.percentile(v, [2.5, 97.5])


def main():
    W, obj = load()
    n = len(W)
    st = json.load(open(os.path.join(CD, 'stage_times.json')))
    ft = json.load(open(os.path.join(CD, 'feature_times.json')))
    cost, c1, c2 = costs(st, ft)
    cost_ng, _, _ = costs(st, ft, glb=False)
    qm, qn = obj.q_mean.values, obj.q_min.values
    rnd, f16 = W['random|1|1'].values, W['full_bestof|16|16'].values

    def split(k):
        p, N, m = k.split('|')
        return p, int(N), int(m)

    order = ['random|1|1'] + [f'full_bestof|{k}|{k}' for k in [2, 4, 8, 16]] + \
        [f'cascade_{v}|{N}|{m}' for N in [8, 16] for v, ms in [('cons', [1]), ('M', [1]), ('R', [1, 2, 4])] for m in ms] + \
        [f'oracle_bestof|{k}|{k}' for k in [2, 4, 8, 16]] + [f'cascade_R_oraclefinal|{N}|{m}' for N in [8, 16] for m in [2, 4]]
    base_cost = cost('random', 1, 1)
    out = ['# Cascaded best-of-N sampling inside TRELLIS (PLAN_CASCADE.md; exploratory)', '',
           f'{n} objects (new136 ∪ B3 with saved stage-1 structures), pooled 5-fold group CV × 2 repeats, 3 seeds per '
           'verifier. Each policy returns one final mesh per object; CD-L2 of that mesh ×1e-4, mean over objects '
           '[95% object-bootstrap CI].', '',
           '## Measured costs (RTX 3090, batch 8, one process, idle GPU)', '',
           '| item | seconds |', '|---|---|',
           f"| stage 1: sparse-structure sampling, per sample | {c1:.2f} |",
           f"| stage 2: SLAT sampling, per sample | {st['stage2']['mean_s']:.2f} |",
           f"| decode (gaussian + mesh), per sample | {st['decode']['mean_s']:.2f} |",
           f"| GLB bake, per sample (sequential) | {st['glb']['mean_s']:.2f} |",
           f"| verifier features, stage-1 mesh: per candidate / per pair | {ft['lowcfg_ss']['per_cand_s']:.2f} / "
           f"{ft['lowcfg_ss']['per_pair_s']:.3f} |",
           f"| verifier features, final mesh: per candidate / per pair | {ft['lowcfg']['per_cand_s']:.2f} / "
           f"{ft['lowcfg']['per_pair_s']:.3f} |", '',
           'Cost model per object: random = c₁ + c₂; best-of-K = K(c₁ + c₂) + F_final(K); cascade(N, m) = N·c₁ + '
           'F_stage1(N) + m·c₂ + F_final(m), with F(n) = n·per-candidate + n(n−1)/2·per-pair and F(1) = 0. '
           f'c₁ = {c1:.2f} s, c₂ = {c2:.2f} s (stage 2 + decode + GLB). Verifier MLP/attention forward passes are '
           'negligible (< 10 ms).', '',
           '## All policies', '',
           '| policy | N | m finished | cost (s) | × plain TRELLIS | mean CD [95% CI] | R_w (vs 16-pool) | '
           'best-of-16 gain retained [95% CI] | ΔCD vs best-of-16 [95% CI] |', '|---|---|---|---|---|---|---|---|---|']
    gain16 = rnd - f16
    rows = {}
    for k in order:
        if k not in W:
            continue
        p, N, m = split(k)
        v = W[k].values
        c = cost(p, N, m)
        ci = boot(lambda i: v[i].mean(), n) * S
        rw = (qm - v).sum() / (qm - qn).sum()
        rwci = boot(lambda i: (qm[i] - v[i]).sum() / (qm[i] - qn[i]).sum(), n)
        ret = (rnd - v).mean() / gain16.mean()
        retci = boot(lambda i: (rnd[i] - v[i]).mean() / gain16[i].mean(), n)
        dd = (v - f16) * S
        ddci = boot(lambda i: dd[i].mean(), n)
        rows[k] = dict(p=p, N=N, m=m, c=c, cd=v.mean() * S, rw=rw, ret=ret)
        oracle = p.startswith('oracle') or 'oraclefinal' in p
        cs = '–' if oracle and p != 'oracle_bestof' else f'{c:.0f}'
        xs = '–' if oracle and p != 'oracle_bestof' else f'{c / base_cost:.1f}'
        out.append(f'| {p} | {N} | {m} | {cs} | {xs} | {v.mean() * S:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] | {rw:.3f} '
                   f'[{rwci[0]:.3f}, {rwci[1]:.3f}] | {ret:.0%} [{retci[0]:.0%}, {retci[1]:.0%}] | '
                   f'{dd.mean():+.2f} [{ddci[0]:+.2f}, {ddci[1]:+.2f}] |')

    # matched-compute contrasts: each cascade vs the cheapest full best-of-K that costs at least as much
    out += ['', '## Matched compute: cascade vs full best-of-K at ≥ its cost', '',
            'ΔCD < 0 means the cascade returns a better mesh than full best-of-K while costing no more.', '',
            '| cascade | cost (s) | vs | cost (s) | ΔCD ×1e-4 [95% CI] | objects where cascade worse than random |',
            '|---|---|---|---|---|---|']
    full = sorted([(rows[k]['c'], k) for k in rows if rows[k]['p'] == 'full_bestof'])
    for k in [k for k in order if k.startswith('cascade_') and 'oraclefinal' not in k and k in rows]:
        c = rows[k]['c']
        cands = [kk for cc, kk in full if cc >= c]
        v = W[k].values
        worse = (v > W['random|1|1'].values + 1e-12).mean()
        for kk in cands[:1]:
            dd = (v - W[kk].values) * S
            ci = boot(lambda i: dd[i].mean(), n)
            out.append(f'| {k.replace("|", " N=", 1).replace("|", " m=")} | {c:.0f} | best-of-{rows[kk]["N"]} | '
                       f'{rows[kk]["c"]:.0f} | {dd.mean():+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] | {worse:.0%} |')

    # sensitivity: cost without GLB bake for unselected candidates (GLB can be deferred to the returned mesh only
    # if final features are computed from the decoded mesh; the extractor uses the GLB, so this is a lower bound)
    out += ['', '## Cost sensitivity', '',
            'If the GLB bake were excluded from c₂ (e.g. overlapped on CPU workers, as in the generation pipeline), '
            f'c₂ = {c2 - st["glb"]["mean_s"]:.2f} s:', '', '| policy | cost (s) | × plain TRELLIS |', '|---|---|---|']
    b0 = cost_ng('random', 1, 1)
    for k in ['full_bestof|4|4', 'full_bestof|8|8', 'full_bestof|16|16', 'cascade_M|16|1', 'cascade_R|16|1',
              'cascade_R|16|2', 'cascade_R|16|4']:
        p, N, m = split(k)
        out.append(f'| {p} N={N} m={m} | {cost_ng(p, N, m):.0f} | {cost_ng(p, N, m) / b0:.1f} |')

    # cheap stage-1 verifier: anchor registration (17_anchor_features.py), same folds and final-pick verifier
    if 'lowcfg_ssa' in ft and glob.glob(os.path.join(CD, 'anchor', 'rows_r*_f*.csv')):
        WA, _ = load('anchor')
        WA = WA.loc[W.index]
        ca, _, _ = costs(st, ft, ss='lowcfg_ssa')
        ca_ng, _, _ = costs(st, ft, glb=False, ss='lowcfg_ssa')
        out += ['', '## Cheap stage-1 verifier: anchor registration instead of all-pairs alignment', '',
                f"Stage-1 features with N−1 alignments to one anchor (pairwise distances in the shared frame): "
                f"{ft['lowcfg_ssa']['per_cand_s'] * 16:.1f} s per 16 candidates, against "
                f"{(ft['lowcfg_ss']['per_cand_s'] * 16 + ft['lowcfg_ss']['per_pair_s'] * 120):.1f} s with all pairs "
                '(v1 + v2 features). The verifiers are retrained on the anchor features; the final pick (m > 1) is '
                'unchanged.', '',
                '| cascade | mean CD, all pairs | mean CD, anchor | Δ anchor − all pairs [95% CI] | cost all pairs → anchor (s) | '
                'cost without GLB, all pairs → anchor (s) |', '|---|---|---|---|---|---|']
        for k in [k for k in order if k.startswith('cascade_') and 'oraclefinal' not in k and k in WA]:
            p_, N, m = split(k)
            d = (WA[k].values - W[k].values) * S
            ci = boot(lambda i: d[i].mean(), n)
            out.append(f'| {p_} {N}→{m} | {W[k].mean() * S:.2f} | {WA[k].mean() * S:.2f} | {d.mean():+.2f} '
                       f'[{ci[0]:+.2f}, {ci[1]:+.2f}] | {cost(p_, N, m):.0f} → {ca(p_, N, m):.0f} | '
                       f'{cost_ng(p_, N, m):.0f} → {ca_ng(p_, N, m):.0f} |')
        out += ['', 'Matched compute with anchor features (vs the cheapest full best-of-K costing at least as much):', '',
                '| cascade (anchor) | GLB counted: cost (s), vs, ΔCD [95% CI] | GLB not counted: cost (s), vs, ΔCD [95% CI] |',
                '|---|---|---|']
        for k in ['cascade_R|8|1', 'cascade_R|8|2', 'cascade_M|16|1', 'cascade_R|16|1', 'cascade_R|16|2', 'cascade_R|16|4']:
            if k not in WA:
                continue
            p_, N, m = split(k)
            cells = []
            for cf, cfull in [(ca, cost), (ca_ng, cost_ng)]:
                c = cf(p_, N, m)
                fk = [f'full_bestof|{K}|{K}' for K in [2, 4, 8, 16] if cfull('full_bestof', K, K) >= c]
                if not fk:
                    cells.append(f'{c:.0f}, none ≥'); continue
                d = (WA[k].values - W[fk[0]].values) * S
                ci = boot(lambda i: d[i].mean(), n)
                cells.append(f'{c:.0f}, best-of-{fk[0].split("|")[1]} ({cfull("full_bestof", int(fk[0].split("|")[1]), 0):.0f}), '
                             f'{d.mean():+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]')
            out.append(f'| {p_} {N}→{m} | ' + ' | '.join(cells) + ' |')
        rows_anchor = {k: dict(c=ca(*split(k)), cd=WA[k].mean() * S) for k in WA.columns if k.startswith('cascade_R|16')}
        rows_anchor_ng = {k: dict(c=ca_ng(*split(k)), cd=v['cd']) for k, v in rows_anchor.items()}
    else:
        rows_anchor = rows_anchor_ng = None

    # per category, the two headline cascades vs best-of-16
    out += ['', '## Per category: ΔCD vs best-of-16 (×1e-4)', '',
            '| category | n | random | cascade_M 16→1 | cascade_R 16→2 | cascade_R 16→4 |', '|---|---|---|---|---|---|']
    for cat, idx in obj.reset_index().groupby('category').groups.items():
        idx = np.array(list(idx))
        cells = [f'{((W[k].values - f16)[idx] * S).mean():+.2f}'
                 for k in ['random|1|1', 'cascade_M|16|1', 'cascade_R|16|2', 'cascade_R|16|4']]
        out.append(f'| {cat} | {len(idx)} | ' + ' | '.join(cells) + ' |')
    p = os.path.join(HERE, 'outputs', 'results_v2', 'CASCADE_SUMMARY.md')
    open(p, 'w').write('\n'.join(out) + '\n')
    print('\n'.join(out))
    rows_ng = {k: dict(v, c=cost_ng(v['p'], v['N'], v['m'])) for k, v in rows.items()}
    figure([('texture bake counted (23 s per finished sample)', rows, rows_anchor),
            ('texture bake not counted', rows_ng, rows_anchor_ng)])
    print('wrote', p)


def figure(panels):
    INK, MUTED, GRID = '#1f1f1e', '#6b6a64', '#e4e3df'
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                         'font.family': 'Times New Roman', 'mathtext.fontset': 'custom',
                         'mathtext.rm': 'Times New Roman', 'mathtext.it': 'Times New Roman:italic',
                         'mathtext.bf': 'Times New Roman:bold', 'mathtext.cal': 'Times New Roman:italic',
                         'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, len(panels), figsize=(6.8, 2.6), sharey=True)
    for pi, (ax, (title, rows, rows_anchor)) in enumerate(zip(axes, panels)):
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        r = rows['random|1|1']
        ser = [('best-of-K, full sampling', '#2a78d6', 'o',
                [('random|1|1', '1')] + [(f'full_bestof|{k}|{k}', f'{k}') for k in [2, 4, 8, 16]]),
               ('cascade 16 → m, all-pairs stage-1 features', '#eb6834', 's',
                [(f'cascade_R|16|{m}', f'm={m}') for m in [1, 2, 4]])]
        if rows_anchor:
            rows = {**rows, **{'A' + k: v for k, v in rows_anchor.items()}}
            ser.append(('cascade 16 → m, anchor stage-1 features (5× cheaper)', '#1baf7a', '^',
                        [(f'Acascade_R|16|{m}', f'm={m}') for m in [1, 2, 4]]))
        for name, col, mk, ks in ser:
            xs = [rows[k]['c'] for k, _ in ks]
            ys = [rows[k]['cd'] for k, _ in ks]
            ax.plot(xs, ys, color=col, marker=mk, ms=5, mec='white', mew=1, lw=2, label=name if pi == 0 else None)
            if col == '#2a78d6' or (col == '#eb6834' and pi == 0):
                for (k, lab), x, y in zip(ks, xs, ys):
                    off = (4, 3) if col == '#2a78d6' else (0, -10)
                    ax.annotate(lab, (x, y), xytext=off, textcoords='offset points', fontsize=6, color=MUTED,
                                ha='left' if col == '#2a78d6' else 'center')
        ok = [f'oracle_bestof|{k}|{k}' for k in [2, 4, 8, 16]]
        ax.plot([r['c']] + [rows[k]['c'] for k in ok], [r['cd']] + [rows[k]['cd'] for k in ok], color=MUTED,
                lw=1, ls='--', label='best-of-K, GT oracle pick' if pi == 0 else None)
        ax.set_xscale('log', base=2)
        ax.set_title(title, fontsize=8, fontweight='bold', color=INK)
        ax.set_xlabel('compute per object (s, log scale)')
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
    axes[0].set_ylabel(r'mean CD of returned mesh ($\times 10^{-4}$)')
    fig.legend(frameon=False, fontsize=7.2, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, 'cascade_pareto.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(FIG, 'cascade_pareto.png'), dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    main()
