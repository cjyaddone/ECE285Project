"""Do selection gains hold beyond CD-L2? Selected candidates scored on CD-L1, F-score (tau 0.05) and held-out-view
silhouette IoU / LPIPS of GT-aligned textured renders (all computed by the FeasibilityCheck evaluation for every
candidate; none was used for training or design).

Selectors (pooled CV, 289 objects, K = 16): the picked seed is recovered from per_pool_metrics.csv (cd_sel matches
exactly one pool member). Cascade policies (250 objects): picked seeds from cascade/picks/rows_*.csv (sel_ids).
Output: outputs/results_v2/METRICS_SUMMARY.md
"""
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, 'outputs', 'results_v2')
EV = os.path.join(os.path.dirname(HERE), 'FeasibilityCheck', 'outputs', 'eval', 'lowcfg', 'results.csv')
METRICS = [('cd_l2', -1, 1e4, 'CD-L2 ×1e-4'), ('cd_l1', -1, 1e2, 'CD-L1 ×1e-2'), ('fscore', 1, 1e2, 'F-score ×100'),
           ('heldout_iou', 1, 1e2, 'held-out IoU ×100'), ('heldout_lpips', -1, 1e2, 'held-out LPIPS ×100')]
NB = 4000


def boot(v, seed=0):
    rng = np.random.default_rng(seed)
    n = len(v)
    b = np.array([v[rng.integers(0, n, n)].mean() for _ in range(NB)])
    return np.percentile(b, [2.5, 97.5])


def table(M, picks, names, title, ref_pairs):
    """picks: {name: {object: [seed ids]}} ; M: {metric: [n_obj, 16]} indexed like objs."""
    objs = sorted(set.intersection(*[set(picks[n]) for n in names]))
    idx = {o: i for i, o in enumerate(M['objects'])}
    oi = np.array([idx[o] for o in objs])
    out = [f'## {title} ({len(objs)} objects)', '',
           'Mean of the returned mesh per metric; arrows give the better direction. "Recovery" is the gap-weighted share '
           'of the possible improvement over a random seed, Σ(random − selected) / Σ(random − best by that metric), with '
           'signs flipped for higher-is-better metrics. 0 = random, 1 = always the best candidate for that metric.', '']
    hdr = '| selector | ' + ' | '.join(f'{lab} {"↓" if s < 0 else "↑"}' for _, s, _, lab in METRICS) + ' |'
    out += [hdr, '|---' * (len(METRICS) + 1) + '|']
    val = {}
    for n in ['random'] + names:
        cells = []
        for m, sgn, sc, _ in METRICS:
            X = M[m][oi]
            if n == 'random':
                v = X.mean(1)
            else:
                v = np.array([X[i, picks[n][o]].mean() for i, o in enumerate(objs)])
            val[(n, m)] = v
            best = X.min(1) if sgn < 0 else X.max(1)
            rec = (sgn * (v - X.mean(1))).sum() / (sgn * (best - X.mean(1))).sum()
            cells.append(f'{v.mean() * sc:.2f}' + ('' if n == 'random' else f' ({rec:.2f})'))
        out.append(f'| {n} | ' + ' | '.join(cells) + ' |')
    out += ['', 'Paired differences (object bootstrap 95% CI), in the units above; positive = first is better:', '',
            '| contrast | ' + ' | '.join(lab for _, _, _, lab in METRICS) + ' |', '|---' * (len(METRICS) + 1) + '|']
    for a, b in ref_pairs:
        cells = []
        for m, sgn, sc, _ in METRICS:
            d = sgn * (val[(a, m)] - val[(b, m)]) * sc
            lo, hi = boot(d)
            star = '**' if lo > 0 or hi < 0 else ''
            cells.append(f'{star}{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]{star}')
        out.append(f'| {a} − {b} | ' + ' | '.join(cells) + ' |')
    return out + ['']


def main():
    ev = pd.read_csv(EV)
    objs = sorted(ev.object.unique())
    M = {'objects': objs}
    for m, _, _, _ in METRICS:
        M[m] = ev.pivot(index='object', columns='seed', values=m).loc[objs].values[:, :16].astype(float)
    cd = M['cd_l2']
    oidx = {o: i for i, o in enumerate(objs)}

    # selectors: recover the picked seed from cd_sel (K = 16 = full pool)
    sel_src = {'A_cons_v1': 'pooled_M_v1', 'M_v1|ens': 'pooled_M_v1', 'P_full|ens': 'pooled_P_full',
               'R_full|ens': 'pooled_R_full', 'oracle': 'pooled_M_v1'}
    picks, worst = {}, 0.0
    for meth, tag in sel_src.items():
        d = pd.read_csv(os.path.join(RES, tag, 'per_pool_metrics.csv'))
        d = d[(d.method == meth) & (d.K == 16)]
        name = meth.replace('|ens', '')
        picks[name] = {}
        for r in d.itertuples():
            if r.object not in oidx:
                continue
            err = np.abs(cd[oidx[r.object]] - r.cd_sel)
            worst = max(worst, err.min() / r.cd_sel)
            picks[name].setdefault(r.object, []).append(int(err.argmin()))
    picks['best CD-L2 (GT)'] = picks.pop('oracle')
    out = ['# Selection gains beyond CD-L2 (exploratory; no metric here was used for training or design)', '',
           f'Picked seeds recovered from logged CD-L2 (max relative mismatch {worst:.1e}).', '']
    out += table(M, picks, ['A_cons_v1', 'M_v1', 'P_full', 'R_full', 'best CD-L2 (GT)'],
                 'Selectors, pooled CV, K = 16',
                 [('R_full', 'random'), ('A_cons_v1', 'random'), ('R_full', 'A_cons_v1'), ('R_full', 'M_v1')])

    files = sorted(glob.glob(os.path.join(RES, 'cascade', 'picks', 'rows_*.csv')))
    if files:
        c = pd.concat([pd.read_csv(f) for f in files])
        c = c[c.policy != 'random']
        cp = {}
        for (p, N, m), g in c.groupby(['policy', 'N', 'm']):
            name = {'full_bestof': f'best-of-{N}', 'oracle_bestof': f'best-of-{N} GT pick'}.get(p, f'{p} {N}→{m}')
            cp[name] = {o: [int(x) for s in gg.sel_ids for x in str(s).split()] for o, gg in g.groupby('object')}
        names = ['best-of-4', 'best-of-8', 'best-of-16', 'cascade_R 8→1', 'cascade_M 16→1', 'cascade_R 16→1',
                 'cascade_R 16→2', 'cascade_R 16→4', 'best-of-16 GT pick']
        out += table(M, cp, names, 'Cascade policies (one returned mesh per object)',
                     [('cascade_R 16→4', 'best-of-16'), ('cascade_R 16→4', 'best-of-8'), ('cascade_M 16→1', 'best-of-8'),
                      ('cascade_R 8→1', 'best-of-4'), ('cascade_R 16→4', 'random')])
    p = os.path.join(RES, 'METRICS_SUMMARY.md')
    open(p, 'w').write('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
