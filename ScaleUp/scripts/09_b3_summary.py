"""Batch-3 summary: the contrasts PREREGISTRATION_B3.md asks for that the per-run reports do not print.

- B3-confirm: dR_w and dSpearman vs A_cons_v1 for the key heads (K = 16/8/4)
- pooled CV (290 objects): head-vs-MLP contrasts and the learning curve
- pooled held-out estimate over new136 (main CV run) and B3 (B3-confirm)
- exploratory (not pre-registered): learned heads vs the strongest training-free scores
Writes outputs/results_v2/B3_SUMMARY.md.
"""
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, 'outputs', 'results_v2')
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'ConsensusRanker'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ranker.metrics import aggregate, paired_diff  # noqa: E402

per_object = __import__('05_report_v2').per_object
KEY = ['M_v1', 'P_full', 'P_base_allvox', 'D_v1']
REF = 'A_cons_v1'


def objs(cfg):
    return [o['short'] for o in json.load(open(os.path.join(HERE, 'configs', cfg)))['objects']]


def load(tags, K, only=None):
    df = pd.concat([pd.read_csv(os.path.join(RES, t, 'per_pool_metrics.csv')) for t in tags])
    df = df.drop_duplicates(['method', 'object', 'repeat', 'K', 'subset', 'fold'])
    g = per_object(df, K)
    return g[g.object.isin(only)] if only is not None else g


def rows(g, m, order):
    return g[g.method == m].set_index('object').loc[order].reset_index().to_dict('records')


def contrast(g, a, b, key='R_w'):
    order = sorted(set(g[g.method == a].object) & set(g[g.method == b].object))
    d, (lo, hi), _ = paired_diff(rows(g, a, order), rows(g, b, order), key=key, n_boot=4000)
    return f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]', len(order)


def fmt_val(g, m, key):
    order = sorted(set(g[g.method == m].object))
    a = aggregate(rows(g, m, order), n_boot=1000)
    return f"{a[key]:.3f}"


def main():
    b3, new136 = objs('objects_b3.json'), objs('objects_new136.json')
    out = ['# Batch-3 summary (contrasts from PREREGISTRATION_B3.md)', '']

    # 1) B3-confirm
    tags = [f'b3_{c}' for c in KEY]
    out += ['## B3-confirm: train on 176, test once on batch 3 (114 objects)', '',
            '| head | K | R_w | dR_w vs A_cons_v1 | Spearman | dSpearman vs A_cons_v1 |', '|---|---|---|---|---|---|']
    for K in [16, 8, 4]:
        g = load(tags, K, b3)
        for m in [REF] + [f'{c}|ens' for c in KEY]:
            dr = contrast(g, m, REF)[0] if m != REF else ''
            ds = contrast(g, m, REF, 'spearman')[0] if m != REF else ''
            out.append(f'| {m} | {K} | {fmt_val(g, m, "R_w")} | {dr} | {fmt_val(g, m, "spearman")} | {ds} |')
    out.append('')

    # exploratory: vs strongest training-free scores
    out += ['## Exploratory (not pre-registered): learned heads vs training-free 3D/voxel consensus on B3', '',
            '| head | K | dR_w vs A_vox64 | dR_w vs A_cons3d | dSpearman vs A_vox64 | dSpearman vs A_cons3d |',
            '|---|---|---|---|---|---|']
    for K in [16, 8, 4]:
        g = load(tags, K, b3)
        for m in ['P_base_allvox|ens', 'P_full|ens', 'M_v1|ens']:
            out.append(f'| {m} | {K} | {contrast(g, m, "A_vox64")[0]} | {contrast(g, m, "A_cons3d")[0]} | '
                       f'{contrast(g, m, "A_vox64", "spearman")[0]} | {contrast(g, m, "A_cons3d", "spearman")[0]} |')
    out.append('')

    # 2) pooled CV: head vs MLP, learning curve
    ptags = [f'pooled_{c}' for c in KEY]
    out += ['## Pooled 5-fold group CV over all objects: proposed head vs midterm MLP', '',
            '| contrast | K | dR_w [95% CI] | dSpearman [95% CI] | n |', '|---|---|---|---|---|']
    for K in [16, 8, 4]:
        g = load(ptags, K)
        for a in ['P_full|ens', 'P_base_allvox|ens', 'D_v1|ens']:
            dr, n = contrast(g, a, 'M_v1|ens')
            out.append(f'| {a} − M_v1|ens | {K} | {dr} | {contrast(g, a, "M_v1|ens", "spearman")[0]} | {n} |')
    out.append('')

    out += ['## Pooled learning curve (all objects; same outer folds; only training groups subsampled)', '']
    for f in ['0.25', '0.5', '0.75', '1.0']:
        logs = json.load(open(os.path.join(RES, 'pooled_M_v1' if f == '1.0' else f'pooledlc_{f}_M_v1', 'train_logs.json')))
        n = [r['n_train'] for r in logs if 'n_train' in r]
        out.append(f'- train frac {f}: mean {sum(n) / len(n):.0f} training objects per fold (excluding inner validation)')
    out.append('')
    for K in [16, 8]:
        out += [f'### K = {K}', '', '| model | train frac | R_w | dR_w vs A_cons_v1 [95% CI] | Spearman | dSpearman [95% CI] |',
                '|---|---|---|---|---|---|']
        for c in ['M_v1', 'P_full', 'P_base_allvox']:
            for f in ['0.25', '0.5', '0.75', '1.0']:
                t = f'pooled_{c}' if f == '1.0' else f'pooledlc_{f}_{c}'
                g = load([t], K)
                m = f'{c}|ens'
                out.append(f'| {c} | {f} | {fmt_val(g, m, "R_w")} | {contrast(g, m, REF)[0]} | '
                           f'{fmt_val(g, m, "spearman")} | {contrast(g, m, REF, "spearman")[0]} |')
        out.append('')

    # 3) pooled held-out estimate: new136 (main CV) + B3 (B3-confirm)
    out += ['## Pooled held-out estimate: new136 (main CV run) ∪ B3 (B3-confirm), 250 objects', '',
            '| head | K | dR_w vs A_cons_v1 [95% CI] | dSpearman vs A_cons_v1 [95% CI] |', '|---|---|---|---|']
    for K in [16, 8, 4]:
        g = pd.concat([load([f'main_{c}' for c in KEY], K, new136), load(tags, K, b3)])
        for m in [f'{c}|ens' for c in KEY]:
            out.append(f'| {m} | {K} | {contrast(g, m, REF)[0]} | {contrast(g, m, REF, "spearman")[0]} |')
    out.append('')

    out += ['## Exploratory (not pre-registered): learned heads vs training-free 3D/voxel scores over the 250 held-out objects', '',
            '| head | K | dR_w vs A_vox64 | dR_w vs A_cons3d | dR_w vs A_cons_all+vox |', '|---|---|---|---|---|']
    for K in [16, 8, 4]:
        g = pd.concat([load([f'main_{c}' for c in KEY], K, new136), load(tags, K, b3)])
        for m in ['P_base_allvox|ens', 'P_full|ens', 'M_v1|ens']:
            out.append(f'| {m} | {K} | ' + ' | '.join(contrast(g, m, r)[0] for r in ['A_vox64', 'A_cons3d', 'A_cons_all+vox']) + ' |')
    out.append('')

    p = os.path.join(RES, 'B3_SUMMARY.md')
    open(p, 'w').write('\n'.join(out))
    print(open(p).read())


if __name__ == '__main__':
    main()
