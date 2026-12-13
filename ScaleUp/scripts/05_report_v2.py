"""Summarise a 04_train_eval_v2 run: per-method aggregate metrics and paired comparisons (object bootstrap).

Per object, metrics are averaged over repeats (and over subsets for K < 16); '|sN' rows of a config are averaged over
seeds into '<config>|seedavg'. R_w = sum gains / sum gaps over objects.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'ConsensusRanker'))
from ranker.metrics import aggregate, paired_diff  # noqa: E402


def per_object(df, K, exclude=()):
    d = df[(df.K == K) & (~df.object.isin(exclude))].copy()
    d['method'] = d['method'].str.replace(r'\|s\d+$', '|seedavg', regex=True)
    cols = ['gain', 'gap', 'R', 'spearman', 'pair_acc', 'top1', 'regret', 'cd_sel']
    g = d.groupby(['method', 'object'])[cols].mean().reset_index()
    cat = d.drop_duplicates('object').set_index('object')['category']
    g['category'] = g.object.map(cat)
    return g


def table(g, methods, ref=None):
    lines = ['| method | R_w [95% CI] | median R | Spearman [95% CI] | pair acc | top-1 | regret (1e-4) | dR_w vs ref [95% CI] | P(d<=0) |',
             '|---|---|---|---|---|---|---|---|---|']
    objs = sorted(set(g.object))
    rows = {m: g[g.method == m].set_index('object').loc[objs].reset_index().to_dict('records') for m in methods}
    for m in methods:
        a = aggregate(rows[m], n_boot=4000)
        if ref and m != ref:
            d, (lo, hi), p = paired_diff(rows[m], rows[ref], n_boot=4000)
            dd = f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {p:.2f}'
        else:
            dd = ' | '
        lines.append(f"| {m} | {a['R_w']:.3f} [{a['R_w_ci'][0]:.2f}, {a['R_w_ci'][1]:.2f}] | {a['R_med']:.2f} | "
                     f"{a['spearman']:.3f} [{a['spearman_ci'][0]:.2f}, {a['spearman_ci'][1]:.2f}] | {a['pair_acc']:.3f} | "
                     f"{a['top1']:.2f} | {a['regret'] * 1e4:.2f} | {dd} |")
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='main')
    ap.add_argument('--merge', nargs='*', default=[], help='extra tags whose rows are merged in (same pools/folds)')
    ap.add_argument('--ref', default='A_cons_v1')
    ap.add_argument('--exclude', nargs='*', default=[])
    ap.add_argument('--exclude_file', default=None, help='text file with one object short name per line to exclude')
    ap.add_argument('--objects_from', default=None, help='restrict to objects listed in this config json')
    ap.add_argument('--out_name', default='report.md')
    ap.add_argument('--K', type=int, nargs='*', default=[16, 8, 4])
    args = ap.parse_args()
    out = os.path.join(HERE, 'outputs', 'results_v2', args.tag)
    df = pd.concat([pd.read_csv(os.path.join(HERE, 'outputs', 'results_v2', t, 'per_pool_metrics.csv'))
                    for t in [args.tag] + args.merge])
    df = df.drop_duplicates(['method', 'repeat', 'object', 'K', 'subset'])
    if args.objects_from:
        import json as _j
        keep = {o['short'] for o in _j.load(open(args.objects_from))['objects']}
        df = df[df.object.isin(keep)]
    if args.exclude_file:
        args.exclude = list(args.exclude) + [l.split()[0] for l in open(args.exclude_file) if l.strip()]
    # nested selection across all merged runs: per (repeat, outer fold) pick the P_* config with the best mean inner
    # validation score (inner validation objects are training objects of that outer fold)
    import json
    vals = {}
    for t in [args.tag] + args.merge:
        for e in json.load(open(os.path.join(HERE, 'outputs', 'results_v2', t, 'train_logs.json'))):
            if 'config' in e:
                vals.setdefault((e['repeat'], e['fold']), {}).setdefault(e['config'], []).append(e['best_val'])
    df = df[df.method != 'nested|ens']
    picks, parts = {}, []
    for (r, k), d in vals.items():
        cands = {c: np.mean(v) for c, v in d.items() if c.startswith('P_')}
        if not cands:
            continue
        pick = max(cands, key=cands.get)
        picks[(r, k)] = pick
        x = df[(df.method == f'{pick}|ens') & (df.repeat == r) & (df.fold == k)].copy()
        x['method'] = 'nested|ens'
        parts.append(x)
    if parts:
        df = pd.concat([df] + parts)
    md = [f'# v2 results `{args.tag}`', '', f'objects restricted to: {args.objects_from or "all"}', '',
          f'excluded at report time: {args.exclude or "none"}', '',
          'nested picks: ' + ', '.join(f'r{r}f{k}={c}' for (r, k), c in sorted(picks.items())), '']
    for K in args.K:
        g = per_object(df, K, args.exclude)
        ms = sorted(set(g.method))
        hc = [m for m in ms if m.startswith('A_')]
        learned = [m for m in ms if m.endswith('|ens')] + [m for m in ms if m.endswith('|seedavg')]
        order = ['oracle'] + hc + learned
        md += [f'## K = {K} ({g.object.nunique()} objects), reference = {args.ref}', '', table(g, order, args.ref), '']
        if K == 16:
            # per-category R_w
            md += ['### per category (R_w)', '', '| method | ' + ' | '.join(sorted(set(g.category))) + ' |',
                   '|---|' + '---|' * g.category.nunique()]
            for m in [args.ref] + [x for x in order if x.endswith('|ens')]:
                cells = []
                for c in sorted(set(g.category)):
                    x = g[(g.method == m) & (g.category == c)]
                    cells.append(f'{x.gain.sum() / x.gap.sum():.3f} (n={len(x)})')
                md.append(f'| {m} | ' + ' | '.join(cells) + ' |')
            md.append('')
    txt = '\n'.join(md)
    open(os.path.join(out, args.out_name), 'w').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
