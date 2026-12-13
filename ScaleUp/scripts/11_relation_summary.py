"""Relation-aware heads (PLAN_RELATION.md): paired contrasts on the pooled 5-fold CV (same folds as pooled_*).
Writes outputs/results_v2/RELATION_SUMMARY.md. Optional --lc adds the learning curve of the given config."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
s = __import__('09_b3_summary')

OLD = ['M_v1', 'P_full', 'P_base_allvox', 'D_v1']
NEW = ['R_pure', 'R_full', 'R_res', 'R_-edge']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lc', default=None, help='config with pooledlc_<frac>_<config> runs')
    a = ap.parse_args()
    tags = [f'pooled_{c}' for c in OLD + NEW]
    out = ['# Relation-aware heads: pooled 5-fold group CV over all objects (exploratory; PLAN_RELATION.md)', '']
    for K in [16, 8, 4]:
        g = s.load(tags, K)
        out += [f'## K = {K} ({len(set(g.object))} objects)', '',
                '| selector | R_w | Spearman | dR_w vs A_cons_v1 | dSpearman vs A_cons_v1 | dR_w vs M_v1 | dSpearman vs M_v1 | dR_w vs P_full | dSpearman vs P_full |',
                '|---|---|---|---|---|---|---|---|---|']
        for m in ['A_cons_v1', 'A_cons_irls'] + [f'{c}|ens' for c in OLD + NEW]:
            if m not in set(g.method):
                continue
            cells = [s.fmt_val(g, m, 'R_w'), s.fmt_val(g, m, 'spearman')]
            for ref in ['A_cons_v1', 'M_v1|ens', 'P_full|ens']:
                if m == ref:
                    cells += ['', '']
                else:
                    cells += [s.contrast(g, m, ref)[0], s.contrast(g, m, ref, 'spearman')[0]]
            out.append(f'| {m} | ' + ' | '.join(cells) + ' |')
        out.append('')
        if K == 16:
            out += ['### edges vs no edges', '']
            out.append(f"- R_full − R_-edge: dR_w {s.contrast(g, 'R_full|ens', 'R_-edge|ens')[0]}, "
                       f"dSpearman {s.contrast(g, 'R_full|ens', 'R_-edge|ens', 'spearman')[0]}")
            out += ['', '### per category (R_w, Spearman)', '', '| selector | ' + ' | '.join(sorted(set(g.category))) + ' |',
                    '|---|' + '---|' * len(set(g.category))]
            for m in ['A_cons_v1', 'M_v1|ens', 'P_full|ens'] + [f'{c}|ens' for c in NEW]:
                cells = []
                for cat in sorted(set(g.category)):
                    gc = g[g.category == cat]
                    cells.append(f"{s.fmt_val(gc, m, 'R_w')}, {s.fmt_val(gc, m, 'spearman')} (n={gc[gc.method == m].object.nunique()})")
                out.append(f'| {m} | ' + ' | '.join(cells) + ' |')
            out += ['', '### per category: dSpearman vs M_v1', '']
            for m in [f'{c}|ens' for c in NEW]:
                out.append(f'- {m}: ' + '; '.join(
                    f"{cat} {s.contrast(g[g.category == cat], m, 'M_v1|ens', 'spearman')[0]}" for cat in sorted(set(g.category))))
            out.append('')
    if a.lc:
        out += [f'## Learning curve: {a.lc} vs M_v1 / P_full (same folds; training groups subsampled)', '',
                '| model | train frac | dR_w K=16 | dSpearman K=16 | dR_w K=8 | dSpearman K=8 |', '|---|---|---|---|---|---|']
        for c in ['M_v1', 'P_full', a.lc]:
            for f in ['0.25', '0.5', '0.75', '1.0']:
                t = f'pooled_{c}' if f == '1.0' else f'pooledlc_{f}_{c}'
                cells = []
                for K in [16, 8]:
                    g = s.load([t], K)
                    cells += [s.contrast(g, f'{c}|ens', 'A_cons_v1')[0], s.contrast(g, f'{c}|ens', 'A_cons_v1', 'spearman')[0]]
                out.append(f'| {c} | {f} | ' + ' | '.join(cells) + ' |')
        out.append('')
    p = os.path.join(s.RES, 'RELATION_SUMMARY.md')
    open(p, 'w').write('\n'.join(out))
    print(open(p).read())


if __name__ == '__main__':
    main()
