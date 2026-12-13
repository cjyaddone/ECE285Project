"""Cascaded best-of-N sampling for TRELLIS (outputs/results_v2/PLAN_CASCADE.md).

Per outer fold (same group folds and inner validation split as 04_train_eval_v2), three verifiers are trained:
  ss_R  : R_full on stage-1 features (condition lowcfg_ss)  -> which structures to finish
  ss_M  : M_v1   on stage-1 features                         -> per-candidate stage-1 baseline
  fin_R : R_full on final features, trained on subsets of 2..16 candidates  -> final pick among the m finished
Every policy returns one final mesh per test object; rows record its final CD. Shard with --rep / --fold.
--ss_cond selects the stage-1 feature set (e.g. lowcfg_ssa, anchor registration: 17_anchor_features.py).
Output: outputs/results_v2/cascade[/<tag>]/rows_r<rep>_f<fold>.csv; sel_ids = the returned seed per candidate subset.
"""
import argparse
import csv
import importlib.util
import os
import zlib

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('tev', os.path.join(HERE, 'scripts', '04_train_eval_v2.py'))
tev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tev)
from scaleup.ranker2 import handcrafted, subset_features  # noqa: E402

K = 16
N_SUB = 30


def ens(tr, models, T, idx):
    Tb = {k: v[None].expand(len(idx), *v.shape) for k, v in T.items()}
    return np.mean([tev.zs(tr.predict(m, Tb, torch.as_tensor(idx))[0]) for m in models], 0)


def fit(cfg, args, train, val, base_seed):
    tr = tev.Trainer(cfg, args, torch.device('cpu'))
    return tr, [tr.fit(train, val, seed=base_seed + s)[0] for s in range(args.seeds)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=os.path.join(HERE, 'configs', 'objects_heldout250.json'))
    ap.add_argument('--rep', type=int, required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--ss_cond', default='lowcfg_ss')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    base = dict(lr=1e-3, wd=1e-2, d=64, dropout=0.1, tau=0.5, max_steps=1500, eval_every=10, patience=20,
                seeds=a.seeds)
    args6 = argparse.Namespace(**base, min_sub=6)
    args2 = argparse.Namespace(**base, min_sub=2)
    out = os.path.join(HERE, 'outputs', 'results_v2', 'cascade', a.tag)
    os.makedirs(out, exist_ok=True)

    full = tev.load_pools('lowcfg', a.config, {'coffeemaker'})
    ss = tev.load_pools('lowcfg', a.config, {'coffeemaker'}, feat_cond=a.ss_cond)
    names = [p['object'] for p in full if p['object'] in {q['object'] for q in ss}]
    full = [p for p in full if p['object'] in names]
    ssd = {p['object']: p for p in ss}
    ss = [ssd[n] for n in names]
    print(f'{len(names)} objects with stage-1 and final features', flush=True)

    fold = tev.group_folds(full, 5, seed=a.rep)
    test_n = [p['object'] for p in full if fold[p['object']] == a.fold]
    rest = [p for p in full if fold[p['object']] != a.fold]
    inner = tev.group_folds(rest, 5, seed=100 + 10 * a.rep + a.fold)
    tr_n = [p['object'] for p in rest if inner[p['object']] != 0]
    va_n = [p['object'] for p in rest if inner[p['object']] == 0]
    F = {p['object']: p for p in full}
    S = {p['object']: p for p in ss}
    pick = lambda D, ns: [D[n] for n in ns]  # noqa: E731
    bs = 1000 * a.rep + 10 * a.fold

    ss_R = fit(tev.CONFIGS['R_full'], args6, pick(S, tr_n), pick(S, va_n), bs)
    ss_M = fit(tev.CONFIGS['M_v1'], args6, pick(S, tr_n), pick(S, va_n), bs)
    fin_R = fit(tev.CONFIGS['R_full'], args2, pick(F, tr_n), pick(F, va_n), bs)
    fin_R6 = fit(tev.CONFIGS['R_full'], args6, pick(F, tr_n), pick(F, va_n), bs)   # = standard R_full, for best-of-K
    print(f'rep {a.rep} fold {a.fold}: trained ({len(tr_n)} train, {len(va_n)} val, {len(test_n)} test)', flush=True)

    rows = []
    for n in test_n:
        q = F[n]['q']
        cat = F[n]['category']
        rng_seed = zlib.crc32(n.encode())

        def rec(policy, ids, N, m):
            ids = np.asarray(ids)
            rows.append(dict(policy=policy, object=n, category=cat, rep=a.rep, fold=a.fold, N=N, m=m,
                             q_sel=float(np.mean(q[ids])), q_mean=float(q.mean()), q_min=float(q.min()),
                             sel_ids=' '.join(map(str, ids))))

        rec('random', np.arange(K), 1, 1)
        for Kb in [2, 4, 8, 16]:
            subs = np.stack(tev.subsets(K, Kb, N_SUB, rng_seed + Kb))
            ar = np.arange(len(subs))
            s = ens(fin_R6[0], fin_R6[1], F[n]['T'], subs)
            rec('full_bestof', subs[ar, s.argmax(1)], Kb, Kb)
            rec('oracle_bestof', subs[ar, q[subs].argmin(1)], Kb, Kb)
        for N in [8, 16]:
            subs = np.stack(tev.subsets(K, N, N_SUB, rng_seed + 100 + N))
            ar = np.arange(len(subs))
            s1 = {'R': ens(ss_R[0], ss_R[1], S[n]['T'], subs), 'M': ens(ss_M[0], ss_M[1], S[n]['T'], subs)}
            Tb = {k: v[None].expand(len(subs), *v.shape) for k, v in S[n]['T'].items()}
            s1['cons'] = handcrafted(subset_features(Tb, torch.as_tensor(subs)))['cons_v1'].numpy()
            for name, sc in s1.items():
                order = np.argsort(-sc, 1)
                for m in [1, 2, 4]:
                    if name != 'R' and m > 1:
                        continue
                    top = np.take_along_axis(subs, order[:, :m], 1)            # global seed ids of the m finished
                    if m == 1:
                        sel = top[:, 0]
                    else:
                        st = np.sort(top, 1)
                        s2 = ens(fin_R[0], fin_R[1], F[n]['T'], st)
                        sel = st[ar, s2.argmax(1)]
                        rec(f'cascade_{name}_oraclefinal', top[ar, q[top].argmin(1)], N, m)
                    rec(f'cascade_{name}', sel, N, m)
    p = os.path.join(out, f'rows_r{a.rep}_f{a.fold}.csv')
    with open(p, 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('wrote', p, flush=True)


if __name__ == '__main__':
    main()
