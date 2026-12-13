"""Synthetic sanity check for the relation-aware head (outputs/results_v2/PLAN_RELATION.md).

Each pool has two clusters of candidates in a latent shape space: one near the truth (good), one at a distance (bad).
In half of the pools the bad cluster is the majority, so plain consensus (agree with the majority) picks a bad
candidate there. Each candidate's input-view fidelity is a weak, noisy signal of its own error; averaged over its
cluster it identifies the good cluster reliably. Only a head that combines information *across* candidates
(who agrees with whom x how credible they are) can exploit that.

Pairwise discrepancies are noisy functions of latent distance with the same layout as the real features, so the
real training code (04_train_eval_v2.Trainer) is used unchanged.
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('tev', os.path.join(HERE, 'scripts', '04_train_eval_v2.py'))
tev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tev)
from scaleup.ranker2 import handcrafted, stack_pools, subset_features  # noqa: E402

K, M, V = 16, 6, 9


def make_pool(rng, fid_noise):
    n_good = int(rng.integers(3, 14))                     # 3..13 good -> bad majority in about half the pools
    good = np.arange(K) < n_good
    rng.shuffle(good)
    sep = rng.uniform(1.0, 2.0)
    z = rng.normal(0, 0.35, (K, 4))
    z[~good] += np.array([sep, 0, 0, 0])
    q = (z ** 2).sum(1) * 1e-4 + 1e-4                     # CD-like error, good cluster lower
    d = np.sqrt(((z[:, None] - z[None]) ** 2).sum(-1))    # latent distance
    noisy = lambda s: d * np.exp(rng.normal(0, s, (K, K)))  # noqa: E731
    Dv = np.stack([np.stack([noisy(0.25) for _ in range(V)]) for _ in range(M)]) * 0.1
    Dv = 0.5 * (Dv + Dv.transpose(0, 1, 3, 2))
    D3 = np.stack([np.log10(noisy(0.2) * 1e-3 + 1e-6), noisy(0.25) * 0.1, noisy(0.25) * 0.1])
    D3 = 0.5 * (D3 + D3.transpose(0, 2, 1))
    eye = np.eye(K, dtype=bool)
    Dv[..., eye] = 0
    D3[..., eye] = 0
    zq = (q - q.mean()) / q.std()
    S = np.stack([-zq + rng.normal(0, fid_noise, K)] + [rng.normal(0, 1, K) for _ in range(4)])
    area = rng.normal(1, 0.05, (2, V, K))
    t = lambda x: torch.as_tensor(x, dtype=torch.float32)  # noqa: E731
    return {'object': None, 'category': 'syn', 'group': None, 'q': q, 'F': 1e-6,
            'T': {'Dv': t(Dv), 'D3': t(D3), 'area': t(area), 'S': t(S)}, 'bad_majority': n_good < K / 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_train', type=int, default=185)
    ap.add_argument('--fid_noise', type=float, default=2.0)
    ap.add_argument('--configs', nargs='*', default=['M_v1', 'P_full', 'P_-resid', 'R_pure', 'R_full', 'R_-edge', 'R_res'])
    ap.add_argument('--seeds', type=int, default=2)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    pools = [make_pool(rng, a.fid_noise) for _ in range(a.n_train + 50 + 300)]
    for i, p in enumerate(pools):
        p['object'] = p['group'] = f's{i}'
    train, val, test = pools[:a.n_train], pools[a.n_train:a.n_train + 50], pools[a.n_train + 50:]
    args = argparse.Namespace(lr=1e-3, wd=1e-2, d=64, dropout=0.1, tau=0.5, max_steps=1500, eval_every=10, patience=20)
    q = np.stack([p['q'] for p in test])
    bm = np.array([p['bad_majority'] for p in test])
    T = stack_pools([p['T'] for p in test])
    idx = torch.arange(K).expand(len(test), K)
    hc = handcrafted(subset_features(T, idx))
    print(f'test pools: {len(test)} ({bm.sum()} with a bad majority); fidelity noise {a.fid_noise}')
    print(f'{"selector":12s} R_w all   R_w bad-majority   R_w good-majority')
    for n in ['cons_v1', 'cons_irls', 'fid_iou']:
        s = hc[n].numpy()
        print(f'{"A_" + n:12s} {tev.rw(q, s):+.3f}    {tev.rw(q[bm], s[bm]):+.3f}             {tev.rw(q[~bm], s[~bm]):+.3f}')
    for c in a.configs:
        tr = tev.Trainer(tev.CONFIGS[c], args, torch.device('cpu'))
        S = []
        for seed in range(a.seeds):
            model, info = tr.fit(train, val, seed=seed)
            s, _ = tr.predict(model, T, idx)
            S.append(tev.zs(s))
        s = np.mean(S, 0)
        print(f'{c:12s} {tev.rw(q, s):+.3f}    {tev.rw(q[bm], s[bm]):+.3f}             {tev.rw(q[~bm], s[~bm]):+.3f}', flush=True)


if __name__ == '__main__':
    main()
