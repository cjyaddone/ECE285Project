"""Train / evaluate selection heads with leave-objects-out cross-validation (Experiments 2-5).

Protocol
  * One candidate pool per object (main condition, default 'lowcfg'); objects listed in --exclude are dropped
    (coffeemaker: GT alignment is front/back flipped, see FeasibilityCheck summary and outputs/validation).
  * 5 outer folds over OBJECTS, stratified by category. Each object is tested exactly once, by models that never saw
    any of its candidates. Inside each outer fold, ~20% of the training objects form the validation set used for
    early stopping (model selection never touches the outer test objects).
  * Feature standardisation uses statistics of the training objects of that fold only.
  * Training: pairwise logistic ranking loss over pairs with q_i < q_j and relative CD difference >= 5%, random
    candidate subsets (K' ~ U{6..16}) as augmentation, AdamW (lr 1e-3, wd 1e-2), early stopping on validation
    mean Spearman. 3 seeds per model.
  * Evaluation on test objects at K = 16 (full pool) and on 30 random subsets for K = 4 and 8.
Outputs in outputs/results/<tag>/.
"""
import argparse
import json
import os
import sys
import time
import zlib

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FC = os.path.join(os.path.dirname(HERE), 'FeasibilityCheck')
sys.path[:0] = [FC, HERE]
from pilot.common import load_objects  # noqa: E402
from ranker.features import handcrafted_scores, pool_features  # noqa: E402
from ranker.labels import load_labels  # noqa: E402
from ranker.metrics import TIE_REL, pool_metrics  # noqa: E402
from ranker.models import MODEL_ZOO, Ranker  # noqa: E402

torch.set_num_threads(8)


def load_pools(cond, objs, exclude):
    labels = load_labels(cond)
    pools = []
    for o in objs:
        fp = os.path.join(HERE, 'outputs', 'features', cond, f"{o['short']}.npz")
        if o['short'] in exclude or o['short'] not in labels or not os.path.exists(fp):
            continue
        f = dict(np.load(fp))
        lab = labels[o['short']]
        assert (lab['seeds'][:len(f['seeds'])] == f['seeds']).all(), o['short']
        pools.append({'object': o['short'], 'category': o['category'], 'f': f,
                      'q': lab['cd_l2'][:len(f['seeds'])], 'labels': lab})
    return pools


def inv_unc_weights(pf):
    U = 0.5 * (pf['U_sil'] / max(pf['U_sil'].mean(), 1e-8) + pf['U_dep'] / max(pf['U_dep'].mean(), 1e-8))
    w = 1 / (U + 1e-3)
    return (w / w.sum()).astype(np.float32)


class Normalizer:
    def __init__(self, pools):
        pfs = [pool_features(p['f']) for p in pools]
        c = np.concatenate([x['cand'] for x in pfs])
        v = np.concatenate([x['view'] for x in pfs])
        self.cm, self.cs = c.mean(0), c.std(0) + 1e-6
        self.vm, self.vs = v.mean(0), v.std(0) + 1e-6

    def __call__(self, pf):
        return (pf['cand'] - self.cm) / self.cs, (pf['view'] - self.vm) / self.vs


def make_batch(pools, norm, idxs):
    C, Vf, W, Q = [], [], [], []
    for p, idx in zip(pools, idxs):
        pf = pool_features(p['f'], idx)
        c, v = norm(pf)
        C.append(c); Vf.append(v); W.append(inv_unc_weights(pf)); Q.append(p['q'][idx])
    t = lambda x: torch.as_tensor(np.stack(x), dtype=torch.float32)  # noqa: E731
    return t(C), t(Vf), t(W), t(Q)


def rank_loss(s, q):
    """Pairwise logistic loss, averaged per pool then over pools. s, q: [B,K]."""
    dq = q[:, None, :] - q[:, :, None]            # q_j - q_i  (>0 -> i better)
    rel = dq.abs() / torch.minimum(q[:, None, :], q[:, :, None])
    valid = (dq > 0) & (rel >= TIE_REL)
    ds = s[:, :, None] - s[:, None, :]            # s_i - s_j
    l = torch.nn.functional.softplus(-ds) * valid
    return (l.sum((1, 2)) / valid.sum((1, 2)).clamp(min=1)).mean()


@torch.no_grad()
def predict(model, pools, norm, idxs=None):
    model.eval()
    idxs = idxs or [np.arange(len(p['q'])) for p in pools]
    C, V, W, _ = make_batch(pools, norm, idxs)
    s, w = model(C, V, W)
    return s.numpy(), (None if w is None else w.numpy())


def val_score(model, pools, norm):
    from scipy.stats import spearmanr
    s, _ = predict(model, pools, norm)
    return float(np.mean([spearmanr(si, -p['q'])[0] for si, p in zip(s, pools)]))


def train_one(name, train, val, norm, seed, args, log):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    V, Fv = train[0]['f']['view_iou'].shape[0], 5
    model = Ranker(n_cand=3, n_view=Fv, V=V, **MODEL_ZOO[name])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    best, best_state, bad = -np.inf, None, 0
    curve = []
    for step in range(1, args.max_steps + 1):
        model.train()
        Kp = int(rng.integers(6, 17))
        idxs = [np.sort(rng.choice(len(p['q']), Kp, replace=False)) for p in train]
        C, Vv, W, Q = make_batch(train, norm, idxs)
        s, _ = model(C, Vv, W)
        loss = rank_loss(s, Q)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % args.eval_every == 0:
            model.eval()
            with torch.no_grad():
                C, Vv, W, Q = make_batch(train, norm, [np.arange(len(p['q'])) for p in train])
                tr_full = float(rank_loss(model(C, Vv, W)[0], Q))
                C, Vv, W, Q = make_batch(val, norm, [np.arange(len(p['q'])) for p in val])
                va_loss = float(rank_loss(model(C, Vv, W)[0], Q))
            vs = val_score(model, val, norm)
            curve.append((step, tr_full, va_loss, vs))
            if vs > best + 1e-4:
                best, bad = vs, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    break
    model.load_state_dict(best_state)
    log.append({'model': name, 'seed': seed, 'curve': curve, 'best_val_spearman': best,
                'stopped_step': step, 'n_params': sum(p.numel() for p in model.parameters())})
    return model


def stratified_folds(pools, n, seed):
    rng = np.random.default_rng(seed)
    fold = {}
    by_cat = {}
    for p in pools:
        by_cat.setdefault(p['category'], []).append(p['object'])
    offset = 0
    for cat in sorted(by_cat):
        objs = list(by_cat[cat])
        rng.shuffle(objs)
        for i, o in enumerate(objs):
            fold[o] = (i + offset) % n
        offset += len(objs)
    return fold


def subsets(K, k, n, seed):
    rng = np.random.default_rng(seed)
    if k == K:
        return [np.arange(K)]
    return [np.sort(rng.choice(K, k, replace=False)) for _ in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--condition', default='lowcfg')
    ap.add_argument('--config', default=os.path.join(HERE, 'configs', 'objects_all.json'))
    ap.add_argument('--exclude', nargs='*', default=['coffeemaker'])
    ap.add_argument('--models', nargs='*', default=list(MODEL_ZOO))
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=1e-2)
    ap.add_argument('--max_steps', type=int, default=1500)
    ap.add_argument('--eval_every', type=int, default=10)
    ap.add_argument('--patience', type=int, default=20)
    ap.add_argument('--Ks', nargs='*', type=int, default=[4, 8, 16])
    ap.add_argument('--n_subsets', type=int, default=30)
    ap.add_argument('--tag', default='main')
    args = ap.parse_args()
    out = os.path.join(HERE, 'outputs', 'results', args.tag)
    os.makedirs(out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(out, 'config.json'), 'w'), indent=1)

    pools = load_pools(args.condition, load_objects(args.config), set(args.exclude))
    print(f'{len(pools)} pools:', ' '.join(p['object'] for p in pools), flush=True)
    fold = stratified_folds(pools, args.folds, seed=0)
    rows, logs, scores, gates = [], [], {}, {}

    def record(method, seed, p, K, si, q, s, fold_id):
        m = pool_metrics(q, s)
        m.update(method=method, seed=seed, object=p['object'], category=p['category'], K=K, subset=si, fold=fold_id)
        rows.append(m)

    # training-free baselines (no folds needed) + random / oracle reference
    for p in pools:
        for K in args.Ks:
            for si, idx in enumerate(subsets(len(p['q']), K, args.n_subsets, seed=zlib.crc32(p['object'].encode()))):
                q = p['q'][idx]
                hs = handcrafted_scores(pool_features(p['f'], idx))
                for name, s in hs.items():
                    if not name.startswith('_'):
                        record('A_' + name, 0, p, K, si, q, s, fold[p['object']])
                record('oracle', 0, p, K, si, q, -q, fold[p['object']])
                if K == 16:
                    scores.setdefault(('A_fid+cons_invunc', 0), {})[p['object']] = hs['fid+cons_invunc']
    t0 = time.time()
    for name in args.models:
        for seed in range(args.seeds):
            for k in range(args.folds):
                test = [p for p in pools if fold[p['object']] == k]
                rest = [p for p in pools if fold[p['object']] != k]
                inner = stratified_folds(rest, 5, seed=100 + seed + 10 * k)
                val = [p for p in rest if inner[p['object']] == 0]
                train = [p for p in rest if inner[p['object']] != 0]
                norm = Normalizer(train)
                log = []
                model = train_one(name, train, val, norm, seed, args, log)
                log[0].update(fold=k, val_objects=[p['object'] for p in val])
                logs += log
                for p in test:
                    for K in args.Ks:
                        idxs = subsets(len(p['q']), K, args.n_subsets, seed=zlib.crc32(p['object'].encode()))
                        s, w = predict(model, [p] * len(idxs), norm, idxs)
                        for si, idx in enumerate(idxs):
                            record(name, seed, p, K, si, p['q'][idx], s[si], k)
                        if K == 16:
                            scores[(name, seed)] = scores.get((name, seed), {})
                            scores[(name, seed)][p['object']] = s[0]
                            if w is not None:
                                gates[(name, seed, p['object'])] = w[0]
            print(f'{name} seed {seed} done ({time.time() - t0:.0f}s)', flush=True)

    import csv
    with open(os.path.join(out, 'per_pool_metrics.csv'), 'w', newline='') as fh:
        wr = csv.DictWriter(fh, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    json.dump(logs, open(os.path.join(out, 'train_logs.json'), 'w'))
    np.savez_compressed(os.path.join(out, 'test_scores.npz'),
                        **{f'{m}|{s}|{o}': v for (m, s), d in scores.items() for o, v in d.items()})
    np.savez_compressed(os.path.join(out, 'gate_weights.npz'), **{f'{m}|{s}|{o}': v for (m, s, o), v in gates.items()})
    json.dump({p['object']: {'q': p['q'].tolist(), 'category': p['category'], 'fold': fold[p['object']]}
               for p in pools}, open(os.path.join(out, 'pools.json'), 'w'))
    print('wrote', out)


if __name__ == '__main__':
    main()
