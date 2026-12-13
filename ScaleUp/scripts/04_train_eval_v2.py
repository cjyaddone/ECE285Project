"""Scaled-up evaluation of the proposed consensus-aware selection head (v2) against hand-crafted selectors and the
v1 learned heads.

Protocol
  * One K=16 candidate pool per object (lowcfg). Labels: CD-L2 after similarity alignment (FeasibilityCheck eval);
    noise floor F_o: upright alignment floor. Objects in --exclude are dropped.
  * Outer CV: 5 folds over GROUPS (near-duplicate products share a group and therefore a fold), stratified by
    category, repeated --repeats times with different fold assignments. Every object is tested once per repeat by
    models that never saw it or any object of its group.
  * Inside each outer fold, ~20% of the training groups form the validation set (early stopping + nested selection).
    Feature standardisation uses training-object statistics only.
  * All configurations in CONFIGS are fixed in advance; 'nested' picks, per outer fold, the configuration with the
    best inner-validation score (never sees test objects); 'A_trainsel' picks the hand-crafted selector with the best
    R_w on the fold's training objects.
  * Learned heads: --seeds seeds each; 'ens' = mean of within-pool z-scored scores over seeds.
  * Evaluation on K = 16 (full pool) and on 30 random subsets of K = 4 and 8.
Outputs in outputs/results_v2/<tag>/.
"""
import argparse
import csv
import json
import os
import sys
import time
import zlib

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
CR = os.path.join(ROOT, 'ConsensusRanker')
FC = os.path.join(ROOT, 'FeasibilityCheck')
sys.path[:0] = [HERE, CR]
from ranker.labels import load_labels  # noqa: E402
from ranker.metrics import pool_metrics  # noqa: E402
from scaleup.ranker2 import (ConsensusHead, RelationHead, edge_features, handcrafted, load_pool_tensors,  # noqa: E402
                             noise_aware_loss, soft_recovery_loss, stack_pools, subset_features)

torch.set_num_threads(int(os.environ.get('NTHREADS', 4)))

# feature subsets. view feature layout (F=20): [mean x6 measures, knn x6, U x6, area_rel v1, area_rel hr]
#                  cand layout (11): [in_iou, in_lpips, dino_in_cls, dino_in_patch, cc_frac, mean3d x3, knn3d x3]
FEATS = {
    'v1': {'cand': [0, 1, 5], 'view': [0, 1, 18, 12, 13]},     # in_iou, in_lpips, cd3d | sil, dep, area, U_sil, U_dep
    'v2': {'cand': list(range(11)), 'view': list(range(20))},
    'fid': {'cand': [0, 1, 2, 3, 4], 'view': []},             # input-view scalars only (R_pure)
}
# name: (features, head kwargs, residual base, loss, lambda)
CONFIGS = {
    'D_v1': dict(feats='v1', attn=True, gate=True, base=None, loss='tie', lam=None),          # v1 model D, rerun
    'M_v1': dict(feats='v1', attn=False, gate=True, base=None, loss='tie', lam=None),         # v1 MLP + gate
    'P_full': dict(feats='v2', attn=True, gate=True, base='cons_v1', loss='noise_gap', lam=1.0),   # proposed
    'P_soft': dict(feats='v2', attn=True, gate=True, base='cons_v1', loss='noise_gap+soft', lam=1.0),
    'P_base_all': dict(feats='v2', attn=True, gate=True, base='cons_all', loss='noise_gap', lam=1.0),
    'P_-resid': dict(feats='v2', attn=True, gate=True, base=None, loss='noise_gap', lam=1.0),
    'P_-attn': dict(feats='v2', attn=False, gate=True, base='cons_v1', loss='noise_gap', lam=1.0),
    'P_-gate': dict(feats='v2', attn=True, gate=False, base='cons_v1', loss='noise_gap', lam=1.0),
    'P_tieloss': dict(feats='v2', attn=True, gate=True, base='cons_v1', loss='tie', lam=None),
    'P_v1feat': dict(feats='v1', attn=True, gate=True, base='cons_v1', loss='noise_gap', lam=1.0),
    'P_lam0': dict(feats='v2', attn=True, gate=True, base='cons_v1', loss='noise_gap', lam=0.0),
    'P_lam3': dict(feats='v2', attn=True, gate=True, base='cons_v1', loss='noise_gap', lam=3.0),
    'P_base_voxknn': dict(feats='v2', attn=True, gate=True, base='vox64_knn', loss='noise_gap', lam=1.0),
    'P_base_allvox': dict(feats='v2', attn=True, gate=True, base='cons_all+vox', loss='noise_gap', lam=1.0),
    # relation-aware heads (outputs/results_v2/PLAN_RELATION.md; exploratory)
    'R_pure': dict(model='rel', feats='fid', edges=True, gate=True, base=None, loss='noise_gap', lam=1.0),
    'R_full': dict(model='rel', feats='v2', edges=True, gate=True, base=None, loss='noise_gap', lam=1.0),
    'R_res': dict(model='rel', feats='v2', edges=True, gate=True, base='cons_v1', loss='noise_gap', lam=1.0),
    'R_-edge': dict(model='rel', feats='v2', edges=False, gate=True, base=None, loss='noise_gap', lam=1.0),
}
NESTED_POOL = [c for c in CONFIGS if c.startswith('P_')]   # unchanged: R_* are not in the nested pool


def load_pools(cond, cfg_path, exclude, label_kind='free', feat_cond=None):
    """feat_cond: read GT-free features of another candidate condition with the same seeds (e.g. 'lowcfg_ss', stage-1
    structures of the same samples); labels and noise floor always come from `cond`."""
    fc = feat_cond or cond
    labels = load_labels(cond)
    objs = json.load(open(cfg_path))['objects']
    pools = []
    for o in objs:
        s = o['short']
        f1p = os.path.join(CR, 'outputs', 'features', fc, f'{s}.npz')
        f2p = os.path.join(HERE, 'outputs', 'features_v2', fc, f'{s}.npz')
        evp = os.path.join(FC, 'outputs', 'eval', cond, 'objects', f'{s}.json')
        if s in exclude or s not in labels or not all(map(os.path.exists, [f1p, f2p, evp])):
            continue
        ev = json.load(open(evp))
        if 'noise_floor_upright' not in ev:
            continue
        f1, f2 = dict(np.load(f1p)), dict(np.load(f2p))
        lab = labels[s]
        K = len(f1['seeds'])
        if K != 16 or not (lab['seeds'][:K] == f1['seeds']).all():
            continue
        q = lab['cd_l2'][:K].astype(np.float64)
        if label_kind == 'cam':   # input-view-consistent re-alignment (scripts/07_relabel_cam.py)
            cp = os.path.join(HERE, 'outputs', 'labels_cam', cond, f'{s}.json')
            if not os.path.exists(cp):
                continue
            lc = json.load(open(cp))
            assert list(lc['seeds']) == list(range(K)) and (f1['seeds'] == np.arange(K)).all(), s
            q = np.asarray(lc['cd_l2_cam'], dtype=np.float64)
        pools.append({'object': s, 'category': o['category'], 'group': o.get('group', s),
                      'q': q, 'F': float(ev['noise_floor_upright']['cd_l2']),
                      'T': load_pool_tensors(f1, f2)})
    return pools


def group_folds(pools, n, seed):
    """Assign groups to n folds, stratified by (majority) category, balancing object counts."""
    rng = np.random.default_rng(seed)
    groups = {}
    for p in pools:
        groups.setdefault(p['group'], []).append(p)
    by_cat = {}
    for g, ps in groups.items():
        by_cat.setdefault(ps[0]['category'], []).append(g)
    load = np.zeros(n)
    fold_of_group = {}
    for cat in sorted(by_cat):
        gs = list(by_cat[cat])
        rng.shuffle(gs)
        gs.sort(key=lambda g: -len(groups[g]))         # big groups first, then fill the emptiest fold
        cat_load = np.zeros(n)
        for g in gs:
            score = cat_load * 1000 + load + rng.random(n) * 1e-3
            k = int(np.argmin(score))
            fold_of_group[g] = k
            cat_load[k] += len(groups[g])
            load[k] += len(groups[g])
    return {p['object']: fold_of_group[p['group']] for p in pools}


class Norm:
    def __init__(self, sf):
        c, v = sf['cand'].flatten(0, 1), sf['view'].flatten(0, 1)
        self.cm, self.cs = c.mean(0), c.std(0) + 1e-6
        self.vm, self.vs = v.mean(0), v.std(0) + 1e-6
        if 'edge' in sf:
            E = sf['edge']
            k = E.shape[1]
            off = ~torch.eye(k, dtype=torch.bool, device=E.device)
            e = E[:, off]                                    # off-diagonal entries [P,k(k-1),F]
            e = e.reshape(-1, e.shape[-1])
            self.em, self.es = e.mean(0), e.std(0) + 1e-6

    def __call__(self, sf):
        out = ((sf['cand'] - self.cm) / self.cs, (sf['view'] - self.vm) / self.vs)
        if 'edge' in sf:
            k = sf['edge'].shape[1]
            eye = torch.eye(k, dtype=torch.bool, device=sf['edge'].device)[None, :, :, None]
            out = out + (((sf['edge'] - self.em) / self.es).masked_fill(eye, 0.0),)
        return out


def batch(T, idx, feats, edges=False):
    sf = subset_features(T, idx)
    fs = FEATS[feats]
    b = {'cand': sf['cand'][..., fs['cand']], 'view': sf['view'][..., fs['view']], 'hc': handcrafted(sf)}
    if edges:
        b['edge'] = edge_features(sf)
    return b


def subsets(K, k, n, seed):
    rng = np.random.default_rng(seed)
    if k == K:
        return [np.arange(K)]
    return [np.sort(rng.choice(K, k, replace=False)) for _ in range(n)]


def rw(q, s):
    """gap-weighted recovery over a batch of pools: q, s [P,k] numpy."""
    k = s.argmax(1)
    sel = q[np.arange(len(q)), k]
    return (q.mean(1) - sel).sum() / (q.mean(1) - q.min(1)).sum()


class Trainer:
    def __init__(self, cfg, args, device):
        self.cfg, self.args, self.dev = cfg, args, device
        self.rel = cfg.get('model') == 'rel'

    def batch(self, T, idx):
        return batch(T, idx, self.cfg['feats'], edges=self.rel)

    def loss(self, s, q, F):
        c = self.cfg
        if c['loss'] == 'tie':
            return noise_aware_loss(s, q, F, lam=None, weighting='uniform')
        l = noise_aware_loss(s, q, F, lam=c['lam'], weighting='gap')
        if c['loss'].endswith('+soft'):
            l = l + soft_recovery_loss(s, q, tau=self.args.tau)
        return l

    def fwd(self, model, b):
        base = b['hc'][self.cfg['base']] if self.cfg['base'] else torch.zeros_like(b['cand'][..., 0])
        x = {'cand': b['cand'], 'view': b['view']}
        if self.rel:
            x['edge'] = b['edge']
            c, v, e = self.norm(x)
            return model(c, v, base, e)
        return model(*self.norm(x), base)

    def fit(self, train, val, seed):
        a, c, dev = self.args, self.cfg, self.dev
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        Ttr = {k: v.to(dev) for k, v in stack_pools([p['T'] for p in train]).items()}
        Tva = {k: v.to(dev) for k, v in stack_pools([p['T'] for p in val]).items()}
        qtr = torch.tensor(np.stack([p['q'] for p in train]), dtype=torch.float32, device=dev)
        Ftr = torch.tensor([p['F'] for p in train], dtype=torch.float32, device=dev)
        P, K = qtr.shape
        full = torch.arange(K, device=dev).expand(P, K)
        b0 = self.batch(Ttr, full)
        self.norm = Norm(b0)
        # fixed validation batches: full pools + 8 subsets of K=8 per pool
        qva = np.stack([p['q'] for p in val])
        vidx = [torch.arange(K).expand(len(val), K)]
        vr = np.random.default_rng(1234)
        vidx += [torch.as_tensor(np.stack([np.sort(vr.choice(K, 8, replace=False)) for _ in val])) for _ in range(8)]
        vb = [(self.batch(Tva, i.to(dev)), qva[np.arange(len(val))[:, None], i.numpy()]) for i in vidx]
        if self.rel:
            model = RelationHead(n_cand=len(FEATS[c['feats']]['cand']), n_view=len(FEATS[c['feats']]['view']),
                                 V=b0['view'].shape[2], n_edge=b0['edge'].shape[-1], d=a.d, dropout=a.dropout,
                                 use_edge=c['edges'], residual=c['base'] is not None, gate=c['gate']).to(dev)
        else:
            model = ConsensusHead(n_cand=len(FEATS[c['feats']]['cand']), n_view=len(FEATS[c['feats']]['view']),
                                  V=b0['view'].shape[2], attn=c['attn'], gate=c['gate'], residual=c['base'] is not None,
                                  d=a.d, dropout=a.dropout).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)

        def vscore():
            model.eval()
            with torch.no_grad():
                r = [rw(q, self.fwd(model, b)[0].cpu().numpy()) for b, q in vb]
            return 0.5 * r[0] + 0.5 * float(np.mean(r[1:]))

        best, best_state, bad, step = vscore(), None, 0, 0
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        best_step = 0
        for step in range(1, a.max_steps + 1):
            model.train()
            Kp = int(rng.integers(getattr(a, 'min_sub', 6), K + 1))
            idx = torch.as_tensor(np.stack([np.sort(rng.choice(K, Kp, replace=False)) for _ in range(P)]), device=dev)
            b = self.batch(Ttr, idx)
            s, _ = self.fwd(model, b)
            l = self.loss(s, qtr.gather(1, idx), Ftr)
            opt.zero_grad()
            l.backward()
            opt.step()
            if step % a.eval_every == 0:
                v = vscore()
                if v > best + 1e-4:
                    best, bad, best_step = v, 0, step
                    best_state = {k: v_.clone() for k, v_ in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= a.patience:
                        break
        model.load_state_dict(best_state)
        model.eval()
        return model, {'best_val': best, 'best_step': best_step, 'stopped': step}

    @torch.no_grad()
    def predict(self, model, T, idx):
        b = self.batch({k: v.to(self.dev) for k, v in T.items()}, idx.to(self.dev))
        s, w = self.fwd(model, b)
        return s.cpu().numpy(), w.cpu().numpy()


def zs(s):
    return (s - s.mean(-1, keepdims=True)) / (s.std(-1, keepdims=True) + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--condition', default='lowcfg')
    ap.add_argument('--config', default=os.path.join(HERE, 'configs', 'objects_all.json'))
    ap.add_argument('--exclude', nargs='*', default=['coffeemaker'])
    ap.add_argument('--configs', nargs='*', default=list(CONFIGS))
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--repeats', type=int, default=2)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=1e-2)
    ap.add_argument('--d', type=int, default=64)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--tau', type=float, default=0.5)
    ap.add_argument('--max_steps', type=int, default=1500)
    ap.add_argument('--eval_every', type=int, default=10)
    ap.add_argument('--patience', type=int, default=20)
    ap.add_argument('--Ks', nargs='*', type=int, default=[4, 8, 16])
    ap.add_argument('--n_subsets', type=int, default=30)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--tag', default='main')
    ap.add_argument('--test_config', default=None,
                    help='external test: train on --config objects, test once on these objects (one fixed fold; '
                         'repeats = different inner validation splits). Training objects sharing a group with a test '
                         'object are dropped from training.')
    ap.add_argument('--labels', default='free', choices=['free', 'cam'],
                    help="'cam': input-view-consistent labels from 07_relabel_cam.py (sensitivity analysis)")
    ap.add_argument('--train_frac', type=float, default=1.0,
                    help='learning curve: keep this fraction of the training GROUPS of each outer fold (val/test fixed)')
    args = ap.parse_args()
    out = os.path.join(HERE, 'outputs', 'results_v2', args.tag)
    os.makedirs(out, exist_ok=True)
    json.dump({**vars(args), 'CONFIGS': {k: CONFIGS[k] for k in args.configs}}, open(os.path.join(out, 'config.json'), 'w'), indent=1)
    dev = torch.device(args.device)

    pools = load_pools(args.condition, args.config, set(args.exclude), args.labels)
    ext_test = None
    if args.test_config:
        tpools = load_pools(args.condition, args.test_config, set(args.exclude), args.labels)
        tnames = {p['object'] for p in tpools}
        tgroups = {p['group'] for p in tpools}
        dropped = [p['object'] for p in pools if p['object'] not in tnames and p['group'] in tgroups]
        pools = [p for p in pools if p['object'] not in tnames and p['group'] not in tgroups] + tpools
        ext_test = tnames
        print(f'external test: {len(tpools)} test pools; dropped {len(dropped)} linked training pools: {dropped}',
              flush=True)
        args.folds = 1
    print(f'{len(pools)} pools, {len(set(p["group"] for p in pools))} groups', flush=True)
    rows, logs = [], []
    test_scores = {}       # (method, repeat, object) -> K=16 scores
    gate_w = {}

    def record(method, rep, p, K, si, q, s, fold):
        m = pool_metrics(q, s)
        m.update(method=method, repeat=rep, object=p['object'], category=p['category'], group=p['group'], K=K,
                 subset=si, fold=fold)
        rows.append(m)

    sub_idx = {(p['object'], K): subsets(16, K, args.n_subsets, zlib.crc32(p['object'].encode())) for p in pools
               for K in args.Ks}
    # hand-crafted selectors (fold-independent) + oracle
    hc_scores = {}
    for p in pools:
        T1 = {k: v[None] for k, v in p['T'].items()}
        for K in args.Ks:
            idx = torch.as_tensor(np.stack(sub_idx[(p['object'], K)]))
            Tb = {k: v.expand(len(idx), *v.shape[1:]) for k, v in T1.items()}
            hc = handcrafted(subset_features(Tb, idx))
            for name, s in hc.items():
                hc_scores[(name, p['object'], K)] = s.numpy()
    hc_names = sorted({n for (n, o, k) in hc_scores})
    t0 = time.time()
    for rep in range(args.repeats):
        if ext_test is not None:
            fold = {p['object']: 0 if p['object'] in ext_test else -1 for p in pools}
        else:
            fold = group_folds(pools, args.folds, seed=rep)
        for p in pools:
            for K in args.Ks:
                for si, idx in enumerate(sub_idx[(p['object'], K)]):
                    q = p['q'][idx]
                    for name in hc_names:
                        record('A_' + name, rep, p, K, si, q, hc_scores[(name, p['object'], K)][si], fold[p['object']])
                    record('oracle', rep, p, K, si, q, -q, fold[p['object']])
        for k in range(args.folds):
            test = [p for p in pools if fold[p['object']] == k]
            rest = [p for p in pools if fold[p['object']] != k]
            # A_trainsel: best hand-crafted selector on this fold's training objects (K = 16)
            q_rest = np.stack([p['q'] for p in rest])
            best_hc = max(hc_names, key=lambda n: rw(q_rest, np.stack([hc_scores[(n, p['object'], 16)][0] for p in rest])))
            for p in test:
                for K in args.Ks:
                    for si, idx in enumerate(sub_idx[(p['object'], K)]):
                        record('A_trainsel', rep, p, K, si, p['q'][idx], hc_scores[(best_hc, p['object'], K)][si], k)
            logs.append({'repeat': rep, 'fold': k, 'A_trainsel': best_hc})
            inner = group_folds(rest, 5, seed=100 + 10 * rep + k)
            val = [p for p in rest if inner[p['object']] == 0]
            train = [p for p in rest if inner[p['object']] != 0]
            if args.train_frac < 1:
                gs = sorted({p['group'] for p in train})
                keep = set(np.random.default_rng(7000 + 10 * rep + k).permutation(gs)[:max(4, round(args.train_frac * len(gs)))])
                train = [p for p in train if p['group'] in keep]
            logs.append({'repeat': rep, 'fold': k, 'n_train': len(train), 'n_val': len(val)})
            fold_val = {}
            fold_pred = {}
            for cname in args.configs:
                tr = Trainer(CONFIGS[cname], args, dev)
                preds = {}
                vals = []
                for seed in range(args.seeds):
                    model, info = tr.fit(train, val, seed=1000 * rep + 10 * k + seed)
                    vals.append(info['best_val'])
                    logs.append({'repeat': rep, 'fold': k, 'config': cname, 'seed': seed, **info})
                    for p in test:
                        for K in args.Ks:
                            idx = torch.as_tensor(np.stack(sub_idx[(p['object'], K)]))
                            Tb = {kk: v[None].expand(len(idx), *v.shape) for kk, v in p['T'].items()}
                            s, w = tr.predict(model, Tb, idx)
                            preds.setdefault((p['object'], K), []).append(s)
                            if K == 16:
                                gate_w[f'{cname}|{rep}|{seed}|{p["object"]}'] = w[0]
                fold_val[cname] = float(np.mean(vals))
                fold_pred[cname] = preds
                for p in test:
                    for K in args.Ks:
                        S = np.stack(preds[(p['object'], K)])          # [seeds, n_sub, k]
                        for si, idx in enumerate(sub_idx[(p['object'], K)]):
                            q = p['q'][idx]
                            for seed in range(args.seeds):
                                record(f'{cname}|s{seed}', rep, p, K, si, q, S[seed, si], k)
                            record(f'{cname}|ens', rep, p, K, si, q, zs(S[:, si]).mean(0), k)
                        if K == 16:
                            test_scores[f'{cname}|ens|{rep}|{p["object"]}'] = zs(S[:, 0]).mean(0)
                print(f'rep {rep} fold {k} {cname}: val {fold_val[cname]:.3f} ({time.time() - t0:.0f}s)', flush=True)
            cands = [c for c in NESTED_POOL if c in fold_val]
            if cands:
                pick = max(cands, key=lambda c: fold_val[c])
                logs.append({'repeat': rep, 'fold': k, 'nested_pick': pick, 'fold_val': fold_val})
                for p in test:
                    for K in args.Ks:
                        S = np.stack(fold_pred[pick][(p['object'], K)])
                        for si, idx in enumerate(sub_idx[(p['object'], K)]):
                            record('nested|ens', rep, p, K, si, p['q'][idx], zs(S[:, si]).mean(0), k)
        # write incrementally after every repeat
        with open(os.path.join(out, 'per_pool_metrics.csv'), 'w', newline='') as fh:
            wr = csv.DictWriter(fh, list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        json.dump(logs, open(os.path.join(out, 'train_logs.json'), 'w'))
        np.savez_compressed(os.path.join(out, 'test_scores.npz'), **test_scores)
        np.savez_compressed(os.path.join(out, 'gate_weights.npz'), **gate_w)
        json.dump({p['object']: {'q': p['q'].tolist(), 'F': p['F'], 'category': p['category'], 'group': p['group']}
                   for p in pools}, open(os.path.join(out, 'pools.json'), 'w'))
    print('wrote', out, flush=True)


if __name__ == '__main__':
    main()
