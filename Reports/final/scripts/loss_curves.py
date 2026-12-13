"""Training/validation curves for the report (Reports/final/data/loss_curves.json).

Re-runs the pooled cross-validation setup of ScaleUp/scripts/04_train_eval_v2.py (objects_all3, repeat 0, 5 group
folds, the same inner train/validation split and seed 0 per fold) for RelHead (R_full), MLP (M_v1) and SetTF (P_full),
with the original Trainer. The only change is logging: training runs the full --max_steps without early stopping,
recording the training loss at every step and, every eval_every steps, the validation loss (same noise-aware loss on
the full validation pools) and the validation selection score used for early stopping (mean of R_w on full pools and
on K=8 subsets). The step the original patience rule would have stopped at is recorded too.

Run with the project environment:  conda activate trellis; python Reports/final/scripts/loss_curves.py
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.dirname(HERE)
PROJ = os.path.dirname(os.path.dirname(FINAL))
SCALE = os.path.join(PROJ, 'ScaleUp')
spec = importlib.util.spec_from_file_location('tr', os.path.join(SCALE, 'scripts', '04_train_eval_v2.py'))
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)


class LoggingTrainer(tr.Trainer):
    def fit_logged(self, train, val, seed):
        a, c, dev = self.args, self.cfg, self.dev
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        Ttr = {k: v.to(dev) for k, v in tr.stack_pools([p['T'] for p in train]).items()}
        Tva = {k: v.to(dev) for k, v in tr.stack_pools([p['T'] for p in val]).items()}
        qtr = torch.tensor(np.stack([p['q'] for p in train]), dtype=torch.float32, device=dev)
        Ftr = torch.tensor([p['F'] for p in train], dtype=torch.float32, device=dev)
        qva_t = torch.tensor(np.stack([p['q'] for p in val]), dtype=torch.float32, device=dev)
        Fva = torch.tensor([p['F'] for p in val], dtype=torch.float32, device=dev)
        P, K = qtr.shape
        b0 = self.batch(Ttr, torch.arange(K, device=dev).expand(P, K))
        self.norm = tr.Norm(b0)
        qva = np.stack([p['q'] for p in val])
        vidx = [torch.arange(K).expand(len(val), K)]
        vr = np.random.default_rng(1234)
        vidx += [torch.as_tensor(np.stack([np.sort(vr.choice(K, 8, replace=False)) for _ in val])) for _ in range(8)]
        vb = [(self.batch(Tva, i.to(dev)), qva[np.arange(len(val))[:, None], i.numpy()]) for i in vidx]
        if self.rel:
            model = tr.RelationHead(n_cand=len(tr.FEATS[c['feats']]['cand']), n_view=len(tr.FEATS[c['feats']]['view']),
                                    V=b0['view'].shape[2], n_edge=b0['edge'].shape[-1], d=a.d, dropout=a.dropout,
                                    use_edge=c['edges'], residual=c['base'] is not None, gate=c['gate']).to(dev)
        else:
            model = tr.ConsensusHead(n_cand=len(tr.FEATS[c['feats']]['cand']), n_view=len(tr.FEATS[c['feats']]['view']),
                                     V=b0['view'].shape[2], attn=c['attn'], gate=c['gate'],
                                     residual=c['base'] is not None, d=a.d, dropout=a.dropout).to(dev)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)

        def evaluate():
            model.eval()
            with torch.no_grad():
                r = [tr.rw(q, self.fwd(model, b)[0].cpu().numpy()) for b, q in vb]
                vl = float(self.loss(self.fwd(model, vb[0][0])[0], qva_t, Fva))
            return 0.5 * r[0] + 0.5 * float(np.mean(r[1:])), vl

        log = {'train_loss': [], 'eval_step': [], 'val_loss': [], 'val_score': [], 'n_params': n_params}
        v, vl = evaluate()
        log['eval_step'].append(0); log['val_score'].append(v); log['val_loss'].append(vl)
        best, bad, best_step, stop_step = v, 0, 0, None
        for step in range(1, a.max_steps + 1):
            model.train()
            Kp = int(rng.integers(getattr(a, 'min_sub', 6), K + 1))
            idx = torch.as_tensor(np.stack([np.sort(rng.choice(K, Kp, replace=False)) for _ in range(P)]), device=dev)
            s, _ = self.fwd(model, self.batch(Ttr, idx))
            l = self.loss(s, qtr.gather(1, idx), Ftr)
            opt.zero_grad()
            l.backward()
            opt.step()
            log['train_loss'].append(float(l))
            if step % a.eval_every == 0:
                v, vl = evaluate()
                log['eval_step'].append(step); log['val_score'].append(v); log['val_loss'].append(vl)
                if stop_step is None:          # the original patience rule, tracked but not applied
                    if v > best + 1e-4:
                        best, bad, best_step = v, 0, step
                    else:
                        bad += 1
                        if bad >= a.patience:
                            stop_step = step
        log.update(best_step=best_step, stop_step=stop_step or a.max_steps, best_val=best)
        return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', nargs='*', default=['R_full', 'M_v1', 'P_full'])
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--max_steps', type=int, default=1500)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--out', default=os.path.join(FINAL, 'data', 'loss_curves.json'))
    cli = ap.parse_args()
    args = argparse.Namespace(lr=1e-3, wd=1e-2, d=64, dropout=0.1, tau=0.5, max_steps=cli.max_steps,
                              eval_every=10, patience=20)
    dev = torch.device(cli.device)
    os.chdir(SCALE)
    pools = tr.load_pools('lowcfg', os.path.join(SCALE, 'configs', 'objects_all3.json'), {'coffeemaker'}, 'free')
    fold = tr.group_folds(pools, 5, seed=0)                       # repeat 0
    out = {'meta': {'pools': len(pools), 'max_steps': cli.max_steps, 'eval_every': 10, 'patience': 20}, 'runs': []}
    t0 = time.time()
    for k in range(cli.folds):
        rest = [p for p in pools if fold[p['object']] != k]
        inner = tr.group_folds(rest, 5, seed=100 + k)
        val = [p for p in rest if inner[p['object']] == 0]
        train = [p for p in rest if inner[p['object']] != 0]
        for cname in cli.configs:
            t = LoggingTrainer(tr.CONFIGS[cname], args, dev)
            log = t.fit_logged(train, val, seed=10 * k)
            log.update(config=cname, fold=k, n_train=len(train), n_val=len(val))
            out['runs'].append(log)
            print(f'fold {k} {cname}: params {log["n_params"]}, best step {log["best_step"]}, '
                  f'early stop {log["stop_step"]}, best val {log["best_val"]:.3f}  ({time.time() - t0:.0f}s)', flush=True)
            os.makedirs(os.path.dirname(cli.out), exist_ok=True)
            json.dump(out, open(cli.out, 'w'))


if __name__ == '__main__':
    sys.exit(main())
