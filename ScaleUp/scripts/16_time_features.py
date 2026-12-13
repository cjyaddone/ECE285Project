"""Verifier feature cost on this GPU, for the cascade compute model (PLAN_CASCADE.md).

The v1 extractor's cost has a per-pair part (pairwise 3D alignment, K(K-1)/2 calls) and a per-candidate part
(registration to the medoid, pose search, renders). For the final meshes the pairwise block was cached from the
evaluation run, so the logged per-object times omit it; here the cache is disabled and both parts are timed for the
stage-1 (lowcfg_ss) and final (lowcfg) meshes of the same objects, on an idle GPU, one process. The v2 features
(03_extra_features.py) are timed too and added to the per-candidate cost. lowcfg_ssa is the anchor-registration
variant (17_anchor_features.py): N-1 alignments, so its whole cost is counted per candidate.
Output: outputs/results_v2/cascade/feature_times.json
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CR = os.path.join(os.path.dirname(HERE), 'ConsensusRanker')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


fx = load('fx', os.path.join(CR, 'scripts', '01_extract_features.py'))
v2 = load('v2', os.path.join(HERE, 'scripts', '03_extra_features.py'))
an = load('an', os.path.join(HERE, 'scripts', '17_anchor_features.py'))
OBJS = ['dragon2h', 'fry_pan', 'colton_chukka', 'dino5']
K = 16


def main():
    import torch
    fx.EVAL_DIR = '/nonexistent'                     # force the pairwise block to be computed
    an.fx.EVAL_DIR = '/nonexistent'
    an.fx.pairwise_cd, an.fx.align = an.anchor_pairwise, an.composed_align
    t_pw = []
    orig = fx.pairwise_cd

    def timed(*a, **k):
        torch.cuda.synchronize(); t0 = time.time()
        r = orig(*a, **k)
        torch.cuda.synchronize(); t_pw.append(time.time() - t0)
        return r
    fx.pairwise_cd = timed
    rend, lp, dino = fx.BatchRenderer(), fx.LPIPSMetric(), v2.load_dino()
    objs = {o['short']: o for o in fx.load_objects(os.path.join(HERE, 'configs', 'objects_heldout250.json'))}
    args = type('A', (), {'K': K})()
    fx.process(objs[OBJS[0]], 'lowcfg', rend, lp, args)          # warm-up
    v2.process(objs[OBJS[0]], 'lowcfg', rend, dino, args)
    res = {}
    for cond in ['lowcfg_ss', 'lowcfg']:
        tot, pw, t2 = [], [], []
        for n in OBJS:
            t_pw.clear()
            out = fx.process(objs[n], cond, rend, lp, args)
            o2 = v2.process(objs[n], cond, rend, dino, args)
            tot.append(out['seconds']); pw.append(t_pw[0]); t2.append(o2['seconds'])
            print(f'{cond} {n}: v1 {out["seconds"]:.1f}s (pairwise {t_pw[0]:.1f}s), v2 {o2["seconds"]:.1f}s', flush=True)
        res[cond] = dict(v1_total_s=float(np.mean(tot)), pairwise_s=float(np.mean(pw)), v2_total_s=float(np.mean(t2)),
                         per_pair_s=float(np.mean(pw)) / (K * (K - 1) / 2),
                         per_cand_s=float(np.mean(tot) - np.mean(pw) + np.mean(t2)) / K, n=len(OBJS), K=K)
    ta = []
    for n in OBJS:
        an.STATE.clear()
        out = an.fx.process(objs[n], 'lowcfg_ssa', rend, lp, args)
        ta.append(out['seconds'])
        print(f'lowcfg_ssa {n}: v1 {out["seconds"]:.1f}s', flush=True)
    res['lowcfg_ssa'] = dict(v1_total_s=float(np.mean(ta)), v2_total_s=res['lowcfg_ss']['v2_total_s'],
                             per_pair_s=0.0, per_cand_s=float(np.mean(ta) + res['lowcfg_ss']['v2_total_s']) / K,
                             n=len(OBJS), K=K)
    out = os.path.join(HERE, 'outputs', 'results_v2', 'cascade', 'feature_times.json')
    json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    sys.exit(main())
