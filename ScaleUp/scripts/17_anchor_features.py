"""Cheap stage-1 verifier features: anchor registration instead of all-pairs 3D alignment.

The v1 extractor aligns every candidate pair (N(N-1)/2 similarity-ICP calls, 0.41 s each) to get the pairwise CD
matrix and the medoid, then aligns every candidate to the medoid (N-1 more calls). Here every candidate is aligned
once to an anchor (candidate 0; N-1 calls). Pairwise CDs are then plain Chamfer distances in that shared frame, the
medoid is taken from them, and the medoid registration is obtained by composing transforms (no further ICP).
Everything downstream (pose recovery, renders, view measures, v2 features) is unchanged.

Output: ConsensusRanker/outputs/features/<dst>/<obj>.npz, where samples/<dst> is a symlink to samples/<src>, so
scripts/03_extra_features.py --condition <dst> adds the v2 features unchanged.
"""
import argparse
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CR = os.path.join(os.path.dirname(HERE), 'ConsensusRanker')
spec = importlib.util.spec_from_file_location('fx', os.path.join(CR, 'scripts', '01_extract_features.py'))
fx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fx)
STATE = {}
_align = fx.align


def anchor_pairwise(pts_a, pts_e, K):
    T = [np.eye(4)] + [_align(pts_a[k], pts_a[0])['M'] for k in range(1, K)]
    P = [fx.transform_points(T[k], pts_e[k]) for k in range(K)]
    pw = np.full((K, K), np.nan)
    for i in range(K):
        for j in range(i + 1, K):
            pw[i, j] = pw[j, i] = fx.chamfer_fscore(P[i], P[j])['cd_l2']
    STATE.update(T=T, idx={id(p): k for k, p in enumerate(pts_a)})
    return pw


def composed_align(src, tgt, **kw):
    i, j = STATE.get('idx', {}).get(id(src)), STATE.get('idx', {}).get(id(tgt))
    if i is None or j is None:
        return _align(src, tgt, **kw)
    M = np.linalg.inv(STATE['T'][j]) @ STATE['T'][i]
    return {'M': M, 'cd_l2': fx.chamfer_fscore(fx.transform_points(M, src), tgt)['cd_l2']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=os.path.join(HERE, 'configs', 'objects_heldout250.json'))
    ap.add_argument('--src', default='lowcfg_ss')
    ap.add_argument('--dst', default='lowcfg_ssa')
    ap.add_argument('--objects', nargs='*')
    ap.add_argument('--K', type=int, default=16)
    a = ap.parse_args()
    link = os.path.join(fx.SAMPLES_DIR, a.dst)
    if not os.path.exists(link):
        os.symlink(a.src, link)
    fx.EVAL_DIR = '/nonexistent'          # never reuse a cached all-pairs block
    fx.pairwise_cd, fx.align = anchor_pairwise, composed_align
    rend, lp = fx.BatchRenderer(), fx.LPIPSMetric()
    od = os.path.join(CR, 'outputs', 'features', a.dst)
    os.makedirs(od, exist_ok=True)
    for o in fx.load_objects(a.config, only=a.objects):
        p = os.path.join(od, f"{o['short']}.npz")
        if os.path.exists(p):
            continue
        STATE.clear()
        out = fx.process(o, a.dst, rend, lp, a)
        np.savez_compressed(p, **out)
        print(f"[{a.dst}] {o['short']}: ref {out['ref']} in_iou {out['in_iou'].mean():.3f} {out['seconds']:.1f}s",
              flush=True)


if __name__ == '__main__':
    main()
