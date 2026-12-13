"""Input-view-consistent labels (secondary analysis; rule fixed 2026-11-13, before any batch-3 label exists).

Problem: the evaluation aligner (FeasibilityCheck pilot.align: coarse rotation search, similarity ICP from the 8 best
coarse rotations, keep the min-Chamfer solution) can rotate a candidate into an orientation that contradicts the input
image, e.g. flipping an elongated tool end-for-end. 18/176 objects had a median recovered-camera error > 40 deg, and
for those the aligned candidates reproduce the GT input silhouette much worse than for the other objects.

Rule (no free parameters tuned on outcomes):
  1. same coarse search + similarity ICP, from the 24 best coarse rotations (the 8 of the original are a subset);
  2. render every ICP solution from the GT input camera; view score = mask IoU - LPIPS vs the GT input view;
  3. keep solutions with view score >= best - VIEW_TOL; among them take the min-Chamfer one.
Label: CD-L2 on the same 10k-point samples (same seeds) as FeasibilityCheck 04_evaluate.py under that alignment.
Output: outputs/labels_cam/<cond>/<short>.json (resumable, one file per object).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FC = os.path.join(os.path.dirname(HERE), 'FeasibilityCheck')
sys.path.insert(0, FC)
from pilot.align import CANDIDATES, _apply, _nn, _umeyama, chamfer_l2_batched, rotation_angle_deg  # noqa: E402
from pilot.common import GT_DIR, SAMPLES_DIR, load_objects  # noqa: E402
from pilot.meshio import load_npz, load_trellis_glb, normalize_unit_box, sample_surface  # noqa: E402
from pilot.metrics import LPIPSMetric, chamfer_fscore, mask_iou  # noqa: E402
from pilot.render import Renderer  # noqa: E402

N_ALIGN, N_EVAL = 4096, 10000
TOP_K = 24
VIEW_TOL = 0.03


def align_all(src, tgt, top_k=TOP_K, icp_iters=40, n_coarse=1024, trim=0.9, seed=0):
    """pilot.align.align, but returns every ICP solution: list of (M 4x4, cd_l2 on the given points)."""
    dev = src.device
    g = torch.Generator(device=dev).manual_seed(seed)
    Rc = torch.as_tensor(CANDIDATES, dtype=torch.float32, device=dev)
    sub_s = src[torch.randperm(len(src), generator=g, device=dev)[:n_coarse]]
    sub_t = tgt[torch.randperm(len(tgt), generator=g, device=dev)[:n_coarse]]
    P = sub_s[None] @ Rc.transpose(1, 2)
    lo, hi = P.min(1).values, P.max(1).values
    sc = 1.0 / (hi - lo).amax(-1)
    t0 = -(lo + hi) / 2 * sc[:, None]
    scores = torch.cat([chamfer_l2_batched(_apply(sub_s[None].expand(len(c), -1, -1), sc[c], Rc[c], t0[c]),
                                           sub_t[None].expand(len(c), -1, -1))
                        for c in torch.arange(len(Rc), device=dev).split(48)])
    best = scores.argsort()[:top_k]
    s, R, t = sc[best], Rc[best], t0[best]
    B = len(best)
    X, T = src[None].expand(B, -1, -1), tgt[None].expand(B, -1, -1)
    ar = torch.arange(B, device=dev)[:, None]
    for _ in range(icp_iters):
        Y = _apply(X, s, R, t)
        d_st, i_st = _nn(Y, T)
        d_ts, i_ts = _nn(T, Y)
        a = torch.cat([X, X[ar, i_ts]], 1)
        b = torch.cat([T[ar, i_st], T], 1)
        r = torch.cat([d_st, d_ts], 1)
        w = (r <= torch.quantile(r, trim, dim=1, keepdim=True)).float()
        s, R, t = _umeyama(a, b, w)
    cd = chamfer_l2_batched(_apply(X, s, R, t), T)
    out = []
    for k in range(B):
        M = np.eye(4)
        M[:3, :3] = (s[k] * R[k]).double().cpu().numpy()
        M[:3, 3] = t[k].double().cpu().numpy()
        out.append((M, float(cd[k])))
    return out


def tp(M, pts):
    Mt = torch.as_tensor(M, dtype=pts.dtype, device=pts.device)
    return pts @ Mt[:3, :3].T + Mt[:3, 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=os.path.join(HERE, 'configs', 'objects_all.json'))
    ap.add_argument('--objects', nargs='*')
    ap.add_argument('--cond', default='lowcfg')
    ap.add_argument('--K', type=int, default=16)
    a = ap.parse_args()
    outd = os.path.join(HERE, 'outputs', 'labels_cam', a.cond)
    os.makedirs(outd, exist_ok=True)
    ren, lp = Renderer(), LPIPSMetric()
    from PIL import Image
    for o in load_objects(a.config, only=a.objects):
        dst = os.path.join(outd, f"{o['short']}.json")
        sdir = os.path.join(SAMPLES_DIR, a.cond, o['short'])
        if os.path.exists(dst) or not all(os.path.exists(os.path.join(sdir, f'seed_{s:02d}.glb')) for s in range(a.K)):
            continue
        t0 = time.time()
        gdir = os.path.join(GT_DIR, o['short'])
        gt = load_npz(os.path.join(gdir, 'gt_mesh.npz'))
        gt_align = sample_surface(gt.verts, gt.faces, N_ALIGN, seed=1)
        gt_eval = sample_surface(gt.verts, gt.faces, N_EVAL, seed=2)
        cam = json.load(open(os.path.join(gdir, 'cameras.json')))['cameras']['input']
        rgba = np.asarray(Image.open(os.path.join(gdir, 'input.png')), dtype=np.float32) / 255.0
        g_alpha = rgba[..., 3]
        g_rgb = rgba[..., :3] * g_alpha[..., None] + (1 - g_alpha[..., None])
        rec = {k: [] for k in ['seeds', 'cd_l2_cam', 'cd_l2_free', 'changed', 'iou_in_cam', 'iou_in_free',
                               'lpips_in_cam', 'lpips_in_free', 'rot_change_deg', 'M_cam', 'M_free', 'M_raw']}
        for s in range(a.K):
            mesh = load_trellis_glb(os.path.join(sdir, f'seed_{s:02d}.glb'))
            Mn = normalize_unit_box(mesh.verts)
            mesh = mesh.transformed(Mn)
            src = sample_surface(mesh.verts, mesh.faces, N_ALIGN, seed=300 + s)
            ev = sample_surface(mesh.verts, mesh.faces, N_EVAL, seed=400 + s)
            sols = align_all(src, gt_align)
            imgs, ious = [], []
            for M, _ in sols:
                rgb, al = ren.render(mesh.transformed(M), cam)
                imgs.append(rgb)
                ious.append(mask_iou(al, g_alpha))
            lps = np.concatenate([lp(imgs[i:i + 8], [g_rgb] * len(imgs[i:i + 8])) for i in range(0, len(imgs), 8)])
            view = np.array(ious) - lps
            cds = np.array([c for _, c in sols])
            i_free = int(cds[:8].argmin())               # = original evaluation rule (best of the 8 best coarse starts)
            ok = np.where(view >= view.max() - VIEW_TOL)[0]
            i_cam = int(ok[cds[ok].argmin()])
            Mf, Mc = sols[i_free][0], sols[i_cam][0]
            Rf = Mf[:3, :3] / np.cbrt(np.linalg.det(Mf[:3, :3]))
            Rc = Mc[:3, :3] / np.cbrt(np.linalg.det(Mc[:3, :3]))
            rec['seeds'].append(s)
            rec['cd_l2_free'].append(chamfer_fscore(tp(Mf, ev), gt_eval)['cd_l2'])
            rec['cd_l2_cam'].append(chamfer_fscore(tp(Mc, ev), gt_eval)['cd_l2'] if i_cam != i_free else rec['cd_l2_free'][-1])
            rec['changed'].append(bool(i_cam != i_free))
            rec['iou_in_cam'].append(float(ious[i_cam])); rec['iou_in_free'].append(float(ious[i_free]))
            rec['lpips_in_cam'].append(float(lps[i_cam])); rec['lpips_in_free'].append(float(lps[i_free]))
            rec['rot_change_deg'].append(rotation_angle_deg(Rc @ Rf.T))
            rec['M_cam'].append(Mc.tolist()); rec['M_free'].append(Mf.tolist()); rec['M_raw'].append(Mn.tolist())
        json.dump({'object': o['short'], 'category': o['category'], 'rule': {'top_k': TOP_K, 'view_tol': VIEW_TOL},
                   **rec}, open(dst, 'w'))
        ch = np.array(rec['changed'])
        print(f"{o['short']:20s} changed {ch.sum():2d}/16  med rot change {np.median(np.array(rec['rot_change_deg'])[ch]) if ch.any() else 0:6.1f}"
              f"  iou {np.mean(rec['iou_in_free']):.3f}->{np.mean(rec['iou_in_cam']):.3f}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == '__main__':
    main()
