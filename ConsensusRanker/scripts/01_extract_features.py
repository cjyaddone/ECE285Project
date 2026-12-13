"""GT-free test-time feature extraction for each candidate pool (object x condition).

Test-time inputs only: the input RGBA image, the known FOV (40 deg) and a nominal camera distance, and the K candidate
GLBs. NO ground-truth mesh, NO GT camera pose, NO GT-aligned metric is read here.

Per pool:
  1. Normalize every candidate to the unit box (raw TRELLIS frame).
  2. Cross-sample registration: reference r = medoid of the pairwise sample-to-sample CD matrix (GT-free; reused from
     FeasibilityCheck 04_evaluate 'pairwise.cd_l2', recomputed if absent); every candidate is similarity-aligned to r
     with the pilot aligner (pilot/align.py).
  3. Input-pose recovery: grid over azimuth (5 deg) x elevation (0..45, 5 deg) on the registered candidates, each pose
     scored by mean silhouette IoU vs the input alpha after fitting image-plane scale+shift from silhouette boxes
     (midterm Eq. 3). Then per-candidate local refinement (+-20 deg az, +-10 deg el, 2.5 deg steps).
  4. Render each candidate at V = 9 views defined relative to ITS recovered input pose (input, 4 oblique, 2 side,
     rear, high rear) -> silhouette + depth at 128^2; input view also at 512^2 RGB for LPIPS and IoU.
  5. Store pairwise per-view matrices so features for any candidate subset can be recomputed exactly (ranker/features.py).

Output: outputs/features/<condition>/<object>.npz
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FC = os.path.join(os.path.dirname(HERE), 'FeasibilityCheck')
sys.path[:0] = [FC, HERE]
from pilot.align import align, transform_points  # noqa: E402
from pilot.common import EVAL_DIR, GT_DIR, SAMPLES_DIR, load_objects  # noqa: E402
from pilot.meshio import load_trellis_glb, normalize_unit_box, sample_surface  # noqa: E402
from pilot.metrics import LPIPSMetric, chamfer_fscore  # noqa: E402
from ranker.render import BatchRenderer, mask_bbox, mvp_matrix, soft_iou  # noqa: E402

N_ALIGN = 4096
SEARCH_RES = 128
VIEW_RES = 128
# (name, azimuth offset from recovered input azimuth, elevation or None = recovered input elevation)
VIEWS = [('input', 0, None), ('obl45', 45, 10), ('side90', 90, 25), ('obl135', 135, 10), ('rear', 180, 20),
         ('obl225', 225, 10), ('side270', 270, 25), ('obl315', 315, 10), ('rear_high', 180, 55)]


def load_input(gt_dir):
    """The test-time observation: input RGBA (rendered once by 02_render_gt.py; only the PNG is used)."""
    rgba = np.asarray(Image.open(os.path.join(gt_dir, 'input.png')), dtype=np.float32) / 255.0
    a = rgba[..., 3]
    return rgba[..., :3] * a[..., None] + (1 - a[..., None]), a


def fit_affine(sil, target_bbox):
    """Image-plane scale a and NDC shift b mapping sil's box onto the target box (per batch element)."""
    cx, cy, s = mask_bbox(sil)
    tx, ty, ts = target_bbox
    a = ts / s.clamp(min=1e-3)
    return a, tx - a * cx, ty - a * cy


def warp(sil, a, bx, by):
    """Apply the image-plane affine to rendered masks [B,H,W] (equivalent to re-rendering with the fitted camera)."""
    B = sil.shape[0]
    theta = torch.zeros(B, 2, 3, device=sil.device)
    theta[:, 0, 0] = 1 / a
    theta[:, 1, 1] = 1 / a
    theta[:, 0, 2] = -bx / a
    theta[:, 1, 2] = by / a          # grid y points down, NDC y points up
    grid = F.affine_grid(theta, (B, 1, *sil.shape[-2:]), align_corners=False)
    return F.grid_sample(sil[:, None], grid, align_corners=False, padding_mode='zeros')[:, 0]


def pose_scores(rend, mesh, poses, alpha_s, tbox):
    mv = [mvp_matrix(az, el) for az, el in poses]
    sil, _ = rend.sil_depth(mesh, np.stack([m for m, _ in mv]), np.stack([w for _, w in mv]), res=SEARCH_RES,
                            want_depth=False)
    a, bx, by = fit_affine(sil, tbox)
    iou = soft_iou(warp(sil, a, bx, by), alpha_s[None].expand_as(sil))
    empty = sil.flatten(1).amax(1) < 0.5
    iou[empty] = 0
    return iou, a, bx, by


def pairwise_cd(pts_a, pts_e, K):
    pw = np.full((K, K), np.nan)
    for i in range(K):
        for j in range(i + 1, K):
            r = align(pts_a[i], pts_a[j])
            pw[i, j] = pw[j, i] = chamfer_fscore(transform_points(r['M'], pts_e[i]), pts_e[j])['cd_l2']
    return pw


def process(o, cond, rend, lp, args):
    t0 = time.time()
    sdir = os.path.join(SAMPLES_DIR, cond, o['short'])
    seeds = sorted(int(f[5:7]) for f in os.listdir(sdir) if f.startswith('seed_') and f.endswith('.glb'))[:args.K]
    K = len(seeds)
    meshes, pts = [], []
    for s in seeds:
        m = load_trellis_glb(os.path.join(sdir, f'seed_{s:02d}.glb'))
        m = m.transformed(normalize_unit_box(m.verts))
        meshes.append(m)
        pts.append(sample_surface(m.verts, m.faces, N_ALIGN, seed=300 + s))

    # ---- 3D pairwise consensus (GT-free) ----
    ev_json = os.path.join(EVAL_DIR, cond, 'objects', f"{o['short']}.json")
    pw = None
    if os.path.exists(ev_json):
        info = json.load(open(ev_json))['pairwise']   # only the sample-to-sample block is read
        if info['seeds'][:K] == seeds:
            pw = np.array(info['cd_l2'])[:K, :K]
    if pw is None:
        pts_e = [sample_surface(m.verts, m.faces, 10000, seed=400 + s) for m, s in zip(meshes, seeds)]
        pw = pairwise_cd(pts, pts_e, K)
    ref = int(np.nanmean(pw, 1).argmin())

    # ---- register all candidates to the medoid ----
    reg, reg_cd, reg_M = [], [], []
    for k in range(K):
        if k == ref:
            reg.append(meshes[k]); reg_cd.append(0.0); reg_M.append(np.eye(4)); continue
        r = align(pts[k], pts[ref])
        reg.append(meshes[k].transformed(r['M'])); reg_cd.append(r['cd_l2']); reg_M.append(r['M'])

    # ---- input pose recovery ----
    rgb_in, alpha_in = load_input(os.path.join(GT_DIR, o['short']))
    alpha_t = torch.as_tensor(alpha_in, device='cuda')
    alpha_s = F.interpolate(alpha_t[None, None], size=(SEARCH_RES, SEARCH_RES), mode='area')[0, 0]
    tbox = mask_bbox(alpha_s)
    grid = [(az, el) for az in range(0, 360, 5) for el in range(0, 50, 5)]
    total = torch.zeros(len(grid), device='cuda')
    for k in range(K):
        total += pose_scores(rend, reg[k], grid, alpha_s, tbox)[0]
    az0, el0 = grid[int(total.argmax())]
    local = [(az0 + daz, el0 + del_) for daz in np.arange(-20, 20.1, 2.5) for del_ in np.arange(-10, 10.1, 2.5)]
    poses = []
    for k in range(K):
        iou, a, bx, by = pose_scores(rend, reg[k], local, alpha_s, tbox)
        i = int(iou.argmax())
        poses.append([local[i][0] % 360, local[i][1], float(a[i]), float(bx[i]), float(by[i])])
    poses = np.array(poses)

    # ---- input-view fidelity at full resolution ----
    in_iou, in_lpips, thumbs = np.zeros(K), np.zeros(K), []
    for k in range(K):
        az, el, a, bx, by = poses[k]
        mvp, w2c = mvp_matrix(az, el, a, (bx, by))
        rgb, al = rend.rgb(reg[k], mvp, np.linalg.inv(w2c), res=512)
        in_iou[k] = float(((al > 0.5) & (alpha_in > 0.5)).sum() / max(((al > 0.5) | (alpha_in > 0.5)).sum(), 1))
        in_lpips[k] = float(lp([rgb], [rgb_in])[0])
        thumbs.append((np.asarray(Image.fromarray((rgb * 255).astype(np.uint8)).resize((128, 128))) ))

    # ---- multi-view silhouettes and depth, views relative to each candidate's recovered pose ----
    V = len(VIEWS)
    S = torch.zeros(V, K, VIEW_RES, VIEW_RES, device='cuda')
    D = torch.zeros_like(S)
    for k in range(K):
        az, el, a, bx, by = poses[k]
        mv = [mvp_matrix(az + daz, el if e is None else e, a, (bx, by) if e is None else (0.0, 0.0))
              for _, daz, e in VIEWS]
        s, d = rend.sil_depth(reg[k], np.stack([m for m, _ in mv]), np.stack([w for _, w in mv]), res=VIEW_RES)
        S[:, k], D[:, k] = s, d
    B = S > 0.5
    inter = torch.einsum('vkhw,vjhw->vkj', B.float(), B.float())
    area = B.flatten(2).sum(-1).float()
    union = area[:, :, None] + area[:, None, :] - inter
    IoU = torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union))
    DD = torch.zeros(V, K, K, device='cuda')
    for v in range(V):
        both = B[v][:, None] & B[v][None]                          # [K,K,H,W]
        diff = (D[v][:, None] - D[v][None]).abs() * both
        DD[v] = diff.flatten(2).sum(-1) / both.flatten(2).sum(-1).clamp(min=1)
    out = dict(seeds=np.array(seeds), ref=ref, pairwise_cd3d=pw, reg_cd=np.array(reg_cd), reg_M=np.stack(reg_M), poses=poses,
               consensus_pose=np.array([az0, el0]), consensus_pose_score=float(total.max() / K),
               in_iou=in_iou, in_lpips=in_lpips, view_names=np.array([v[0] for v in VIEWS]),
               view_iou=IoU.cpu().numpy(), view_depth_dis=DD.cpu().numpy(),
               view_area=(area / VIEW_RES ** 2).cpu().numpy(), thumbs=np.stack(thumbs).astype(np.uint8),
               seconds=time.time() - t0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--conditions', nargs='+', default=['lowcfg', 'default'])
    ap.add_argument('--config', default=os.path.join(HERE, 'configs', 'objects_all.json'))
    ap.add_argument('--objects', nargs='*')
    ap.add_argument('--K', type=int, default=16)
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()
    rend, lp = BatchRenderer(), LPIPSMetric()
    for cond in args.conditions:
        od = os.path.join(HERE, 'outputs', 'features', cond)
        os.makedirs(od, exist_ok=True)
        for o in load_objects(args.config, only=args.objects):
            path = os.path.join(od, f"{o['short']}.npz")
            sdir = os.path.join(SAMPLES_DIR, cond, o['short'])
            n = len([f for f in os.listdir(sdir) if f.endswith('.glb')]) if os.path.isdir(sdir) else 0
            if n < args.K:
                print(f'[{cond}] {o["short"]}: only {n} samples, skipped'); continue
            if os.path.exists(path) and not args.overwrite:
                continue
            out = process(o, cond, rend, lp, args)
            np.savez_compressed(path, **out)
            print(f"[{cond}] {o['short']}: ref {out['ref']} pose {out['consensus_pose']} "
                  f"(score {out['consensus_pose_score']:.3f}) in_iou {out['in_iou'].mean():.3f} "
                  f"{out['seconds']:.0f}s", flush=True)


if __name__ == '__main__':
    main()
