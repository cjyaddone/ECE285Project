"""GT-free v2 features (test-time only: input RGBA + candidate GLBs; NO GT mesh / camera / GT-aligned quantity).

Builds on ConsensusRanker/outputs/features/<cond>/<obj>.npz (v1: medoid registration reg_M, recovered input poses,
view set). Adds, per pool, matrices from which features of ANY candidate subset are recomputable:
  view_iou_hr, view_depth_dis_hr, view_area_hr   [V,K,K]/[V,K]   silhouettes + depth at 256^2 (v1: 128^2) - thin parts
  view_dino_cls  [V,K,K]   cosine of DINOv2 CLS tokens of textured renders, candidate vs candidate, per view
  view_dino_patch[V,K,K]   mean patch-token cosine over the union foreground, per view
  dino_in_cls, dino_in_patch [K]   input-view render (recovered pose, fitted 2D affine) vs the input image
  cc_frac [K], n_cc [K]    surface-area fraction outside the largest connected component, #components (midterm x_k)
  vox32_iou, vox64d_iou [K,K]  occupancy IoU of registered candidates (32^3; 64^3 with 1-voxel dilation)
Output: outputs/features_v2/<cond>/<obj>.npz
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
FC, CR = os.path.join(ROOT, 'FeasibilityCheck'), os.path.join(ROOT, 'ConsensusRanker')
sys.path[:0] = [FC, CR]
from pilot.common import GT_DIR, SAMPLES_DIR, load_objects  # noqa: E402
from pilot.meshio import load_trellis_glb, normalize_unit_box, sample_surface  # noqa: E402
from ranker.render import BatchRenderer, mvp_matrix  # noqa: E402

_spec = importlib.util.spec_from_file_location('cr_feat', os.path.join(CR, 'scripts', '01_extract_features.py'))
cr_feat = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cr_feat)
VIEWS = cr_feat.VIEWS
HR = 256
DINO_RES = 224
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_dino():
    repo = os.path.expanduser('~/.cache/torch/hub/facebookresearch_dinov2_main')
    m = torch.hub.load(repo, 'dinov2_vitl14_reg', source='local', pretrained=True)
    return m.eval().cuda().half()


@torch.no_grad()
def dino_embed(model, imgs):
    """imgs: [N,H,W,3] float numpy in [0,1] (white bg). Returns normalized CLS [N,C] and patch tokens [N,P,C]."""
    x = torch.as_tensor(np.asarray(imgs), dtype=torch.float32).permute(0, 3, 1, 2)
    x = F.interpolate(x, size=(DINO_RES, DINO_RES), mode='bilinear', align_corners=False, antialias=True)
    x = ((x - MEAN) / STD).cuda().half()
    cls, pat = [], []
    for s in range(0, len(x), 48):
        o = model.forward_features(x[s:s + 48])
        cls.append(F.normalize(o['x_norm_clstoken'].float(), dim=-1))
        pat.append(F.normalize(o['x_norm_patchtokens'].float(), dim=-1))
    return torch.cat(cls), torch.cat(pat)


def patch_mask(alpha):
    """alpha [N,H,W] numpy -> [N,P] bool foreground at the DINO patch grid."""
    a = torch.as_tensor(np.asarray(alpha), dtype=torch.float32)[:, None]
    g = DINO_RES // 14
    return (F.adaptive_avg_pool2d(F.interpolate(a, size=(DINO_RES, DINO_RES), mode='area'), g) > 0.1).flatten(1).cuda()


def cc_stats(verts, faces):
    tri = verts[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    # GLB vertices are split at UV seams: weld by position first, otherwise every UV chart is its own component
    _, inv = np.unique(np.round(verts / 1e-5).astype(np.int64), axis=0, return_inverse=True)
    faces = inv.reshape(-1)[faces]
    n = int(inv.max()) + 1
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    ncc, lab = connected_components(A, directed=False)
    per = np.bincount(lab[faces[:, 0]], weights=area, minlength=ncc)
    return 1.0 - per.max() / max(per.sum(), 1e-12), ncc


def occupancy(pts, res, dilate):
    idx = ((pts + 0.6) / 1.2 * res).long().clamp(0, res - 1)
    g = torch.zeros(res, res, res, device=pts.device)
    g[idx[:, 0], idx[:, 1], idx[:, 2]] = 1
    if dilate:
        g = F.max_pool3d(g[None, None], 3, 1, 1)[0, 0]
    return g.flatten() > 0


def pair_iou(occ):
    O = occ.float()
    inter = O @ O.T
    a = O.sum(1)
    return (inter / (a[:, None] + a[None] - inter).clamp(min=1)).cpu().numpy()


def process(o, cond, rend, dino, args):
    t0 = time.time()
    v1 = dict(np.load(os.path.join(CR, 'outputs', 'features', cond, f"{o['short']}.npz")))
    seeds, poses, reg_M = v1['seeds'], v1['poses'], v1['reg_M']
    K = len(seeds)
    sdir = os.path.join(SAMPLES_DIR, cond, o['short'])
    reg, cc_frac, n_cc = [], np.zeros(K), np.zeros(K)
    for k, s in enumerate(seeds):
        m = load_trellis_glb(os.path.join(sdir, f'seed_{s:02d}.glb'))
        m = m.transformed(normalize_unit_box(m.verts))
        cc_frac[k], n_cc[k] = cc_stats(np.asarray(m.verts), np.asarray(m.faces))
        reg.append(m.transformed(reg_M[k]))
    V = len(VIEWS)
    # ---- hi-res silhouettes / depth ----
    S = torch.zeros(V, K, HR, HR, device='cuda')
    D = torch.zeros_like(S)
    rgbs, alphas = [], []
    for k in range(K):
        az, el, a, bx, by = poses[k]
        mv = [mvp_matrix(az + daz, el if e is None else e, a, (bx, by) if e is None else (0.0, 0.0))
              for _, daz, e in VIEWS]
        s_, d_ = rend.sil_depth(reg[k], np.stack([m for m, _ in mv]), np.stack([w for _, w in mv]), res=HR)
        S[:, k], D[:, k] = s_, d_
        for m_, w_ in mv:
            rgb, al = rend.rgb(reg[k], m_, np.linalg.inv(w_), res=DINO_RES)
            rgbs.append(rgb); alphas.append(al)
    B = S > 0.5
    Bf = B.flatten(2).float()
    inter = torch.einsum('vkp,vjp->vkj', Bf, Bf)
    area = Bf.sum(-1)
    union = area[:, :, None] + area[:, None, :] - inter
    IoU = torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union))
    DD = torch.zeros(V, K, K, device='cuda')
    for v in range(V):
        for k in range(K):
            both = B[v, k][None] & B[v]
            DD[v, k] = ((D[v, k][None] - D[v]).abs() * both).flatten(1).sum(-1) / both.flatten(1).sum(-1).clamp(min=1)
    # ---- DINOv2 ----
    rgb_in, alpha_in = cr_feat.load_input(os.path.join(GT_DIR, o['short']))
    rgb_in = F.interpolate(torch.as_tensor(rgb_in).permute(2, 0, 1)[None], size=(DINO_RES, DINO_RES), mode='bilinear',
                           antialias=True, align_corners=False)[0].permute(1, 2, 0).numpy()
    alpha_in = F.interpolate(torch.as_tensor(alpha_in)[None, None], size=(DINO_RES, DINO_RES), mode='area')[0, 0].numpy()
    cls, pat = dino_embed(dino, np.stack(rgbs + [rgb_in]))
    pm = patch_mask(np.stack(alphas + [alpha_in]))
    cls_in, pat_in, pm_in = cls[-1], pat[-1], pm[-1]
    cls, pat, pm = cls[:-1].view(K, V, -1), pat[:-1].view(K, V, *pat.shape[1:]), pm[:-1].view(K, V, -1)
    dino_in_cls = (cls[:, 0] @ cls_in).cpu().numpy()
    u = pm[:, 0] | pm_in[None]
    dino_in_patch = (((pat[:, 0] * pat_in[None]).sum(-1) * u).sum(-1) / u.sum(-1).clamp(min=1)).cpu().numpy()
    vd_cls = torch.einsum('kvc,jvc->vkj', cls, cls).cpu().numpy()
    vd_pat = np.zeros((V, K, K), np.float32)
    for v in range(V):
        c = torch.einsum('kpc,jpc->kjp', pat[:, v], pat[:, v])
        uu = pm[:, v][:, None] | pm[:, v][None]
        vd_pat[v] = ((c * uu).sum(-1) / uu.sum(-1).clamp(min=1)).cpu().numpy()
    # ---- volumetric consensus in the registered frame ----
    occ32, occ64 = [], []
    for k, s in enumerate(seeds):
        p = sample_surface(reg[k].verts, reg[k].faces, 20000, seed=700 + int(s))
        p = torch.as_tensor(p, dtype=torch.float32, device='cuda') if not torch.is_tensor(p) else p.float().cuda()
        occ32.append(occupancy(p, 32, False)); occ64.append(occupancy(p, 64, True))
    out = dict(seeds=seeds, view_iou_hr=IoU.cpu().numpy(), view_depth_dis_hr=DD.cpu().numpy(),
               view_area_hr=(area / HR ** 2).cpu().numpy(), view_dino_cls=vd_cls, view_dino_patch=vd_pat,
               dino_in_cls=dino_in_cls, dino_in_patch=dino_in_patch, cc_frac=cc_frac, n_cc=n_cc,
               vox32_iou=pair_iou(torch.stack(occ32)), vox64d_iou=pair_iou(torch.stack(occ64)),
               seconds=time.time() - t0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--condition', default='lowcfg')
    ap.add_argument('--config', default=os.path.join(HERE, 'configs', 'objects_all.json'))
    ap.add_argument('--objects', nargs='*')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()
    rend, dino = BatchRenderer(), load_dino()
    od = os.path.join(HERE, 'outputs', 'features_v2', args.condition)
    os.makedirs(od, exist_ok=True)
    for o in load_objects(args.config, only=args.objects):
        path = os.path.join(od, f"{o['short']}.npz")
        if os.path.exists(path) and not args.overwrite:
            continue
        if not os.path.exists(os.path.join(CR, 'outputs', 'features', args.condition, f"{o['short']}.npz")):
            print(o['short'], 'no v1 features, skipped'); continue
        out = process(o, args.condition, rend, dino, args)
        np.savez_compressed(path, **out)
        print(f"{o['short']}: dino_in {out['dino_in_cls'].mean():.3f} cc_frac {out['cc_frac'].mean():.4f} "
              f"{out['seconds']:.0f}s", flush=True)


if __name__ == '__main__':
    main()
