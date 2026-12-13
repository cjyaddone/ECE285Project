"""Similarity alignment of point clouds: coarse rotation search + batched similarity ICP, keep best by Chamfer (L2).

Transforms are 4x4 matrices M acting as x' = M[:3,:3] @ x + M[:3,3] (with M[:3,:3] = s * R).
"""
import itertools
import math

import numpy as np
import torch


def _rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def candidate_rotations(az_step=15):
    """24 proper axis-aligned rotations composed with azimuth (about +Z, the up axis) steps; deduplicated."""
    cube = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            M = np.zeros((3, 3))
            for i, (p, s) in enumerate(zip(perm, signs)):
                M[i, p] = s
            if np.linalg.det(M) > 0:
                cube.append(M)
    cands = {}
    for k in range(360 // az_step):
        for C in cube:
            R = _rz(k * az_step) @ C
            cands.setdefault(tuple(np.round(R, 6).ravel()), R)
    return np.stack(list(cands.values()))


CANDIDATES = candidate_rotations()


def rotation_angle_deg(R):
    R = np.asarray(R, dtype=np.float64)
    return math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def _nn(a, b, chunk=4096):
    """For batched a [B,N,3], b [B,M,3]: squared distance and index of nearest b for each a."""
    d_all, i_all = [], []
    for s in range(0, a.shape[1], chunk):
        d = torch.cdist(a[:, s:s + chunk], b)
        dmin, imin = d.min(-1)
        d_all.append(dmin ** 2)
        i_all.append(imin)
    return torch.cat(d_all, 1), torch.cat(i_all, 1)


def chamfer_l2_batched(a, b):
    return _nn(a, b)[0].mean(1) + _nn(b, a)[0].mean(1)


def _umeyama(a, b, w):
    """Weighted similarity a->b, batched. a, b: [B,P,3], w: [B,P]. Returns s [B], R [B,3,3], t [B,3]."""
    w = w / w.sum(1, keepdim=True)
    mu_a = (w[..., None] * a).sum(1)
    mu_b = (w[..., None] * b).sum(1)
    a0, b0 = a - mu_a[:, None], b - mu_b[:, None]
    cov = (b0 * w[..., None]).transpose(1, 2) @ a0
    var_a = (w * (a0 ** 2).sum(-1)).sum(1)
    U, S, Vh = torch.linalg.svd(cov)
    d = torch.sign(torch.linalg.det(U @ Vh))
    D = torch.ones_like(S)
    D[:, 2] = d
    R = U @ torch.diag_embed(D) @ Vh
    s = (S * D).sum(1) / var_a
    t = mu_b - s[:, None] * (R @ mu_a[..., None])[..., 0]
    return s, R, t


def _apply(x, s, R, t):
    return s[:, None, None] * (x @ R.transpose(1, 2)) + t[:, None]


def align(src, tgt, top_k=8, icp_iters=40, n_coarse=1024, trim=0.9, seed=0):
    """Align src points to tgt points (both torch [N,3] on the same device, roughly unit-box normalized).

    Returns dict(M=4x4 numpy similarity, cd_l2=float on the given points, scale, rot_deg, R).
    """
    dev = src.device
    g = torch.Generator(device=dev).manual_seed(seed)
    Rc = torch.as_tensor(CANDIDATES, dtype=torch.float32, device=dev)            # [C,3,3]
    sub_s = src[torch.randperm(len(src), generator=g, device=dev)[:n_coarse]]
    sub_t = tgt[torch.randperm(len(tgt), generator=g, device=dev)[:n_coarse]]
    # coarse: rotate, re-fit the bounding box (unit box is orientation-dependent), score by chamfer
    P = sub_s[None] @ Rc.transpose(1, 2)                                          # [C,n,3]
    lo, hi = P.min(1).values, P.max(1).values
    sc = 1.0 / (hi - lo).amax(-1)                                                 # [C]
    t0 = -(lo + hi) / 2 * sc[:, None]
    scores = torch.cat([chamfer_l2_batched(_apply(sub_s[None].expand(len(c), -1, -1), sc[c], Rc[c], t0[c]),
                                           sub_t[None].expand(len(c), -1, -1))
                        for c in torch.arange(len(Rc), device=dev).split(48)])
    best = scores.argsort()[:top_k]
    s, R, t = sc[best], Rc[best], t0[best]

    # batched similarity ICP with symmetric correspondences and trimming
    B = len(best)
    X = src[None].expand(B, -1, -1)
    T = tgt[None].expand(B, -1, -1)
    ar = torch.arange(B, device=dev)[:, None]
    for _ in range(icp_iters):
        Y = _apply(X, s, R, t)
        d_st, i_st = _nn(Y, T)          # each src -> nearest tgt
        d_ts, i_ts = _nn(T, Y)          # each tgt -> nearest src
        a = torch.cat([X, X[ar, i_ts]], 1)
        b = torch.cat([T[ar, i_st], T], 1)
        r = torch.cat([d_st, d_ts], 1)
        w = (r <= torch.quantile(r, trim, dim=1, keepdim=True)).float()
        s, R, t = _umeyama(a, b, w)
    cd = chamfer_l2_batched(_apply(X, s, R, t), T)
    k = int(cd.argmin())
    M = np.eye(4)
    M[:3, :3] = (s[k] * R[k]).double().cpu().numpy()
    M[:3, 3] = t[k].double().cpu().numpy()
    Rk = R[k].double().cpu().numpy()
    return {'M': M, 'cd_l2': float(cd[k]), 'scale': float(s[k]), 'R': Rk, 'rot_deg': rotation_angle_deg(Rk)}


def transform_points(M, pts):
    Mt = torch.as_tensor(M, dtype=pts.dtype, device=pts.device)
    return pts @ Mt[:3, :3].T + Mt[:3, 3]
