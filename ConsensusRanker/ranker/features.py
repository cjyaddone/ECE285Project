"""Candidate / view features for any subset of a candidate pool, computed from the stored pairwise matrices.

Everything here is GT-free: inputs are the arrays written by scripts/01_extract_features.py.

For a subset S (|S| = K'), candidate k in S, view v:
  sil_dis[k,v]  = mean_{j in S, j!=k} (1 - IoU_v(k, j))           candidate-specific silhouette consensus discrepancy
  dep_dis[k,v]  = mean_{j in S, j!=k} |D_k - D_j| on co-covered px candidate-specific depth discrepancy
  area_rel[k,v] = area_v(k) / mean_{j in S} area_v(j) - 1          relative silhouette size
  U_sil[v], U_dep[v] = mean over pairs in S of the two discrepancies  view-level cross-sample uncertainty
Candidate-level: in_iou, in_lpips (input-view fidelity at the recovered pose), cd3d (mean 3D CD to the other
candidates after registration, log10).
"""
import numpy as np

CAND_NAMES = ['in_iou', 'in_lpips', 'log_cd3d']
VIEW_NAMES = ['sil_dis', 'dep_dis', 'area_rel', 'U_sil', 'U_dep']


def _offdiag_mean(M, axis):
    K = M.shape[-1]
    return (M.sum(axis) - np.diagonal(M, axis1=-2, axis2=-1)) / max(K - 1, 1)


def pool_features(f, idx=None):
    """f: dict-like of npz arrays. idx: candidate indices (subset). Returns dict of arrays."""
    K_all = len(f['in_iou'])
    idx = np.arange(K_all) if idx is None else np.asarray(idx)
    K = len(idx)
    sub = np.ix_(idx, idx)
    iou = f['view_iou'][:, idx][:, :, idx]            # [V,K,K]
    dd = f['view_depth_dis'][:, idx][:, :, idx]
    dis = 1 - iou
    sil_dis = _offdiag_mean(dis, -1).T                # [K,V]
    dep_dis = _offdiag_mean(dd, -1).T
    area = f['view_area'][:, idx]                     # [V,K]
    area_rel = (area / np.maximum(area.mean(1, keepdims=True), 1e-6) - 1).T
    tri = np.triu_indices(K, 1)
    U_sil = dis[:, tri[0], tri[1]].mean(-1)           # [V]
    U_dep = dd[:, tri[0], tri[1]].mean(-1)
    pw = f['pairwise_cd3d'][sub]
    cd3d = np.nanmean(np.where(np.eye(K, dtype=bool), np.nan, pw), 1)
    cand = np.stack([f['in_iou'][idx], f['in_lpips'][idx], np.log10(cd3d)], 1)          # [K,3]
    V = iou.shape[0]
    view = np.stack([sil_dis, dep_dis, area_rel, np.broadcast_to(U_sil, (K, V)),
                     np.broadcast_to(U_dep, (K, V))], -1)                                  # [K,V,5]
    return {'cand': cand.astype(np.float32), 'view': view.astype(np.float32),
            'U_sil': U_sil, 'U_dep': U_dep, 'cd3d': cd3d}


def handcrafted_scores(pf):
    """Training-free selectors (Model A). Returns dict name -> score, HIGHER = better (selected = argmax)."""
    cand, view = pf['cand'], pf['view']
    sil, dep = view[..., 0], view[..., 1]
    # per-view discrepancy normalised by the pool mean at that view (scale-free, equal footing for sil & depth)
    e = 0.5 * (sil / np.maximum(sil.mean(0, keepdims=True), 1e-8) + dep / np.maximum(dep.mean(0, keepdims=True), 1e-8))
    U = 0.5 * (pf['U_sil'] / max(pf['U_sil'].mean(), 1e-8) + pf['U_dep'] / max(pf['U_dep'].mean(), 1e-8))
    w_inv = 1 / (U + 1e-3)
    w_inv = w_inv / w_inv.sum()
    cons_uniform = e.mean(1)
    cons_invunc = (e * w_inv).sum(1)

    def rank(x):  # 0 = smallest
        return np.argsort(np.argsort(x)).astype(np.float64)

    out = {
        'fid_iou': cand[:, 0],                          # input-view silhouette fidelity
        'fid_lpips': -cand[:, 1],                       # input-view appearance fidelity
        'fid_ranksum': -(rank(-cand[:, 0]) + rank(cand[:, 1])),
        'cons3d': -cand[:, 2],                          # 3D medoid score (midterm consensus)
        'cons_uniform': -cons_uniform,                  # multi-view, uniform view weights
        'cons_invunc': -cons_invunc,                    # multi-view, inverse-uncertainty view weights
    }
    out['fid+cons_uniform'] = -(rank(-cand[:, 0]) + rank(cand[:, 1]) + rank(cons_uniform))
    out['fid+cons_invunc'] = -(rank(-cand[:, 0]) + rank(cand[:, 1]) + rank(cons_invunc))
    out['fid+cons3d+invunc'] = -(rank(-cand[:, 0]) + rank(cand[:, 1]) + rank(cand[:, 2]) + rank(cons_invunc))
    out['_w_invunc'] = w_inv
    return out
