"""v2 selection head: GT-free features, hand-crafted consensus scores, the proposed consensus-aware head and the
noise-aware ranking losses. Everything that depends on the candidate subset is computed in torch, batched over pools.

Pool tensors (all K = 16 candidates, computed once per object from the v1 + v2 feature files):
  Dv   [M,V,K,K]  per-view pairwise discrepancies (0 on the diagonal):
                  sil (1-IoU 128^2), dep (depth dis 128^2), sil_hr, dep_hr (256^2), dino_cls, dino_patch (1-cos)
  area [2,V,K]    silhouette area (128^2, 256^2)
  D3   [3,K,K]    3D pairwise discrepancies: log10 CD after registration, 1-IoU vox32, 1-IoU vox64 (dilated)
  S    [5,K]      candidate scalars: input-view IoU, input-view LPIPS, input-view DINO cls / patch cosine, small-cc
                  area fraction
For a subset idx (size K'), per candidate k:
  view feats [K',V,3M+2]: for each measure m: mean_j D(k,j), kNN mean (closest ceil((K'-1)/2) others), U_v
                          (pool-level mean pair discrepancy); plus relative area at both resolutions
  cand feats [K',5+2*3]:  scalars + mean / kNN-mean of each 3D discrepancy
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

VIEW_MEASURES = ['sil', 'dep', 'sil_hr', 'dep_hr', 'dino_cls', 'dino_patch']
D3_MEASURES = ['logcd3d', 'vox32', 'vox64d']
SCALARS = ['in_iou', 'in_lpips', 'dino_in_cls', 'dino_in_patch', 'cc_frac']


def load_pool_tensors(f1, f2):
    """f1: v1 npz dict, f2: v2 npz dict (same seed order). Returns dict of float32 torch tensors."""
    assert (f1['seeds'] == f2['seeds']).all()
    K = len(f1['seeds'])
    eye = np.eye(K, dtype=bool)
    Dv = np.stack([1 - f1['view_iou'], f1['view_depth_dis'], 1 - f2['view_iou_hr'], f2['view_depth_dis_hr'],
                   1 - f2['view_dino_cls'], 1 - f2['view_dino_patch']])
    Dv = np.where(eye, 0, Dv)
    cd = np.log10(np.where(eye, 1.0, np.maximum(f1['pairwise_cd3d'], 1e-8)))
    cd = 0.5 * (cd + cd.T)
    D3 = np.stack([cd, 1 - f2['vox32_iou'], 1 - f2['vox64d_iou']])
    D3 = np.where(eye, 0, D3)
    area = np.stack([f1['view_area'], f2['view_area_hr']])
    S = np.stack([f1['in_iou'], f1['in_lpips'], f2['dino_in_cls'], f2['dino_in_patch'], f2['cc_frac']])
    t = lambda x: torch.as_tensor(np.nan_to_num(x), dtype=torch.float32)  # noqa: E731
    return {'Dv': t(Dv), 'D3': t(D3), 'area': t(area), 'S': t(S)}


def stack_pools(tensors):
    return {k: torch.stack([t[k] for t in tensors]) for k in tensors[0]}


def _sub2(D, idx):
    """D [P,...,K,K], idx [P,k] -> [P,...,k,k]."""
    P, k = idx.shape
    lead = D.shape[1:-2]
    n = len(lead)
    i = idx.view(P, *([1] * n), k, 1).expand(P, *lead, k, D.shape[-1])
    D = D.gather(-2, i)
    j = idx.view(P, *([1] * n), 1, k).expand(P, *lead, k, k)
    return D.gather(-1, j)


def _sub1(X, idx):
    P, k = idx.shape
    lead = X.shape[1:-1]
    return X.gather(-1, idx.view(P, *([1] * len(lead)), k).expand(P, *lead, k))


def _row_stats(D):
    """D [...,k,k] zero diagonal -> mean over others, kNN-mean over the closest half of others, pool mean pair dis."""
    k = D.shape[-1]
    mean = D.sum(-1) / max(k - 1, 1)
    eye = torch.eye(k, dtype=torch.bool, device=D.device)
    m = max(1, int(np.ceil((k - 1) / 2)))
    knn = D.masked_fill(eye, float('inf')).topk(m, -1, largest=False).values.mean(-1)
    U = D.sum((-1, -2)) / max(k * (k - 1), 1)
    return mean, knn, U


def subset_features(T, idx):
    """T: stacked pool tensors (P pools), idx [P,k] long. Returns dict with cand [P,k,Fc], view [P,k,V,Fv] and the
    per-measure raw statistics used by the hand-crafted scores."""
    Dv = _sub2(T['Dv'], idx)                     # [P,M,V,k,k]
    D3 = _sub2(T['D3'], idx)                     # [P,3,k,k]
    area = _sub1(T['area'], idx)                 # [P,2,V,k]
    S = _sub1(T['S'], idx)                       # [P,5,k]
    vm, vk, vU = _row_stats(Dv)                  # [P,M,V,k], [P,M,V,k], [P,M,V]
    k = idx.shape[1]
    area_rel = area / area.mean(-1, keepdim=True).clamp(min=1e-6) - 1
    view = torch.cat([vm, vk, vU[..., None].expand_as(vm), area_rel], 1)   # [P,3M+2,V,k]
    view = view.permute(0, 3, 2, 1)                                         # [P,k,V,F]
    m3, k3, _ = _row_stats(D3)                                              # [P,3,k]
    cand = torch.cat([S, m3, k3], 1).transpose(1, 2)                        # [P,k,11]
    return {'cand': cand, 'view': view, 'vm': vm, 'vk': vk, 'vU': vU, 'm3': m3, 'k3': k3, 'S': S, 'Dv': Dv, 'D3': D3}


def _offdiag_mean(D):
    k = D.shape[-1]
    return D.sum((-1, -2), keepdim=True) / max(k * (k - 1), 1)


def edge_features(sf):
    """Raw pairwise discrepancies of the subset as edge features [P,k,k,M*V+3], scale-free within the pool:
    view measures and voxel 1-IoU divided by their pool mean over pairs (minus 1); log-CD minus its pool mean.
    Diagonal entries are 0 (masked out by the relation head)."""
    Dv, D3 = sf['Dv'], sf['D3']                                              # [P,M,V,k,k], [P,3,k,k]
    P, M, V, k, _ = Dv.shape
    ev = Dv / _offdiag_mean(Dv).clamp(min=1e-8) - 1
    cd = D3[:, :1] - _offdiag_mean(D3[:, :1])
    vox = D3[:, 1:] / _offdiag_mean(D3[:, 1:]).clamp(min=1e-8) - 1
    E = torch.cat([ev.reshape(P, M * V, k, k), cd, vox], 1)                 # [P,M*V+3,k,k]
    eye = torch.eye(k, dtype=torch.bool, device=E.device)
    return E.masked_fill(eye, 0.0).permute(0, 2, 3, 1)                      # [P,k,k,E]


def _rel(x):
    """Normalise per-view discrepancy by its pool mean (scale-free). x [P,M,V,k]."""
    return x / x.mean(-1, keepdim=True).clamp(min=1e-8)


def handcrafted(sf):
    """Training-free selectors; higher = better. Returns dict name -> [P,k]."""
    vm, vk, m3, k3, S = sf['vm'], sf['vk'], sf['m3'], sf['k3'], sf['S']
    e, ek = _rel(vm), _rel(vk)
    mi = {n: i for i, n in enumerate(VIEW_MEASURES)}

    def cons(names, E=e):
        return -torch.stack([E[:, mi[n]] for n in names]).mean(0).mean(1)    # mean over measures and views

    def z(x):
        return (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-8)

    out = {
        'cons_v1': cons(['sil', 'dep']),                     # = ConsensusRanker A: multi-view consensus, uniform
        'cons_hr': cons(['sil_hr', 'dep_hr']),
        'cons_dino': cons(['dino_cls', 'dino_patch']),
        'cons_geo4': cons(['sil', 'dep', 'sil_hr', 'dep_hr']),
        'cons_all': cons(VIEW_MEASURES),
        'cons_v1_knn': cons(['sil', 'dep'], ek),
        'cons_all_knn': cons(VIEW_MEASURES, ek),
        'cons3d': -m3[:, 0],
        'cons3d_knn': -k3[:, 0],
        'vox64': -m3[:, 2],
        'vox64_knn': -k3[:, 2],
        'fid_iou': S[:, 0],
        'fid_dino': S[:, 3],
    }
    # reliability-weighted consensus: agreement with credible candidates counts more (3 reweighting iterations)
    Dv = sf['Dv']
    Ekj = (Dv[:, [mi['sil'], mi['dep']]] / _offdiag_mean(Dv[:, [mi['sil'], mi['dep']]]).clamp(min=1e-8)).mean((1, 2))
    k = Ekj.shape[-1]
    off = 1 - torch.eye(k, device=Ekj.device)
    c = out['cons_v1']
    for _ in range(3):
        w = torch.softmax(z(c), -1)[:, None, :] * off                       # [P,1,k] weight of each "other" j
        c = -(Ekj * w).sum(-1) / w.sum(-1).clamp(min=1e-8)
    out['cons_irls'] = c
    out['cons_v1+vox'] = z(out['cons_v1']) + z(out['vox64'])
    out['cons_all+vox'] = z(out['cons_all']) + z(out['vox64'])
    out['cons_all+3d'] = z(out['cons_all']) + 0.5 * (z(out['vox64']) + z(out['cons3d']))
    return out


def pool_z(x, dim=1):
    return (x - x.mean(dim, keepdim=True)) / (x.std(dim, keepdim=True) + 1e-4)


def mlp(i, h, o, p=0.1):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, o))


class ConsensusHead(nn.Module):
    """The proposed consensus-aware selection head.

    per view:   phi(f_kv, e_v) -> d_view; gate a_kv = Gate(f_kv, c_k, e_v); w_kv = softmax_v a_kv (or uniform)
    candidate:  x_k = [c_k, z(c_k), sum_v w_kv phi_kv, base_k]  -> proj -> (optional) set transformer over K
    score:      s_k = base_k + head(h_k)       (residual on a fixed hand-crafted consensus score; base is pool-z)
    No candidate-order information -> permutation-equivariant in K.
    """

    def __init__(self, n_cand, n_view, V, d=64, d_view=16, attn=True, gate=True, residual=True, heads=4, layers=2,
                 dropout=0.1, zscore=True):
        super().__init__()
        self.attn, self.gate_on, self.residual, self.zscore = attn, gate, residual, zscore
        nv = n_view * (2 if zscore else 1)
        nc = n_cand * (2 if zscore else 1)
        self.view_emb = nn.Embedding(V, 4)
        self.phi = mlp(nv + 4, 32, d_view, dropout)
        if gate:
            self.gate = mlp(nv + nc + 4, 32, 1, 0.0)
        self.proj = mlp(nc + d_view + 1, d, d, dropout)
        if attn:
            layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout, batch_first=True,
                                               norm_first=True, activation='gelu')
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = mlp(d + d_view, d, 1, dropout)
        if residual:   # start exactly at the hand-crafted score
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def forward(self, cand, view, base):
        B, K, V, _ = view.shape
        if self.zscore:
            cand = torch.cat([cand, pool_z(cand)], -1)
            view = torch.cat([view, pool_z(view)], -1)
        e = self.view_emb.weight[None, None].expand(B, K, V, -1)
        vf = self.phi(torch.cat([view, e], -1))
        if self.gate_on:
            a = self.gate(torch.cat([view, cand[:, :, None].expand(B, K, V, -1), e], -1))[..., 0]
            w = torch.softmax(a, -1)
        else:
            w = torch.full((B, K, V), 1.0 / V, device=view.device)
        g = (w[..., None] * vf).sum(2)
        bz = pool_z(base)
        h = self.proj(torch.cat([cand, g, bz[..., None]], -1))
        if self.attn:
            h = self.enc(h)
        s = self.head(torch.cat([h, g], -1))[..., 0]
        return (bz + s if self.residual else s), w


class RelationLayer(nn.Module):
    """Pre-norm attention over candidates whose logits and messages depend on pairwise edge features:
    logit_ij = q_i.k_j / sqrt(dh) + b(e_ij);  msg_i = sum_j a_ij (v_j + W e_ij);  no self-attention."""

    def __init__(self, d, heads, de, dropout):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.eb = nn.Linear(de, heads)
        self.ev = nn.Linear(de, d)
        self.out = nn.Linear(d, d)
        self.ff = mlp(d, 2 * d, d, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, E):
        B, K, d = h.shape
        q, k, v = self.qkv(self.ln1(h)).view(B, K, 3, self.h, self.dh).unbind(2)       # [B,K,h,dh]
        logits = torch.einsum('bihd,bjhd->bhij', q, k) / self.dh ** 0.5 + self.eb(E).permute(0, 3, 1, 2)
        eye = torch.eye(K, dtype=torch.bool, device=h.device)
        a = self.drop(torch.softmax(logits.masked_fill(eye, float('-inf')), -1))
        msg = torch.einsum('bhij,bjhd->bihd', a, v) + \
            torch.einsum('bhij,bijhd->bihd', a, self.ev(E).view(B, K, K, self.h, self.dh))
        h = h + self.drop(self.out(msg.reshape(B, K, d)))
        return h + self.drop(self.ff(self.ln2(h)))


class RelationHead(nn.Module):
    """Relation-aware selection head (outputs/results_v2/PLAN_RELATION.md).

    node:  x_k = [c_k, z(c_k), (gated view summary as in ConsensusHead), base_k]  -> proj
    edges: e_kj = raw pairwise discrepancies of the subset (edge_features) -> MLP -> attention bias + message
    score: s_k = (base_k +) head(h_k).  Permutation-equivariant in K.
    """

    def __init__(self, n_cand, n_view, V, n_edge, d=64, de=32, d_view=16, heads=4, layers=2, dropout=0.1,
                 use_edge=True, residual=False, gate=True):
        super().__init__()
        self.use_view, self.use_edge, self.residual, self.gate_on = n_view > 0, use_edge, residual, gate
        nc = 2 * n_cand
        if self.use_view:
            nv = 2 * n_view
            self.view_emb = nn.Embedding(V, 4)
            self.phi = mlp(nv + 4, 32, d_view, dropout)
            if gate:
                self.gate = mlp(nv + nc + 4, 32, 1, 0.0)
        self.proj = mlp(nc + (d_view if self.use_view else 0) + 1, d, d, dropout)
        self.edge = mlp(n_edge, 32, de, dropout)
        self.layers = nn.ModuleList([RelationLayer(d, heads, de, dropout) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = mlp(d, d, 1, dropout)
        if residual:
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def forward(self, cand, view, base, edge):
        B, K = cand.shape[:2]
        cand = torch.cat([cand, pool_z(cand)], -1)
        parts = [cand]
        w = torch.zeros(B, K, 1, device=cand.device)
        if self.use_view:
            V = view.shape[2]
            view = torch.cat([view, pool_z(view)], -1)
            e = self.view_emb.weight[None, None].expand(B, K, V, -1)
            vf = self.phi(torch.cat([view, e], -1))
            if self.gate_on:
                w = torch.softmax(self.gate(torch.cat([view, cand[:, :, None].expand(B, K, V, -1), e], -1))[..., 0], -1)
            else:
                w = torch.full((B, K, V), 1.0 / V, device=view.device)
            parts.append((w[..., None] * vf).sum(2))
        bz = pool_z(base)
        h = self.proj(torch.cat(parts + [bz[..., None]], -1))
        E = self.edge(edge if self.use_edge else torch.zeros_like(edge))
        for layer in self.layers:
            h = layer(h, E)
        s = self.head(self.ln(h))[..., 0]
        return (bz + s if self.residual else s), w


def noise_aware_loss(s, q, F, lam=1.0, weighting='gap', tie_rel=0.05):
    """Pairwise logistic loss over pairs whose GT gap exceeds the alignment noise floor.

    s, q [B,K] (q = CD, lower better), F [B] upright noise floor of each object.
    valid(i better than j): q_j - q_i > lam * F   (lam = None -> relative 5% tie rule of the v1 heads)
    weight: 'gap' -> (q_j - q_i) / G with G = mean(q) - min(q) of the pool; 'uniform' -> 1.
    Per-pool weighted mean, then mean over pools.
    """
    dq = q[:, None, :] - q[:, :, None]                   # [B,i,j] = q_j - q_i
    if lam is None:
        valid = (dq > 0) & (dq.abs() / torch.minimum(q[:, None, :], q[:, :, None]) >= tie_rel)
    else:
        valid = dq > lam * F[:, None, None]
    G = (q.mean(1) - q.min(1).values).clamp(min=1e-12)
    w = (dq / G[:, None, None]) if weighting == 'gap' else torch.ones_like(dq)
    w = w * valid
    ds = s[:, :, None] - s[:, None, :]
    l = nn.functional.softplus(-ds) * w
    return (l.sum((1, 2)) / w.sum((1, 2)).clamp(min=1e-12)).mean()


def soft_recovery_loss(s, q, tau=0.5):
    """Listwise surrogate of the selection objective: -E_{k~softmax(s/tau)} [(mean q - q_k) / G]."""
    G = (q.mean(1, keepdim=True) - q.min(1, keepdim=True).values).clamp(min=1e-12)
    gain = (q.mean(1, keepdim=True) - q) / G
    p = torch.softmax(s / tau, 1)
    return -(p * gain).sum(1).mean()
