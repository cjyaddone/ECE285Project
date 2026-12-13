"""Selection heads (Models B, C, D and the Exp-4 ablations) in one configurable, permutation-equivariant module.

Inputs per pool (batch of B pools, K candidates each, V views):
  cand [B,K,Fc]    candidate-level features (input-view fidelity, 3D consensus)
  view [B,K,V,Fv]  per-view features (candidate-specific consensus discrepancy, view-level disagreement, ...)
  wfix [B,V]       fixed inverse-uncertainty view weights (only for view_agg='invunc')
Output: scores [B,K] (higher = better) and view weights [B,K,V] (None for 'concat').

  view_agg='concat'  : all per-view features flattened into the candidate vector      (Model B: attn=False, C: attn=True)
  view_agg='uniform' : g_k = mean_v phi(f_kv)                                         (Exp 4, uniform)
  view_agg='invunc'  : g_k = sum_v w_v phi(f_kv), w_v ∝ 1/U_v (fixed, not learned)     (Exp 4, inverse uncertainty)
  view_agg='gate'    : a_kv = GateMLP(f_kv, fidelity_k, view id); w_kv = softmax_v a_kv; g_k = sum_v w_kv phi(f_kv)
                                                                                      (Model D: attn=True)
No positional / candidate-order embeddings anywhere -> scores are permutation-equivariant in K (tested in tests).
A learned view-id embedding is used (views are an ordered, fixed set), which is not a candidate-order embedding.
"""
import torch
import torch.nn as nn


def mlp(i, h, o, p=0.1):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, o))


def pool_zscore(x):
    """Within-pool standardisation over the candidate axis (dim 1)."""
    return (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-4)


class Ranker(nn.Module):
    def __init__(self, n_cand, n_view, V, d=64, attn=False, view_agg='concat', heads=4, layers=2, d_view=16,
                 zscore=False, dropout=0.1):
        super().__init__()
        self.attn, self.view_agg, self.zscore, self.V = attn, view_agg, zscore, V
        zc = 2 if zscore else 1
        if view_agg == 'concat':
            d_in = zc * (n_cand + V * n_view)
        else:
            self.view_emb = nn.Embedding(V, 4)
            self.phi = mlp(n_view + 4, 32, d_view, dropout)
            if view_agg == 'gate':
                self.gate = mlp(n_view + n_cand + 4, 32, 1, 0.0)
            d_in = zc * n_cand + d_view
        self.proj = mlp(d_in, d, d, dropout)
        if attn:
            layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout, batch_first=True,
                                               norm_first=True, activation='gelu')
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        d_head = d + (0 if view_agg == 'concat' else d_view)
        self.head = mlp(d_head, d, 1, dropout)

    def forward(self, cand, view, wfix=None):
        B, K, V, Fv = view.shape
        w = None
        c = torch.cat([cand, pool_zscore(cand)], -1) if self.zscore else cand
        if self.view_agg == 'concat':
            x = view.reshape(B, K, V * Fv)
            if self.zscore:
                x = torch.cat([x, pool_zscore(x)], -1)
            x = torch.cat([c, x], -1)
            g = None
        else:
            e = self.view_emb.weight[None, None].expand(B, K, V, -1)
            vf = self.phi(torch.cat([view, e], -1))                                   # [B,K,V,dv]
            if self.view_agg == 'uniform':
                w = torch.full((B, K, V), 1.0 / V, device=view.device)
            elif self.view_agg == 'invunc':
                w = wfix[:, None].expand(B, K, V)
            else:
                a = self.gate(torch.cat([view, cand[:, :, None].expand(B, K, V, -1), e], -1))[..., 0]
                w = torch.softmax(a, -1)
            g = (w[..., None] * vf).sum(2)                                             # [B,K,dv]
            x = torch.cat([c, g], -1)
        h = self.proj(x)
        if self.attn:
            h = self.enc(h)
        if g is not None:
            h = torch.cat([h, g], -1)
        return self.head(h)[..., 0], w


MODEL_ZOO = {
    # name: kwargs
    'B_mlp': dict(attn=False, view_agg='concat'),
    'B+_mlp_zscore': dict(attn=False, view_agg='concat', zscore=True),
    'C_attn': dict(attn=True, view_agg='concat'),
    'D_attn_gate': dict(attn=True, view_agg='gate'),
    'E4_mlp_uniform': dict(attn=False, view_agg='uniform'),
    'E4_mlp_invunc': dict(attn=False, view_agg='invunc'),
    'E4_mlp_gate': dict(attn=False, view_agg='gate'),
    'E4_attn_uniform': dict(attn=True, view_agg='uniform'),
    'E4_attn_invunc': dict(attn=True, view_agg='invunc'),
}
