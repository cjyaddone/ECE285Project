"""Selection / ranking metrics (q = GT CD-L2, lower is better; s = predicted score, higher is better)."""
import numpy as np
from scipy.stats import spearmanr

TIE_REL = 0.05   # pairs whose CD differs by < 5% (relative) are treated as ties


def pool_metrics(q, s):
    q, s = np.asarray(q, float), np.asarray(s, float)
    k = int(np.argmax(s))
    mean, best = q.mean(), q.min()
    gap = mean - best
    i, j = np.triu_indices(len(q), 1)
    rel = np.abs(q[i] - q[j]) / np.minimum(q[i], q[j])
    keep = rel >= TIE_REL
    correct = np.sign(s[i] - s[j]) == np.sign(q[j] - q[i])
    return {'cd_sel': q[k], 'cd_mean': mean, 'cd_best': best, 'regret': q[k] - best,
            'gain': mean - q[k],                      # improvement over E[random]
            'gap': gap, 'R': (mean - q[k]) / gap if gap > 0 else np.nan,
            'spearman': spearmanr(s, -q)[0] if np.std(s) > 0 else 0.0,
            'pair_acc': correct[keep].mean() if keep.any() else np.nan,
            'top1': float(q[k] == best)}


def aggregate(rows, n_boot=10000, seed=0):
    """rows: list of per-object metric dicts. Returns means, medians, gap-weighted R and object-bootstrap 95% CIs."""
    rng = np.random.default_rng(seed)
    keys = ['cd_sel', 'regret', 'gain', 'R', 'spearman', 'pair_acc', 'top1']
    A = {k: np.array([r[k] for r in rows], float) for k in keys + ['gap']}
    n = len(rows)
    B = rng.integers(0, n, (n_boot, n))
    out = {}
    for k in keys:
        x = A[k]
        out[k] = np.nanmean(x)
        out[k + '_med'] = np.nanmedian(x)
        bs = np.nanmean(x[B], 1)
        out[k + '_ci'] = (np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5))
    # gap-weighted recovery: total gain / total gap (robust to near-zero per-object gaps)
    out['R_w'] = A['gain'].sum() / A['gap'].sum()
    bs = A['gain'][B].sum(1) / A['gap'][B].sum(1)
    out['R_w_ci'] = (np.percentile(bs, 2.5), np.percentile(bs, 97.5))
    out['n'] = n
    return out


def paired_diff(rows_a, rows_b, key='R_w', n_boot=10000, seed=0):
    """Object-bootstrap CI of (a - b); key 'R_w' uses gap-weighted recovery, else mean of per-object key."""
    rng = np.random.default_rng(seed)
    n = len(rows_a)
    B = rng.integers(0, n, (n_boot, n))
    if key == 'R_w':
        ga, gb = np.array([r['gain'] for r in rows_a]), np.array([r['gain'] for r in rows_b])
        gap = np.array([r['gap'] for r in rows_a])
        d = (ga - gb).sum() / gap.sum()
        bs = (ga - gb)[B].sum(1) / gap[B].sum(1)
    else:
        x = np.array([r[key] for r in rows_a], float) - np.array([r[key] for r in rows_b], float)
        d = np.nanmean(x)
        bs = np.nanmean(x[B], 1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return d, (lo, hi), float((bs <= 0).mean())
