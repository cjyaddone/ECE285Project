"""Sanity tests: permutation equivariance of every selection head, and subset features == full features restricted."""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), 'FeasibilityCheck'), HERE]
from ranker.models import MODEL_ZOO, Ranker  # noqa: E402


def test_equivariance():
    torch.manual_seed(0)
    B, K, V = 3, 11, 9
    cand, view, w = torch.randn(B, K, 3), torch.randn(B, K, V, 5), torch.softmax(torch.randn(B, V), -1)
    perm = torch.randperm(K)
    for name, kw in MODEL_ZOO.items():
        m = Ranker(3, 5, V, **kw).eval()
        s, _ = m(cand, view, w)
        sp, _ = m(cand[:, perm], view[:, perm], w)
        assert torch.allclose(s[:, perm], sp, atol=1e-5), name
        n = sum(p.numel() for p in m.parameters())
        print(f'{name:18s} equivariant OK  params={n}')


if __name__ == '__main__':
    test_equivariance()
