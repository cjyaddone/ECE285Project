"""Geometry and image metrics."""
import numpy as np
import torch

from .align import _nn


def chamfer_fscore(pred, gt, tau=0.05):
    """pred, gt: torch [N,3]. CD-L2 = mean sq. NN dist (pred->gt) + (gt->pred); CD-L1 = mean of the two mean NN dists."""
    d_pg = _nn(pred[None], gt[None])[0][0].sqrt()
    d_gp = _nn(gt[None], pred[None])[0][0].sqrt()
    p = (d_pg < tau).float().mean().item()
    r = (d_gp < tau).float().mean().item()
    return {'cd_l2': ((d_pg ** 2).mean() + (d_gp ** 2).mean()).item(),
            'cd_l1': ((d_pg.mean() + d_gp.mean()) / 2).item(),
            'fscore': 0.0 if p + r == 0 else 2 * p * r / (p + r), 'precision': p, 'recall': r}


def mask_iou(a, b, thr=0.5):
    a, b = a > thr, b > thr
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


class LPIPSMetric:
    def __init__(self, device='cuda'):
        import lpips
        self.model = lpips.LPIPS(net='alex', verbose=False).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, imgs_a, imgs_b):
        """Lists of HxWx3 float images in [0,1] (white background). Returns per-pair LPIPS."""
        def prep(imgs):
            return torch.as_tensor(np.stack(imgs), device=self.device).permute(0, 3, 1, 2).float() * 2 - 1
        return self.model(prep(imgs_a), prep(imgs_b)).flatten().cpu().numpy()
