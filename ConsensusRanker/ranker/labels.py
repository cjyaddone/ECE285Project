"""Ground-truth quality labels (training targets and evaluation only; never used as test-time features).

Labels come from the FeasibilityCheck GT evaluation (outputs/eval/<condition>/results.csv): CD-L2 after similarity
alignment to the GT mesh (10k points, unit-box scale). GT-pose input IoU/LPIPS are loaded for validation only.
"""
import csv
import os

import numpy as np

FC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'FeasibilityCheck')
LABEL_FIELDS = ['cd_l2', 'cd_l1', 'fscore', 'heldout_lpips', 'heldout_iou', 'input_iou', 'input_lpips']


def load_labels(condition):
    path = os.path.join(FC, 'outputs', 'eval', condition, 'results.csv')
    out = {}
    if not os.path.exists(path):
        return out
    rows = list(csv.DictReader(open(path)))
    for obj in dict.fromkeys(r['object'] for r in rows):
        rs = sorted((r for r in rows if r['object'] == obj), key=lambda r: int(r['seed']))
        out[obj] = {'seeds': np.array([int(r['seed']) for r in rs]), 'category': rs[0]['category'],
                    **{k: np.array([float(r[k]) for r in rs]) for k in LABEL_FIELDS}}
    return out
