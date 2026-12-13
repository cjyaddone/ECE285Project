"""Phase-1 validation of the GT-free pipeline (uses GT; diagnostics only, never feeds features or ranking).

Per pool:
  * pose error: for each candidate, its registered mesh is aligned to GT (evaluation aligner); the recovered input-camera
    direction is mapped into the GT frame and compared with the true input camera (angle, and elevation error).
  * fidelity agreement: GT-free input IoU / LPIPS (recovered pose) vs the pilot's GT-pose input IoU / LPIPS.
  * label sanity: CD-L2 labels from FeasibilityCheck results; flags pools whose GT alignment is suspect.
Output: outputs/validation/pose_validation.csv and printed summary.
"""
import csv
import json
import math
import os
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FC = os.path.join(os.path.dirname(HERE), 'FeasibilityCheck')
sys.path[:0] = [FC, HERE]
from pilot.align import align  # noqa: E402
from pilot.common import GT_DIR, SAMPLES_DIR, load_objects  # noqa: E402
from pilot.meshio import load_npz, load_trellis_glb, normalize_unit_box, sample_surface  # noqa: E402
from ranker.labels import load_labels  # noqa: E402


def cam_dir(az, el):
    az, el = math.radians(az), math.radians(el)
    return np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


def main():
    cfg = os.path.join(HERE, 'configs', 'objects_all.json')
    objs = load_objects(cfg, only=sys.argv[1:] or None)
    os.makedirs(os.path.join(HERE, 'outputs', 'validation'), exist_ok=True)
    rows = []
    for cond in ['lowcfg', 'default']:
        labels = load_labels(cond)
        for o in objs:
            fp = os.path.join(HERE, 'outputs', 'features', cond, f"{o['short']}.npz")
            if not os.path.exists(fp) or (o['short'] not in labels):
                continue
            f = np.load(fp)
            lab = labels[o['short']]
            gt = load_npz(os.path.join(GT_DIR, o['short'], 'gt_mesh.npz'))
            gpts = sample_surface(gt.verts, gt.faces, 4096, seed=1)
            cam = json.load(open(os.path.join(GT_DIR, o['short'], 'cameras.json')))['cameras']['input']
            d_true = cam_dir(cam['azimuth_deg'], cam['elevation_deg'])
            for k, s in enumerate(f["seeds"].tolist()):
                m = load_trellis_glb(os.path.join(SAMPLES_DIR, cond, o['short'], f'seed_{s:02d}.glb'))
                m = m.transformed(normalize_unit_box(m.verts)).transformed(f['reg_M'][k])
                r = align(sample_surface(m.verts, m.faces, 4096, seed=300 + s), gpts)
                d = r['R'] @ cam_dir(*f['poses'][k][:2])
                el_gt = math.degrees(math.asin(np.clip(d[2], -1, 1)))
                rows.append(dict(condition=cond, object=o['short'], category=o['category'], seed=int(s),
                                 pose_err_deg=math.degrees(math.acos(np.clip(d @ d_true, -1, 1))),
                                 elev_err_deg=el_gt - cam['elevation_deg'],
                                 in_iou_gtfree=f['in_iou'][k], in_iou_gtpose=lab['input_iou'][k],
                                 in_lpips_gtfree=f['in_lpips'][k], in_lpips_gtpose=lab['input_lpips'][k],
                                 cd_l2=lab['cd_l2'][k]))
            sub = [x for x in rows if x['object'] == o['short'] and x['condition'] == cond]
            pe = np.array([x['pose_err_deg'] for x in sub])
            rho = spearmanr([x['in_iou_gtfree'] for x in sub], [x['in_iou_gtpose'] for x in sub])[0]
            print(f"[{cond}] {o['short']:16s} pose err median {np.median(pe):6.1f} max {pe.max():6.1f} | "
                  f"IoU gt-free {np.mean([x['in_iou_gtfree'] for x in sub]):.3f} vs gt-pose "
                  f"{np.mean([x['in_iou_gtpose'] for x in sub]):.3f} (rho {rho:.2f})", flush=True)
    with open(os.path.join(HERE, 'outputs', 'validation', 'pose_validation.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
