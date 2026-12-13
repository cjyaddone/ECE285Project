"""ScaleUp copy of ConsensusRanker/scripts/02_validate_pose.py (lowcfg only, incremental, writes flags).

Phase-1 validation of the GT-free pipeline (uses GT; diagnostics only, never feeds features or ranking).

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
CRD = os.path.join(os.path.dirname(HERE), 'ConsensusRanker')
FC = os.path.join(os.path.dirname(HERE), 'FeasibilityCheck')
sys.path[:0] = [FC, CRD]
from pilot.align import align  # noqa: E402
from pilot.common import GT_DIR, SAMPLES_DIR, load_objects  # noqa: E402
from pilot.meshio import load_npz, load_trellis_glb, normalize_unit_box, sample_surface  # noqa: E402
from ranker.labels import load_labels  # noqa: E402


def cam_dir(az, el):
    az, el = math.radians(az), math.radians(el)
    return np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=os.path.join(HERE, 'configs', 'objects_all.json'))
    ap.add_argument('--cond', default='lowcfg')
    ap.add_argument('--thresh', type=float, default=40.0)
    a = ap.parse_args()
    objs = load_objects(a.config)
    outd = os.path.join(HERE, 'outputs', 'validation')
    os.makedirs(outd, exist_ok=True)
    csv_p = os.path.join(outd, 'pose_validation.csv')
    rows = list(csv.DictReader(open(csv_p))) if os.path.exists(csv_p) else []
    done = {r['object'] for r in rows}
    labels = load_labels(a.cond)
    cond = a.cond
    for o in objs:
        if o['short'] in done:
            continue
        fp = os.path.join(CRD, 'outputs', 'features', cond, f"{o['short']}.npz")
        if not os.path.exists(fp) or (o['short'] not in labels):
            continue
        f = np.load(fp)
        lab = labels[o['short']]
        gt = load_npz(os.path.join(GT_DIR, o['short'], 'gt_mesh.npz'))
        gpts = sample_surface(gt.verts, gt.faces, 4096, seed=1)
        cam = json.load(open(os.path.join(GT_DIR, o['short'], 'cameras.json')))['cameras']['input']
        d_true = cam_dir(cam['azimuth_deg'], cam['elevation_deg'])
        new = []
        for k, s in enumerate(f["seeds"].tolist()):
            m = load_trellis_glb(os.path.join(SAMPLES_DIR, cond, o['short'], f'seed_{s:02d}.glb'))
            m = m.transformed(normalize_unit_box(m.verts)).transformed(f['reg_M'][k])
            r = align(sample_surface(m.verts, m.faces, 4096, seed=300 + s), gpts)
            d = r['R'] @ cam_dir(*f['poses'][k][:2])
            new.append(dict(condition=cond, object=o['short'], category=o['category'], seed=int(s),
                            pose_err_deg=math.degrees(math.acos(np.clip(d @ d_true, -1, 1))),
                            in_iou_gtfree=f['in_iou'][k], in_iou_gtpose=lab['input_iou'][k], cd_l2=lab['cd_l2'][k]))
        rows += new
        pe = np.array([x['pose_err_deg'] for x in new])
        print(f"{o['short']:20s} {o['category']:12s} pose err median {np.median(pe):6.1f}", flush=True)
        with open(csv_p, 'w', newline='') as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    # flags: non-symmetric objects whose median pose error vs the GT alignment exceeds the threshold
    import collections
    per = collections.defaultdict(list)
    cat = {}
    for r in rows:
        per[r['object']].append(float(r['pose_err_deg']))
        cat[r['object']] = r['category']
    flags = sorted((o for o, v in per.items() if cat[o] != 'symmetric' and np.median(v) > a.thresh),
                   key=lambda o: -np.median(per[o]))
    with open(os.path.join(outd, 'flagged_objects.txt'), 'w') as fh:
        for o in flags:
            fh.write(f"{o}\t{cat[o]}\t{np.median(per[o]):.1f}\n")
    print(f'{len(flags)} flagged of {len(per)}:', ' '.join(flags))


if __name__ == '__main__':
    main()
