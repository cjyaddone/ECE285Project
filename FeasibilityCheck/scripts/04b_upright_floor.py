"""Supplementary "upright" alignment noise floor (run after 04_evaluate.py; GT-only, so condition-independent).

The spec'd floor in 04 starts each trial from a uniformly random SO(3) rotation. From such starts the coarse search
sometimes lands in a ~180 deg flipped basin (CD 10-50x the converged value), and those trials dominate the mean.
Generated samples never start there: raw TRELLIS outputs are upright up to <10 deg of tilt and differ from GT
mainly by a rotation about the vertical axis. This floor perturbs GT the same way -- uniform rotation about +Z,
tilt up to --max_tilt about a random horizontal axis, same log-uniform scale and vertex jitter as 04 -- and runs
the identical alignment + metrics. Results go to info['noise_floor_upright*'] in every
outputs/eval/<condition>/objects/<short>.json that exists; 05_summarize.py reports them next to the spec'd floor.
"""
import argparse
import glob
import importlib.util
import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pilot.align import align, rotation_angle_deg
from pilot.common import EVAL_DIR, GT_DIR, load_objects
from pilot.meshio import TexMesh, load_npz, normalize_unit_box, sample_surface

_spec = importlib.util.spec_from_file_location('evaluate', os.path.join(os.path.dirname(__file__), '04_evaluate.py'))
evaluate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluate)


def upright_rotation(rng, max_tilt_deg):
    az = rng.uniform(0, 2 * np.pi)
    tilt = np.radians(rng.uniform(0, max_tilt_deg))
    phi = rng.uniform(0, 2 * np.pi)
    axis = np.array([np.cos(phi), np.sin(phi), 0.0])
    return Rotation.from_rotvec(tilt * axis).as_matrix() @ Rotation.from_euler('z', az).as_matrix()


def upright_floor(ev, o, args):
    gt_dir = os.path.join(GT_DIR, o['short'])
    cams, gt_views = evaluate.load_gt_views(gt_dir)
    gt = load_npz(os.path.join(gt_dir, 'gt_mesh.npz'))
    gt_align = sample_surface(gt.verts, gt.faces, evaluate.N_ALIGN, seed=1)   # same GT samples as 04
    gt_eval = sample_surface(gt.verts, gt.faces, evaluate.N_EVAL, seed=2)
    rng = np.random.default_rng(1)
    trials = []
    for trial in range(args.trials):
        Rr = upright_rotation(rng, args.max_tilt)
        M = np.eye(4)
        M[:3, :3] = np.exp(rng.uniform(np.log(0.5), np.log(2.0))) * Rr
        pert = gt.transformed(M)
        extent = (pert.verts.max(0) - pert.verts.min(0)).max()
        pert = TexMesh(pert.verts + rng.normal(0, args.jitter * extent, pert.verts.shape),
                       pert.faces, pert.uv, pert.texture)
        pert = pert.transformed(normalize_unit_box(pert.verts))
        src = sample_surface(pert.verts, pert.faces, evaluate.N_ALIGN, seed=500 + trial)
        r = align(src, gt_align)
        aligned = pert.transformed(r['M'])
        row = ev.geo(aligned, gt_eval, seed=600 + trial)
        row.update(ev.image_metrics(aligned, cams, gt_views)[0])
        Rerr = r['R'] @ Rr
        row['rot_err_deg'] = rotation_angle_deg(Rerr)
        row['tilt_err_deg'] = float(np.degrees(np.arccos(np.clip(Rerr[2, 2], -1, 1))))
        trials.append(row)
    keys = [k for k in trials[0] if isinstance(trials[0][k], float)]
    return {'noise_floor_upright_trials': trials,
            'noise_floor_upright': {k: float(np.mean([t[k] for t in trials])) for k in keys},
            'noise_floor_upright_max': {k: float(np.max([t[k] for t in trials])) for k in keys},
            'noise_floor_upright_params': {'trials': args.trials, 'max_tilt_deg': args.max_tilt,
                                           'jitter': args.jitter}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--objects', nargs='*')
    ap.add_argument('--config', default=None)
    ap.add_argument('--trials', type=int, default=10)
    ap.add_argument('--max_tilt', type=float, default=15.0, help='deg; observed seed-to-seed tilt is <10 deg')
    ap.add_argument('--jitter', type=float, default=0.005)
    args = ap.parse_args()
    ev = evaluate.Evaluator()
    for o in load_objects(args.config, only=args.objects):
        paths = glob.glob(os.path.join(EVAL_DIR, '*', 'objects', f"{o['short']}.json"))
        if not paths:
            continue
        res = upright_floor(ev, o, args)
        for p in paths:
            info = json.load(open(p))
            info.update(res)
            json.dump(info, open(p, 'w'), indent=1)
        nf = res['noise_floor_upright']
        print(f"{o['short']}: upright floor cd_l2 {nf['cd_l2']:.2e} (max {res['noise_floor_upright_max']['cd_l2']:.2e}), "
              f"rot err max {res['noise_floor_upright_max']['rot_err_deg']:.1f} deg -> {len(paths)} json", flush=True)


if __name__ == '__main__':
    main()
