"""Align every generated sample to GT and to each other; compute metrics, alignment noise floor, frame consistency.

Outputs in outputs/eval/<condition>/:
  results.csv                    one row per object x seed (all per-sample metrics)
  objects/<short>.json           noise-floor trials, frame consistency, pairwise matrices
  renders/<short>/*.png          aligned-sample renders from the input and rear GT cameras (for contact sheets)
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pilot.align import align, rotation_angle_deg, transform_points
from pilot.common import EVAL_DIR, GT_DIR, SAMPLES_DIR, load_objects
from pilot.meshio import TexMesh, load_npz, load_trellis_glb, normalize_unit_box, sample_surface
from pilot.metrics import LPIPSMetric, chamfer_fscore, mask_iou
from pilot.render import Renderer

N_ALIGN = 4096       # points used for alignment
N_EVAL = 10000       # points used for Chamfer / F-score
REAR_VIEW = 'heldout_03'   # azimuth +180 deg from the input view


def load_gt_views(gt_dir):
    cams = json.load(open(os.path.join(gt_dir, 'cameras.json')))['cameras']
    views = {}
    for k in cams:
        rgba = np.asarray(Image.open(os.path.join(gt_dir, f'{k}.png')), dtype=np.float32) / 255.0
        a = rgba[..., 3]
        views[k] = (rgba[..., :3] * a[..., None] + (1 - a[..., None]), a)  # white background
    return cams, views


class Evaluator:
    def __init__(self):
        self.renderer = Renderer()
        self.lpips = LPIPSMetric()

    def image_metrics(self, mesh, cams, gt_views, keep=()):
        heldout = [k for k in cams if k.startswith('heldout')]
        renders = {k: self.renderer.render(mesh, cams[k]) for k in cams}
        lp = self.lpips([renders[k][0] for k in heldout], [gt_views[k][0] for k in heldout])
        lp_in = self.lpips([renders['input'][0]], [gt_views['input'][0]])[0]
        out = {'heldout_iou': float(np.mean([mask_iou(renders[k][1], gt_views[k][1]) for k in heldout])),
               'heldout_lpips': float(lp.mean()),
               'input_iou': mask_iou(renders['input'][1], gt_views['input'][1]),
               'input_lpips': float(lp_in)}
        return out, {k: renders[k][0] for k in keep}

    def geo(self, mesh, gt_pts, seed):
        pts = sample_surface(mesh.verts, mesh.faces, N_EVAL, seed=seed)
        return chamfer_fscore(pts, gt_pts)


def save_thumb(img, path, size=256):
    Image.fromarray((img * 255).round().astype(np.uint8)).resize((size, size), Image.LANCZOS).save(path)


def evaluate_object(ev, o, condition, args):
    gt_dir = os.path.join(GT_DIR, o['short'])
    sample_dir = os.path.join(SAMPLES_DIR, condition, o['short'])
    render_dir = os.path.join(EVAL_DIR, condition, 'renders', o['short'])
    os.makedirs(render_dir, exist_ok=True)
    cams, gt_views = load_gt_views(gt_dir)
    gt = load_npz(os.path.join(gt_dir, 'gt_mesh.npz'))
    gt_align = sample_surface(gt.verts, gt.faces, N_ALIGN, seed=1)
    gt_eval = sample_surface(gt.verts, gt.faces, N_EVAL, seed=2)
    for k in ['input', REAR_VIEW]:
        save_thumb(gt_views[k][0], os.path.join(render_dir, f'gt_{k}.png'))
    info = {'object': o, 'condition': condition}

    # ---- alignment noise floor: perturbed copies of GT aligned back to GT ----
    rng = np.random.default_rng(0)
    floor = []
    gt_resample = sample_surface(gt.verts, gt.faces, N_EVAL, seed=99)
    info['sampling_floor'] = chamfer_fscore(gt_resample, gt_eval)
    for trial in range(args.floor_trials):
        Rr = Rotation.random(random_state=rng.integers(1 << 31)).as_matrix()
        M = np.eye(4)
        M[:3, :3] = np.exp(rng.uniform(np.log(0.5), np.log(2.0))) * Rr
        pert = gt.transformed(M)
        extent = (pert.verts.max(0) - pert.verts.min(0)).max()
        pert = TexMesh(pert.verts + rng.normal(0, args.jitter * extent, pert.verts.shape),
                       pert.faces, pert.uv, pert.texture)
        pert = pert.transformed(normalize_unit_box(pert.verts))
        src = sample_surface(pert.verts, pert.faces, N_ALIGN, seed=100 + trial)
        r = align(src, gt_align)
        aligned = pert.transformed(r['M'])
        row = ev.geo(aligned, gt_eval, seed=200 + trial)
        row.update(ev.image_metrics(aligned, cams, gt_views)[0])
        row['rot_err_deg'] = rotation_angle_deg(r['R'] @ Rr)
        floor.append(row)
    info['noise_floor_trials'] = floor
    info['noise_floor'] = {k: float(np.mean([f[k] for f in floor])) for k in floor[0]}
    info['noise_floor_max'] = {k: float(np.max([f[k] for f in floor])) for k in floor[0]}

    # ---- per-sample alignment to GT ----
    seeds = sorted(int(f[5:7]) for f in os.listdir(sample_dir) if f.startswith('seed_') and f.endswith('.glb'))
    seeds = [s for s in seeds if s < args.K]
    rows, raw_align, raw_eval, R_gt = [], {}, {}, {}
    for s in seeds:
        mesh = load_trellis_glb(os.path.join(sample_dir, f'seed_{s:02d}.glb'))
        mesh = mesh.transformed(normalize_unit_box(mesh.verts))       # raw TRELLIS frame, unit box
        raw_align[s] = sample_surface(mesh.verts, mesh.faces, N_ALIGN, seed=300 + s)
        raw_eval[s] = sample_surface(mesh.verts, mesh.faces, N_EVAL, seed=400 + s)
        r = align(raw_align[s], gt_align)
        R_gt[s] = r['R']
        aligned = mesh.transformed(r['M'])
        row = {'condition': condition, 'object': o['short'], 'category': o.get('category', ''), 'seed': s}
        row.update(chamfer_fscore(transform_points(r['M'], raw_eval[s]), gt_eval))
        img, keep = ev.image_metrics(aligned, cams, gt_views, keep=('input', REAR_VIEW))
        row.update(img)
        for k, im in keep.items():
            save_thumb(im, os.path.join(render_dir, f'seed_{s:02d}_{k}.png'))
        row.update(align_scale=r['scale'], align_rot_to_gt_deg=r['rot_deg'])
        # repeatability: re-align from a random initial orientation; CD change is alignment-induced error
        Rr = Rotation.random(random_state=1000 + s).as_matrix()
        Mr = np.eye(4)
        Mr[:3, :3] = Rr
        rot_pts = transform_points(Mr, raw_align[s])
        Mn = normalize_unit_box(rot_pts.cpu().numpy())
        r2 = align(transform_points(Mn, rot_pts), gt_align, seed=1)
        M_total = r2['M'] @ Mn @ Mr
        cd2 = chamfer_fscore(transform_points(M_total, raw_eval[s]), gt_eval)['cd_l2']
        row.update(realign_cd_l2=cd2, realign_abs_delta_cd_l2=abs(cd2 - row['cd_l2']))
        rows.append(row)
        print(f"  {o['short']} seed {s}: cd_l2 {row['cd_l2']:.2e} F {row['fscore']:.3f} "
              f"lpips {row['heldout_lpips']:.3f} iou_in {row['input_iou']:.3f}", flush=True)

    # ---- frame consistency (raw outputs, seed 0 as reference) ----
    ref = seeds[0]
    fc = []
    for s in seeds[1:]:
        r = align(raw_align[s], raw_align[ref])
        raw_cd = chamfer_fscore(raw_eval[s], raw_eval[ref])['cd_l2']
        al_cd = chamfer_fscore(transform_points(r['M'], raw_eval[s]), raw_eval[ref])['cd_l2']
        via_gt = rotation_angle_deg(R_gt[ref].T @ R_gt[s])
        tilt = float(np.degrees(np.arccos(np.clip(r['R'][2, 2], -1, 1))))  # up-axis change; defined under z-symmetry
        fc.append({'seed': s, 'rot_to_ref_deg': r['rot_deg'], 'tilt_to_ref_deg': tilt, 'rot_via_gt_deg': via_gt,
                   'raw_cd_l2': raw_cd, 'aligned_cd_l2': al_cd, 'scale': r['scale']})
        next(x for x in rows if x['seed'] == s).update(
            frame_rot_to_seed0_deg=r['rot_deg'], frame_tilt_to_seed0_deg=tilt, frame_rot_via_gt_deg=via_gt,
            frame_raw_cd_l2_to_seed0=raw_cd, frame_aligned_cd_l2_to_seed0=al_cd)
    info['frame_consistency'] = fc

    # ---- pairwise seed-to-seed (aligned to each other) ----
    n = len(seeds)
    pw = {k: np.full((n, n), np.nan) for k in ['cd_l2', 'cd_l1', 'fscore', 'raw_cd_l2']}
    for i in range(n):
        for j in range(i + 1, n):
            r = align(raw_align[seeds[i]], raw_align[seeds[j]])
            m = chamfer_fscore(transform_points(r['M'], raw_eval[seeds[i]]), raw_eval[seeds[j]])
            for k in ['cd_l2', 'cd_l1', 'fscore']:
                pw[k][i, j] = pw[k][j, i] = m[k]
            pw['raw_cd_l2'][i, j] = pw['raw_cd_l2'][j, i] = chamfer_fscore(raw_eval[seeds[i]],
                                                                           raw_eval[seeds[j]])['cd_l2']
    for idx, row in enumerate(rows):
        row['mean_pairwise_cd_l2'] = float(np.nanmean(pw['cd_l2'][idx]))
        row['mean_pairwise_cd_l1'] = float(np.nanmean(pw['cd_l1'][idx]))
    info['pairwise'] = {'seeds': seeds, **{k: v.tolist() for k, v in pw.items()}}
    return rows, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--condition', default='default')
    ap.add_argument('--K', type=int, default=16)
    ap.add_argument('--objects', nargs='*')
    ap.add_argument('--config', default=None)
    ap.add_argument('--floor_trials', type=int, default=5)
    ap.add_argument('--jitter', type=float, default=0.005, help='vertex jitter std, fraction of bbox size')
    args = ap.parse_args()

    out = os.path.join(EVAL_DIR, args.condition)
    os.makedirs(os.path.join(out, 'objects'), exist_ok=True)
    gen_log = {}
    log_path = os.path.join(SAMPLES_DIR, args.condition, 'gen_log.csv')
    if os.path.exists(log_path):
        for r in csv.DictReader(open(log_path)):
            if r['status'] == 'ok':
                gen_log[(r['object'], int(r['seed']))] = r
    ev = Evaluator()
    all_rows = []
    for o in load_objects(args.config, only=args.objects):
        t0 = time.time()
        rows, info = evaluate_object(ev, o, args.condition, args)
        for row in rows:
            g = gen_log.get((row['object'], row['seed']), {})
            row.update(gen_s=g.get('gen_s'), glb_s=g.get('glb_s'), peak_alloc_gb=g.get('peak_alloc_glb_gb'))
        info['eval_seconds'] = time.time() - t0
        json.dump(info, open(os.path.join(out, 'objects', f"{o['short']}.json"), 'w'), indent=1)
        all_rows += rows
        print(f"{o['short']}: {len(rows)} samples, eval {time.time() - t0:.0f}s", flush=True)

    # merge with existing rows for objects not re-evaluated in this run
    res_path = os.path.join(out, 'results.csv')
    done = {r['object'] for r in all_rows}
    if os.path.exists(res_path):
        all_rows = [r for r in csv.DictReader(open(res_path)) if r['object'] not in done] + all_rows
    fields = list(dict.fromkeys(k for r in all_rows for k in r))
    with open(res_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(all_rows)
    print('wrote', res_path)


if __name__ == '__main__':
    main()
