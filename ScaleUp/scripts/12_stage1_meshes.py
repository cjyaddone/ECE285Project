"""Stage-1 (sparse-structure) candidates as meshes, so the GT-free feature pipeline can score them before stage 2.

TRELLIS stage 1 samples a 64^3 occupancy grid (the `coords` of the structured latent, saved per seed in
outputs/samples/lowcfg/<obj>/slat/seed_XX.npz). Here each grid becomes a surface by marching cubes at 0.5 on a
lightly smoothed occupancy, in the raw TRELLIS frame (voxel centre = (c + 0.5) / 64 - 0.5), then rotated into TRELLIS's
GLB convention (v @ GLB_ROT, as postprocessing_utils.to_glb does). pilot.meshio.load_trellis_glb undoes that rotation,
so stage-1 meshes and final meshes share one frame. Untextured: renders use the renderer's uniform grey albedo.

Output: FeasibilityCheck/outputs/samples/lowcfg_ss/<obj>/seed_XX.glb  (condition 'lowcfg_ss')
"""
import argparse
import os
import sys

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FC = os.path.join(os.path.dirname(HERE), 'FeasibilityCheck')
sys.path[:0] = [FC]
from pilot.common import SAMPLES_DIR, load_objects  # noqa: E402
from pilot.meshio import GLB_ROT  # noqa: E402

RES = 64


def coords_to_mesh(coords, sigma=0.6, level=0.3):
    """sigma 0.6 smoothing: a 1-voxel sheet peaks at ~0.6 and a 1-voxel line at ~0.36, so level 0.3 keeps thin parts."""
    occ = np.zeros((RES + 2,) * 3, np.float32)
    c = coords.astype(int) + 1
    occ[c[:, 0], c[:, 1], c[:, 2]] = 1.0
    occ = gaussian_filter(occ, sigma)
    v, f, _, _ = marching_cubes(occ, level=level)
    v = (v - 1 + 0.5) / RES - 0.5                       # raw TRELLIS frame (z-up)
    return v @ GLB_ROT, f                               # GLB convention, as to_glb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=os.path.join(HERE, 'configs', 'objects_all3.json'))
    ap.add_argument('--src', default='lowcfg')
    ap.add_argument('--dst', default='lowcfg_ss')
    ap.add_argument('--objects', nargs='*')
    ap.add_argument('--K', type=int, default=16)
    a = ap.parse_args()
    done = skipped = 0
    for o in load_objects(a.config, only=a.objects):
        sd = os.path.join(SAMPLES_DIR, a.src, o['short'], 'slat')
        if not all(os.path.exists(os.path.join(sd, f'seed_{s:02d}.npz')) for s in range(a.K)):
            skipped += 1
            continue
        od = os.path.join(SAMPLES_DIR, a.dst, o['short'])
        os.makedirs(od, exist_ok=True)
        for s in range(a.K):
            p = os.path.join(od, f'seed_{s:02d}.glb')
            if os.path.exists(p):
                continue
            v, f = coords_to_mesh(np.load(os.path.join(sd, f'seed_{s:02d}.npz'))['coords'])
            trimesh.Trimesh(v, f, process=False).export(p)
        done += 1
    print(f'stage-1 meshes for {done} objects; {skipped} skipped (no saved structures)')


if __name__ == '__main__':
    main()
