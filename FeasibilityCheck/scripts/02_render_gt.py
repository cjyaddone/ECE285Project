"""Normalize GSO meshes to a centered unit bounding box, render 1 input view + 8 held-out views (512x512 RGBA), save cameras.

Outputs per object in data/gt/<short>/:
  gt_mesh.npz (+ gt_mesh_texture.png)  normalized GT mesh (Z-up, unit bbox, centered)
  input.png                            RGBA input view for TRELLIS
  heldout_XX.png                       RGBA held-out views
  cameras.json                         camera parameters (see pilot/render.py for the convention)
--preview writes data/gt/_preview_<short>.png (8 azimuths) to help choose `input_azimuth_deg` in configs/objects.json.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pilot.common import GSO_DIR, GT_DIR, load_objects
from pilot.meshio import load_gso, normalize_unit_box, save_npz
from pilot.render import Renderer, make_camera

INPUT_ELEVATION = 20.0
DEFAULT_INPUT_AZIMUTH = 30.0
# held-out views: (azimuth offset from the input view, elevation). Covers sides, rear and one high view.
HELDOUT = [(45, 10), (90, 25), (135, 10), (180, 20), (225, 10), (270, 25), (315, 10), (180, 55)]


def to_rgba(rgb, alpha):
    return Image.fromarray((np.concatenate([rgb, alpha[..., None]], -1) * 255).round().astype(np.uint8), 'RGBA')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--objects', nargs='*')
    ap.add_argument('--config', default=None, help='objects json (default configs/objects.json)')
    ap.add_argument('--preview', action='store_true')
    args = ap.parse_args()
    renderer = Renderer()
    for o in load_objects(args.config, only=args.objects):
        mesh = load_gso(os.path.join(GSO_DIR, o['name']))
        mesh = mesh.transformed(normalize_unit_box(mesh.verts))
        os.makedirs(GT_DIR, exist_ok=True)
        if args.preview:
            tiles = [renderer.render(mesh, make_camera(az, INPUT_ELEVATION, res=256))[0] for az in range(0, 360, 45)]
            grid = np.concatenate(tiles, 1)
            Image.fromarray((grid * 255).astype(np.uint8)).save(os.path.join(GT_DIR, f'_preview_{o["short"]}.png'))
            continue
        out = os.path.join(GT_DIR, o['short'])
        os.makedirs(out, exist_ok=True)
        save_npz(mesh, os.path.join(out, 'gt_mesh.npz'))
        az0 = o.get('input_azimuth_deg', DEFAULT_INPUT_AZIMUTH)
        cams = {'input': make_camera(az0, INPUT_ELEVATION)}
        for i, (daz, el) in enumerate(HELDOUT):
            cams[f'heldout_{i:02d}'] = make_camera((az0 + daz) % 360, el)
        for k, cam in cams.items():
            to_rgba(*renderer.render(mesh, cam, bg=0.0)).save(os.path.join(out, f'{k}.png'))
        json.dump({'object': o, 'convention': 'world Z-up; w2c/c2w OpenGL (camera looks down -z); K in pixels',
                   'cameras': cams}, open(os.path.join(out, 'cameras.json'), 'w'), indent=1)
        print('rendered', o['short'])


if __name__ == '__main__':
    main()
