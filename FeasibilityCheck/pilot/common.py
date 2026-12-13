"""Shared paths and config for the TRELLIS best-of-K feasibility pilot."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
GSO_DIR = os.path.join(DATA, 'gso')          # raw GSO downloads
GT_DIR = os.path.join(DATA, 'gt')            # normalized GT meshes + renders + cameras
OUT = os.path.join(ROOT, 'outputs')
SAMPLES_DIR = os.path.join(OUT, 'samples')   # TRELLIS GLBs, per condition
EVAL_DIR = os.path.join(OUT, 'eval')         # metrics, per condition
TRELLIS_DIR = os.path.join(ROOT, 'third_party', 'TRELLIS')

# Generation conditions. 'default' = pipeline.json sampler settings (25 steps, cfg 5.0 for both stages).
CONDITIONS = {
    'default': {},
    'lowcfg': {'sparse_structure_sampler_params': {'cfg_strength': 2.5},
               'slat_sampler_params': {'cfg_strength': 2.5}},
}


def load_objects(path=None, only=None):
    path = path or os.path.join(ROOT, 'configs', 'objects.json')
    objs = json.load(open(path))['objects']
    if only:
        keys = set(only)
        objs = [o for o in objs if o['short'] in keys or o['name'] in keys]
    return objs


def setup_trellis_env():
    """Backends that work on sm_120 / Windows (see README: xformers & flash_attn have no sm_120 Windows kernels)."""
    os.environ.setdefault('ATTN_BACKEND', 'sdpa')
    os.environ.setdefault('SPARSE_ATTN_BACKEND', 'sdpa')
    os.environ.setdefault('SPCONV_ALGO', 'native')
    if TRELLIS_DIR not in sys.path:
        sys.path.insert(0, TRELLIS_DIR)
