"""Run TRELLIS-image-large on each object's RGBA input view for K seeds; export one GLB per sample.

Outputs in outputs/samples/<condition>/<short>/seed_XX.glb, plus outputs/samples/<condition>/gen_log.csv with
per-sample generation time, GLB export time and peak GPU memory. Existing GLBs are skipped (resumable).
"""
import argparse
import csv
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pilot.common import CONDITIONS, GT_DIR, SAMPLES_DIR, load_objects, setup_trellis_env

setup_trellis_env()
# 16 GB card shared with the desktop: reduce fragmentation so reserved memory stays below VRAM (WDDM spills otherwise)
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from trellis.pipelines import TrellisImageTo3DPipeline  # noqa: E402
from trellis.utils import postprocessing_utils  # noqa: E402

LOG_FIELDS = ['condition', 'object', 'seed', 'status', 'gen_s', 'glb_s', 'peak_alloc_gen_gb', 'peak_alloc_glb_gb',
              'peak_reserved_gb', 'n_verts_raw', 'n_faces_raw', 'error']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--condition', default='default', choices=list(CONDITIONS))
    ap.add_argument('--K', type=int, default=16)
    ap.add_argument('--objects', nargs='*')
    ap.add_argument('--config', default=None)
    args = ap.parse_args()

    pipe = TrellisImageTo3DPipeline.from_pretrained('microsoft/TRELLIS-image-large')
    pipe.cuda()
    cond_kwargs = CONDITIONS[args.condition]
    out_root = os.path.join(SAMPLES_DIR, args.condition)
    os.makedirs(out_root, exist_ok=True)
    log_path = os.path.join(out_root, 'gen_log.csv')
    new_log = not os.path.exists(log_path)
    log_f = open(log_path, 'a', newline='')
    log = csv.DictWriter(log_f, LOG_FIELDS)
    if new_log:
        log.writeheader()

    for o in load_objects(args.config, only=args.objects):
        out_dir = os.path.join(out_root, o['short'])
        os.makedirs(out_dir, exist_ok=True)
        image = Image.open(os.path.join(GT_DIR, o['short'], 'input.png'))
        pipe.preprocess_image(image).save(os.path.join(out_dir, 'input_preprocessed.png'))
        for seed in range(args.K):
            glb_path = os.path.join(out_dir, f'seed_{seed:02d}.glb')
            if os.path.exists(glb_path):
                continue
            row = {'condition': args.condition, 'object': o['short'], 'seed': seed}
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                t0 = time.time()
                outputs = pipe.run(image, seed=seed, formats=['gaussian', 'mesh'], **cond_kwargs)
                torch.cuda.synchronize()
                t1 = time.time()
                row['peak_alloc_gen_gb'] = torch.cuda.max_memory_allocated() / 1e9
                mesh = outputs['mesh'][0]
                row['n_verts_raw'], row['n_faces_raw'] = len(mesh.vertices), len(mesh.faces)
                torch.cuda.empty_cache()  # release sampler activations before GLB baking
                glb = postprocessing_utils.to_glb(outputs['gaussian'][0], mesh, simplify=0.95, texture_size=1024,
                                                  verbose=False)
                glb.export(glb_path)
                torch.cuda.synchronize()
                row.update(status='ok', gen_s=t1 - t0, glb_s=time.time() - t1,
                           peak_alloc_glb_gb=torch.cuda.max_memory_allocated() / 1e9,
                           peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9)
                del outputs, mesh, glb
            except Exception as e:  # log and continue; failures are reported in summary.md
                traceback.print_exc()
                row.update(status='failed', error=repr(e)[:300])
            log.writerow(row)
            log_f.flush()
            print(f"[{args.condition}] {o['short']} seed {seed}: {row.get('status')} "
                  f"gen {row.get('gen_s', 0):.1f}s glb {row.get('glb_s', 0):.1f}s "
                  f"peak {row.get('peak_alloc_glb_gb', 0):.1f}GB", flush=True)


if __name__ == '__main__':
    main()
