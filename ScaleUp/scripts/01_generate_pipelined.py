"""GPU-efficient TRELLIS generation: batched sampling (1 producer) + concurrent GLB baking (N worker processes).

Why: the serial pilot script (FeasibilityCheck/scripts/03_generate.py) ran at ~30% GPU utilisation. Profiling showed
 * SLat sampling is launch-bound at batch 1 (5.9 s/sample -> 1.1 s/sample at batch 8),
 * to_glb is ~27 s/sample, of which 22 s is the 2500-step texture optimisation, CPU/launch-bound at ~27% GPU.
So the producer samples B seeds at once and hands raw (mesh, gaussian) outputs to N bakers via /dev/shm; bakers run
the *unchanged* to_glb (only bake_texture is replaced by a numerically equivalent sync-free version, scaleup/fastbake).

Output layout is identical to the pilot (outputs/samples/<cond>/<short>/seed_XX.glb) so 04_evaluate.py and the
ConsensusRanker feature extractor run unchanged. Sample k of an object = position k % B of batch k // B, where batch b
uses torch seed `base_seed + b` (logged). Structured latents are also saved (slat/seed_XX.npz) for latent features.
Resumable: objects whose 16 GLBs exist are skipped; partially done objects are regenerated batch-wise for missing seeds.
"""
import argparse
import csv
import gc
import os
import queue
import sys
import time
import traceback

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FC = os.path.join(os.path.dirname(HERE), 'FeasibilityCheck')
sys.path.insert(0, FC)
sys.path.insert(0, HERE)
from pilot.common import CONDITIONS, GT_DIR, SAMPLES_DIR, load_objects, setup_trellis_env  # noqa: E402

LOG_FIELDS = ['condition', 'object', 'seed', 'batch_seed', 'batch_pos', 'batch_size', 'status', 'gen_s', 'glb_s',
              'peak_alloc_gen_gb', 'n_verts_raw', 'n_faces_raw', 'worker', 'finished_at', 'error']
STAGE = '/dev/shm/trellis_stage'


def baker(wid, jobs, results):
    setup_trellis_env()
    import numpy as np
    import torch
    from trellis.representations.gaussian import Gaussian
    from trellis.representations.mesh.cube2mesh import MeshExtractResult
    from trellis.utils import postprocessing_utils
    from scaleup import fastbake
    fastbake.install()
    while True:
        job = jobs.get()
        if job is None:
            return
        row = job['row']
        try:
            np.random.seed(1000 * row['batch_seed'] + row['batch_pos'])
            d = torch.load(job['stage'], weights_only=False)
            g = Gaussian(**d['init_params'], device='cuda')
            for k in ['_xyz', '_features_dc', '_scaling', '_rotation', '_opacity']:
                setattr(g, k, d[k].cuda())
            g._features_rest = None
            mesh = MeshExtractResult(d['verts'].cuda(), d['faces'].cuda(), res=d['res'])
            t0 = time.time()
            for attempt in range(6):  # the producer can transiently hold most of the GPU on very large structures
                try:
                    np.random.seed(1000 * row['batch_seed'] + row['batch_pos'])
                    glb = postprocessing_utils.to_glb(g, mesh, simplify=0.95, texture_size=1024, verbose=False)
                    break
                except RuntimeError as e:  # torch OOM, or nvdiffrast 'Cuda error: 2[cudaMalloc...]'
                    if attempt == 5 or not ('cudaMalloc' in str(e) or 'out of memory' in str(e)):
                        raise
                    torch.cuda.empty_cache()
                    time.sleep(15)
            tmp = job['glb'] + '.tmp.glb'
            glb.export(tmp)
            os.replace(tmp, job['glb'])
            row.update(status='ok', glb_s=time.time() - t0)
            del g, mesh, glb, d
            torch.cuda.empty_cache()
        except Exception as e:
            traceback.print_exc()
            row.update(status='failed', error=repr(e)[:300])
        finally:
            if os.path.exists(job['stage']):
                os.remove(job['stage'])
        row.update(worker=wid, finished_at=time.time())
        results.put(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--condition', default='lowcfg', choices=list(CONDITIONS))
    ap.add_argument('--K', type=int, default=16)
    ap.add_argument('--B', type=int, default=8, help='samples per batched TRELLIS call')
    ap.add_argument('--workers', type=int, default=4, help='concurrent GLB bakers')
    ap.add_argument('--max_staged', type=int, default=12, help='bound on staged-but-unbaked samples (RAM in /dev/shm)')
    ap.add_argument('--base_seed', type=int, default=0)
    ap.add_argument('--config', default=None)
    ap.add_argument('--objects', nargs='*')
    ap.add_argument('--out_root', default=None, help='default: FeasibilityCheck/outputs/samples/<condition>')
    ap.add_argument('--log_name', default='gen_log_pipelined.csv')
    args = ap.parse_args()
    assert args.K % args.B == 0

    import torch.multiprocessing as mp
    ctx = mp.get_context('spawn')
    jobs, results = ctx.Queue(maxsize=args.max_staged), ctx.Queue()
    procs = [ctx.Process(target=baker, args=(i, jobs, results), daemon=True) for i in range(args.workers)]
    for p in procs:
        p.start()

    setup_trellis_env()
    import numpy as np
    import torch
    from PIL import Image
    from trellis.pipelines import TrellisImageTo3DPipeline
    pipe = TrellisImageTo3DPipeline.from_pretrained('microsoft/TRELLIS-image-large')
    pipe.cuda()
    cond_kwargs = CONDITIONS[args.condition]
    out_root = args.out_root or os.path.join(SAMPLES_DIR, args.condition)
    os.makedirs(out_root, exist_ok=True)
    os.makedirs(STAGE, exist_ok=True)
    log_path = os.path.join(out_root, args.log_name)
    new_log = not os.path.exists(log_path)
    log_f = open(log_path, 'a', newline='')
    log = csv.DictWriter(log_f, LOG_FIELDS)
    if new_log:
        log.writeheader()
    pending = 0
    t_start = time.time()
    n_done = 0

    def drain(block=False):
        nonlocal pending, n_done
        while pending:
            try:
                row = results.get(timeout=600) if block else results.get_nowait()
            except queue.Empty:
                return
            pending -= 1
            n_done += 1
            log.writerow(row)
            log_f.flush()
            el = time.time() - t_start
            print(f"[{row['object']} s{row['seed']:02d}] {row['status']} glb {row.get('glb_s', 0):.1f}s w{row['worker']} "
                  f"| done {n_done} in {el / 60:.1f} min = {el / max(n_done, 1):.1f} s/sample", flush=True)
            if block:
                block = False  # only wait for one, then poll

    objs = load_objects(args.config, only=args.objects)
    for o in objs:
        out_dir = os.path.join(out_root, o['short'])
        os.makedirs(os.path.join(out_dir, 'slat'), exist_ok=True)
        image = Image.open(os.path.join(GT_DIR, o['short'], 'input.png'))
        pre = pipe.preprocess_image(image)
        pre.save(os.path.join(out_dir, 'input_preprocessed.png'))
        for b in range(args.K // args.B):
            seeds = list(range(b * args.B, (b + 1) * args.B))
            if all(os.path.exists(os.path.join(out_dir, f'seed_{s:02d}.glb')) for s in seeds):
                continue
            bseed = args.base_seed + b
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.time()
            err = None
            try:
                with torch.no_grad():
                    cond = pipe.get_cond([pre])
                    torch.manual_seed(bseed)
                    coords = pipe.sample_sparse_structure(cond, args.B, cond_kwargs.get('sparse_structure_sampler_params', {}))
                    slat = pipe.sample_slat(cond, coords, cond_kwargs.get('slat_sampler_params', {}))
                    outs, failed = None, None
                    try:
                        outs = pipe.decode_slat(slat, ['gaussian', 'mesh'])
                    except RuntimeError as e:  # spconv int32 overflow on big batched structures -> decode one by one
                        failed = str(e)[:80]
                    if outs is None:  # outside the except block so the traceback (and its activations) is released
                        print(f"[{o['short']} b{b}] batched decode failed ({failed}...), decoding per sample", flush=True)
                        gc.collect(); torch.cuda.empty_cache()
                        outs = {'gaussian': [], 'mesh': []}
                        for i in range(args.B):
                            oi = pipe.decode_slat(slat[i], ['gaussian', 'mesh'])
                            outs['gaussian'] += oi['gaussian']; outs['mesh'] += [oi['mesh'][0]]
                            del oi
                            torch.cuda.empty_cache()
            except (torch.OutOfMemoryError, RuntimeError) as e:
                err = f'{type(e).__name__}: {str(e)[:200]}'
            if err is not None:
                print(f"[{o['short']} b{b}] GENERATION FAILED, skipping object: {err}", flush=True)
                with open(os.path.join(out_root, 'FAILED_objects.txt'), 'a') as fh:
                    fh.write(f"{o['short']}\tb{b}\t{err}\n")
                outs = slat = coords = cond = None
                gc.collect(); torch.cuda.empty_cache()
                break
            torch.cuda.synchronize()
            gen_s = (time.time() - t0) / args.B
            peak = torch.cuda.max_memory_allocated() / 1e9
            for i, s in enumerate(seeds):
                glb_path = os.path.join(out_dir, f'seed_{s:02d}.glb')
                if os.path.exists(glb_path):
                    continue
                g, m = outs['gaussian'][i], outs['mesh'][i]
                sl = slat[i]
                np.savez_compressed(os.path.join(out_dir, 'slat', f'seed_{s:02d}.npz'),
                                    coords=sl.coords[:, 1:].cpu().numpy().astype(np.uint8),
                                    feats=sl.feats.cpu().numpy().astype(np.float16))
                stage = os.path.join(STAGE, f"{o['short']}_{s:02d}.pt")
                torch.save({'init_params': g.init_params, '_xyz': g._xyz.cpu(), '_features_dc': g._features_dc.cpu(),
                            '_scaling': g._scaling.cpu(), '_rotation': g._rotation.cpu(), '_opacity': g._opacity.cpu(),
                            'verts': m.vertices.cpu(), 'faces': m.faces.int().cpu(), 'res': m.res}, stage)
                row = {'condition': args.condition, 'object': o['short'], 'seed': s, 'batch_seed': bseed, 'batch_pos': i,
                       'batch_size': args.B, 'gen_s': gen_s, 'peak_alloc_gen_gb': peak,
                       'n_verts_raw': len(m.vertices), 'n_faces_raw': len(m.faces)}
                while True:  # keep the result queue drained while waiting for a free staging slot
                    try:
                        jobs.put({'row': row, 'stage': stage, 'glb': glb_path}, timeout=1)
                        break
                    except queue.Full:
                        drain()
                pending += 1
            del outs, slat, coords, cond
            torch.cuda.empty_cache()
            drain()
    while pending:
        drain(block=True)
    for _ in procs:
        jobs.put(None)
    for p in procs:
        p.join()
    print(f'finished {n_done} samples in {(time.time() - t_start) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
