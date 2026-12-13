"""Per-sample cost of each TRELLIS stage on this GPU (for the cascade compute model, PLAN_CASCADE.md).

Measures, at batch 8 with the lowcfg sampler settings: stage-1 sparse-structure sampling, stage-2 structured-latent
sampling, decoding (gaussian + mesh), and GLB export with the fast bake (one process, sequential). Run on an idle GPU.
Output: outputs/results_v2/cascade/stage_times.json
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, 'scripts'))
gen = __import__('01_generate_pipelined')


def main():
    gen.setup_trellis_env()
    import numpy as np
    import torch
    from PIL import Image
    from trellis.pipelines import TrellisImageTo3DPipeline
    from trellis.utils import postprocessing_utils
    from scaleup import fastbake
    from pilot.common import GT_DIR
    fastbake.install()
    pipe = TrellisImageTo3DPipeline.from_pretrained('microsoft/TRELLIS-image-large')
    pipe.cuda()
    kw = gen.CONDITIONS['lowcfg']
    objs = ['dragon2h', 'fry_pan', 'colton_chukka']
    B = 8
    T = {'stage1': [], 'stage2': [], 'decode': [], 'glb': []}
    sync = torch.cuda.synchronize
    for i, o in enumerate(objs):
        pre = pipe.preprocess_image(Image.open(os.path.join(GT_DIR, o, 'input.png')))
        with torch.no_grad():
            cond = pipe.get_cond([pre])
        for rep in range(2):
            torch.manual_seed(rep)
            ng = torch.no_grad(); ng.__enter__()   # generation as 01_generate_pipelined; GLB bake (autograd) outside
            sync(); t0 = time.time()
            coords = pipe.sample_sparse_structure(cond, B, kw.get('sparse_structure_sampler_params', {}))
            sync(); t1 = time.time()
            slat = pipe.sample_slat(cond, coords, kw.get('slat_sampler_params', {}))
            sync(); t2 = time.time()
            outs = None
            try:
                outs = pipe.decode_slat(slat, ['gaussian', 'mesh'])
            except RuntimeError:          # as 01_generate_pipelined: fall back to per-sample decoding
                pass
            if outs is None:
                import gc
                gc.collect(); torch.cuda.empty_cache()
                outs = {'gaussian': [], 'mesh': []}
                for j in range(B):
                    oj = pipe.decode_slat(slat[j], ['gaussian', 'mesh'])
                    outs['gaussian'] += oj['gaussian']; outs['mesh'] += [oj['mesh'][0]]
                    del oj; torch.cuda.empty_cache()
            sync(); t3 = time.time()
            ng.__exit__(None, None, None)
            if i == 0 and rep == 0:      # warm-up batch: not counted
                continue
            T['stage1'].append((t1 - t0) / B)
            T['stage2'].append((t2 - t1) / B)
            T['decode'].append((t3 - t2) / B)
            for j in range(2):           # GLB export for 2 samples per batch
                np.random.seed(j)
                sync(); t4 = time.time()
                postprocessing_utils.to_glb(outs['gaussian'][j], outs['mesh'][j], simplify=0.95, texture_size=1024,
                                            verbose=False)
                sync(); T['glb'].append(time.time() - t4)
            del outs, slat, coords
            torch.cuda.empty_cache()
    res = {k: {'mean_s': float(np.mean(v)), 'n': len(v)} for k, v in T.items()}
    out = os.path.join(HERE, 'outputs', 'results_v2', 'cascade')
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, 'stage_times.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
