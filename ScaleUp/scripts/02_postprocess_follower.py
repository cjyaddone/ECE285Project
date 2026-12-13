"""Follow the generator: for every object whose K GLBs are complete, run (sequentially, one writer per file)
  FeasibilityCheck 04_evaluate.py   (GT alignment, CD labels, pairwise sample CD)      -> labels
  FeasibilityCheck 04b_upright_floor.py (alignment noise floor F)                       -> labels
  ConsensusRanker  01_extract_features.py (GT-free v1 features, unchanged)              -> test-time features
  ScaleUp          03_extra_features.py   (GT-free v2 features)                         -> test-time features
Objects are processed in batches (amortises model loading). Exits when the generator's DONE marker exists and
nothing is left. Completed objects are recorded in outputs/logs/postprocessed.txt (resumable).
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
FC = os.path.join(ROOT, 'FeasibilityCheck')
CR = os.path.join(ROOT, 'ConsensusRanker')
PY = sys.executable


def run(cmd, log):
    t = time.time()
    with open(log, 'a') as f:
        f.write(f'\n$ {" ".join(cmd)}\n'); f.flush()
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=HERE)
    print(f'  rc={rc} {time.time() - t:.0f}s :: {os.path.basename(cmd[1])}', flush=True)
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=os.path.join(HERE, 'configs', 'objects_new.json'))
    ap.add_argument('--condition', default='lowcfg')
    ap.add_argument('--K', type=int, default=16)
    ap.add_argument('--done_marker', default=os.path.join(HERE, 'outputs', 'logs', 'GENERATION_DONE'))
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--skip_extra', action='store_true')
    args = ap.parse_args()
    logs = os.path.join(HERE, 'outputs', 'logs')
    done_path = os.path.join(logs, 'postprocessed.txt')
    done = set(open(done_path).read().split()) if os.path.exists(done_path) else set()
    objs = json.load(open(args.config))['objects']
    sdir = os.path.join(FC, 'outputs', 'samples', args.condition)
    while True:
        gen_done = os.path.exists(args.done_marker)
        ready = [o['short'] for o in objs if o['short'] not in done and
                 all(os.path.exists(os.path.join(sdir, o['short'], f'seed_{s:02d}.glb')) for s in range(args.K))]
        if not ready:
            if gen_done:
                break
            time.sleep(60)
            continue
        batch = ready[:args.batch]
        print(f'[{time.strftime("%H:%M:%S")}] processing {batch}', flush=True)
        cfg = ['--config', args.config, '--objects', *batch]
        rcs = [run([PY, os.path.join(FC, 'scripts', '04_evaluate.py'), '--condition', args.condition, '--K', str(args.K), *cfg],
                   os.path.join(logs, 'eval.log'))]
        rcs.append(run([PY, os.path.join(FC, 'scripts', '04b_upright_floor.py'), *cfg], os.path.join(logs, 'floor.log')))
        rcs.append(run([PY, os.path.join(CR, 'scripts', '01_extract_features.py'), '--conditions', args.condition, *cfg],
                       os.path.join(logs, 'features_v1.log')))
        if not args.skip_extra:
            rcs.append(run([PY, os.path.join(HERE, 'scripts', '03_extra_features.py'), '--condition', args.condition, *cfg],
                           os.path.join(logs, 'features_v2.log')))
        if any(rcs):
            print('  a step failed; objects not marked done (see logs)', flush=True)
            time.sleep(30)
            if gen_done:
                break
            continue
        done |= set(batch)
        with open(done_path, 'a') as f:
            f.write('\n'.join(batch) + '\n')
    print('follower finished', flush=True)


if __name__ == '__main__':
    main()
