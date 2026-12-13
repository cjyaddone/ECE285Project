#!/usr/bin/env bash
# PLAN_CASCADE.md: after stage-1 features -> stage timing (GPU) + cascade evaluation (CPU, 10 shards).
cd "$(dirname "$0")/.."
source ~/anaconda3/etc/profile.d/conda.sh; conda activate trellis
export ATTN_BACKEND=xformers SPARSE_ATTN_BACKEND=xformers
L=outputs/logs/ss
until grep -q SS_FEATURES_DONE $L/chain.log 2>/dev/null; do sleep 60; done
python scripts/14_time_stages.py > $L/timing.log 2>&1 &
for r in 0 1; do for f in 0 1 2 3 4; do
  NTHREADS=6 python scripts/13_cascade_eval.py --rep $r --fold $f > $L/cascade_r${r}_f${f}.log 2>&1 &
done; done
wait
echo CASCADE_DONE >> $L/chain.log
