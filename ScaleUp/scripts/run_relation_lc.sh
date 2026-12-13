#!/usr/bin/env bash
# Learning curve for R_full (PLAN_RELATION.md scaling decision); same folds/subsampling as pooledlc_* runs.
cd "$(dirname "$0")/.."
source ~/anaconda3/etc/profile.d/conda.sh; conda activate trellis
L=outputs/logs/rel
for f in 0.25 0.5 0.75; do
  NTHREADS=16 python scripts/04_train_eval_v2.py --config configs/objects_all3.json --configs R_full --train_frac $f \
      --Ks 16 8 --tag pooledlc_${f}_R_full > $L/pooledlc_${f}_R_full.log 2>&1 &
done
wait
echo LC_DONE >> $L/chain.log
