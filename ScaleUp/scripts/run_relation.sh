#!/usr/bin/env bash
# Relation-aware heads (outputs/results_v2/PLAN_RELATION.md): pooled 5-fold group CV on the same folds as pooled_*.
cd "$(dirname "$0")/.."
source ~/anaconda3/etc/profile.d/conda.sh; conda activate trellis
L=outputs/logs/rel; mkdir -p $L
for c in R_pure R_full R_res R_-edge; do
  NTHREADS=12 python scripts/04_train_eval_v2.py --config configs/objects_all3.json --configs $c --tag pooled_$c \
      > $L/pooled_$c.log 2>&1 &
done
wait
echo REL_DONE >> $L/chain.log
