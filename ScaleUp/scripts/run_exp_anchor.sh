#!/usr/bin/env bash
# (1) cascade re-run that records the returned seeds (tag picks; CPU)
# (3) cheap stage-1 verifier: anchor-registration features (GPU, one process) -> v2 features -> cascade (tag anchor)
cd "$(dirname "$0")/.."
source ~/anaconda3/etc/profile.d/conda.sh; conda activate trellis
export ATTN_BACKEND=xformers SPARSE_ATTN_BACKEND=xformers
L=outputs/logs/ss
CFG=configs/objects_heldout250.json
pids=()
for r in 0 1; do for f in 0 1 2 3 4; do
  NTHREADS=6 python scripts/13_cascade_eval.py --rep $r --fold $f --tag picks > $L/picks_r${r}_f${f}.log 2>&1 &
  pids+=($!)
done; done
python scripts/17_anchor_features.py --config $CFG > $L/anchor_v1.log 2>&1
python scripts/03_extra_features.py --condition lowcfg_ssa --config $CFG > $L/anchor_v2.log 2>&1
echo ANCHOR_FEATURES_DONE >> $L/chain.log
wait "${pids[@]}"
echo PICKS_DONE >> $L/chain.log
for r in 0 1; do for f in 0 1 2 3 4; do
  NTHREADS=6 python scripts/13_cascade_eval.py --rep $r --fold $f --ss_cond lowcfg_ssa --tag anchor \
      > $L/anchor_r${r}_f${f}.log 2>&1 &
done; done
wait
echo ANCHOR_CASCADE_DONE >> $L/chain.log
