#!/usr/bin/env bash
# Batch 3: generation (GPU-saturating pipeline, two passes for repairs) + post-processing follower. Resumable.
cd "$(dirname "$0")/.."
source ~/anaconda3/etc/profile.d/conda.sh; conda activate trellis
export ATTN_BACKEND=xformers SPARSE_ATTN_BACKEND=xformers
CFG=configs/objects_b3.json
MARK=outputs/logs/GENERATION_DONE_B3
rm -f $MARK
python scripts/02_postprocess_follower.py --config $CFG --done_marker $MARK > outputs/logs/follower_b3.log 2>&1 &
for pass in 1 2; do
  echo "=== pass $pass $(date)" >> outputs/logs/generation_b3.log
  python scripts/01_generate_pipelined.py --condition lowcfg --K 16 --B 8 --workers 4 --config $CFG \
      >> outputs/logs/generation_b3.log 2>&1
done
touch $MARK
wait
echo ALL_DONE >> outputs/logs/follower_b3.log
