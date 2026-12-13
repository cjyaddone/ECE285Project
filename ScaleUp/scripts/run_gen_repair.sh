#!/bin/bash
# generator only (follower already running); a second pass repairs any samples that failed in the first
cd "$(dirname "$0")/.."; source ~/anaconda3/etc/profile.d/conda.sh; conda activate trellis
export ATTN_BACKEND=xformers SPARSE_ATTN_BACKEND=xformers
for pass in 1 2; do
  python scripts/01_generate_pipelined.py --condition lowcfg --K 16 --B 8 --workers 4 --config configs/objects_new.json >> outputs/logs/generation.log 2>&1
done
touch outputs/logs/GENERATION_DONE
