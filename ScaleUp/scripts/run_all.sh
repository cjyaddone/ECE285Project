#!/usr/bin/env bash
# Generation (GPU-saturating pipeline) + post-processing follower, both resumable.
cd "$(dirname "$0")/.."
source ~/anaconda3/etc/profile.d/conda.sh; conda activate trellis
export ATTN_BACKEND=xformers SPARSE_ATTN_BACKEND=xformers
rm -f outputs/logs/GENERATION_DONE
python scripts/02_postprocess_follower.py --config configs/objects_new.json > outputs/logs/follower.log 2>&1 &
python scripts/01_generate_pipelined.py --condition lowcfg --K 16 --B 8 --workers 4 --config configs/objects_new.json \
    > outputs/logs/generation.log 2>&1
touch outputs/logs/GENERATION_DONE
wait
echo ALL_DONE >> outputs/logs/follower.log
