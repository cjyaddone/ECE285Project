#!/usr/bin/env bash
# Stage-1 candidates (condition lowcfg_ss): meshes from saved sparse structures, then v1 + v2 GT-free features.
cd "$(dirname "$0")/.."
source ~/anaconda3/etc/profile.d/conda.sh; conda activate trellis
export ATTN_BACKEND=xformers SPARSE_ATTN_BACKEND=xformers
L=outputs/logs/ss; mkdir -p $L
OBJS=$(python -c "import json;print(' '.join(o['short'] for o in json.load(open('configs/objects_all3.json'))['objects']))")
python scripts/12_stage1_meshes.py --config configs/objects_all3.json > $L/meshes.log 2>&1
READY=$(for o in $OBJS; do [ -f ../FeasibilityCheck/outputs/samples/lowcfg_ss/$o/seed_15.glb ] && echo $o; done)
N=6; i=0
for o in $READY; do echo $o >> $L/shard_$((i % N)).txt; i=$((i+1)); done
for s in $(seq 0 $((N-1))); do
  ( ob=$(cat $L/shard_$s.txt | tr '\n' ' ')
    (cd ../ConsensusRanker && python scripts/01_extract_features.py --conditions lowcfg_ss \
        --config ../ScaleUp/configs/objects_all3.json --objects $ob) > $L/v1_$s.log 2>&1
    python scripts/03_extra_features.py --condition lowcfg_ss --config configs/objects_all3.json --objects $ob \
        > $L/v2_$s.log 2>&1 ) &
done
wait
echo SS_FEATURES_DONE >> $L/chain.log
