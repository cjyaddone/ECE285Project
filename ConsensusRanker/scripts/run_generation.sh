#!/usr/bin/env bash
# Generate + GT-evaluate the ranker-extension objects with the unchanged pilot pipeline (lowcfg, K=16, GLB).
# Writes into ../FeasibilityCheck/{outputs/samples,outputs/eval}/lowcfg/<obj> (additive; pilot rows are preserved).
set -euo pipefail
cd "$(dirname "$0")/.."
source ~/anaconda3/etc/profile.d/conda.sh; conda activate trellis
export ATTN_BACKEND=xformers SPARSE_ATTN_BACKEND=xformers
FC=../FeasibilityCheck; CFG=$PWD/configs/objects_new.json
python "$FC"/scripts/03_generate.py --condition lowcfg --K 16 --config "$CFG"
python "$FC"/scripts/04_evaluate.py --condition lowcfg --K 16 --config "$CFG"
python "$FC"/scripts/04b_upright_floor.py --config "$CFG"
