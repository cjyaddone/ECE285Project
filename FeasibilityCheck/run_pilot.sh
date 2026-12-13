#!/usr/bin/env bash
# End-to-end pilot (Linux). Usage: ./run_pilot.sh [K] [conditions...]   e.g. ./run_pilot.sh 16 default lowcfg
set -euo pipefail
cd "$(dirname "$0")"
K=${1:-16}; shift || true
if [ $# -eq 0 ]; then CONDS=(default lowcfg); else CONDS=("$@"); fi
CONFIG=${CONFIG:-configs/objects.json}
PY=${PYTHON:-python}
# Linux/sm_86 server: stock xformers kernels work, so prefer them over the Windows sdpa fallback in pilot/common.py
export ATTN_BACKEND=${ATTN_BACKEND:-xformers} SPARSE_ATTN_BACKEND=${SPARSE_ATTN_BACKEND:-xformers}
mkdir -p outputs/logs

$PY scripts/01_download_gso.py --config "$CONFIG"
$PY scripts/02_render_gt.py --config "$CONFIG"
for c in "${CONDS[@]}"; do
  $PY scripts/03_generate.py --condition "$c" --K "$K" --config "$CONFIG" 2>&1 | tee -a "outputs/logs/gen_$c.log"
  $PY scripts/04_evaluate.py --condition "$c" --K "$K" --config "$CONFIG" 2>&1 | tee "outputs/logs/eval_$c.log"
done
# supplementary upright noise floor; must run after 04 (04 rewrites the per-object json files)
$PY scripts/04b_upright_floor.py --config "$CONFIG" 2>&1 | tee outputs/logs/upright_floor.log
$PY scripts/05_summarize.py --conditions "${CONDS[@]}"
for c in "${CONDS[@]}"; do $PY scripts/06_contact_sheets.py --condition "$c"; done
