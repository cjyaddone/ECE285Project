#!/usr/bin/env bash
# Pre-registered batch-3 analyses (outputs/results_v2/PREREGISTRATION_B3.md). Starts when batch-3 post-processing is done.
cd "$(dirname "$0")/.."
source ~/anaconda3/etc/profile.d/conda.sh; conda activate trellis
L=outputs/logs/b3; mkdir -p $L
ALL14="D_v1 M_v1 P_full P_soft P_base_all P_-resid P_-attn P_-gate P_tieloss P_v1feat P_lam0 P_lam3 P_base_voxknn P_base_allvox"
KEY="M_v1 P_full P_base_allvox D_v1"
TR="python scripts/04_train_eval_v2.py"
log() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a $L/chain.log; }

until grep -q ALL_DONE outputs/logs/follower_b3.log 2>/dev/null; do sleep 120; done
log "batch-3 post-processing done"

# GPU: label-validation flags for batch 3, then input-view-consistent labels for batch 3 (after the 176-object relabel)
(
  python scripts/06_validate_pose.py --config configs/objects_all3.json > $L/validate_pose.log 2>&1
  while pgrep -f "07_relabel_cam.py --config configs/objects_all.json" > /dev/null; do sleep 60; done
  python scripts/07_relabel_cam.py --config configs/objects_b3.json > $L/relabel_b3.log 2>&1
  log "GPU steps done"
) &
GPU=$!

# 1) B3-confirm (primary + secondary 1): train on the 176, test once on batch 3; 5 inner-validation repeats x 3 seeds
for c in $ALL14; do
  NTHREADS=4 $TR --config configs/objects_all.json --test_config configs/objects_b3.json --configs $c --repeats 5 \
      --tag b3_$c > $L/b3_$c.log 2>&1 &
done
wait $(jobs -p | grep -v "^$GPU$")
log "B3-confirm done"

# 2) pooled 5-fold CV over all objects (secondary 2) + learning curve
for c in $KEY; do
  NTHREADS=4 $TR --config configs/objects_all3.json --configs $c --tag pooled_$c > $L/pooled_$c.log 2>&1 &
done
for f in 0.25 0.5 0.75; do for c in M_v1 P_full P_base_allvox; do
  NTHREADS=4 $TR --config configs/objects_all3.json --configs $c --train_frac $f --Ks 16 8 --tag pooledlc_${f}_$c \
      > $L/pooledlc_${f}_$c.log 2>&1 &
done; done
wait $(jobs -p | grep -v "^$GPU$")
log "pooled CV + learning curve done"

# 3) input-view-consistent labels (secondary 5): main CV on the 176 and B3-confirm
wait $GPU
for c in $KEY; do
  NTHREADS=4 $TR --labels cam --config configs/objects_all.json --configs $c --tag cam_main_$c > $L/cam_main_$c.log 2>&1 &
  NTHREADS=4 $TR --labels cam --config configs/objects_all.json --test_config configs/objects_b3.json --configs $c \
      --repeats 5 --tag cam_b3_$c > $L/cam_b3_$c.log 2>&1 &
done
wait
log "cam-label runs done"

# reports
R="python scripts/05_report_v2.py"
FL=outputs/validation/flagged_objects.txt
m() { local p=$1; shift; for c in "$@"; do echo -n "${p}_$c "; done; }
$R --tag b3_P_base_allvox --merge $(m b3 $ALL14) --objects_from configs/objects_b3.json --out_name report_b3.md
$R --tag b3_P_base_allvox --merge $(m b3 $ALL14) --objects_from configs/objects_b3.json --exclude_file $FL --out_name report_b3_noflag.md
$R --tag pooled_P_full --merge $(m pooled $KEY) --out_name report_pooled_all.md
$R --tag pooled_P_full --merge $(m pooled $KEY) --objects_from configs/objects_b3.json --out_name report_pooled_b3.md
$R --tag cam_main_P_full --merge $(m cam_main $KEY) --objects_from configs/objects_new136.json --out_name report_cam_new136.md
$R --tag cam_b3_P_full --merge $(m cam_b3 $KEY) --objects_from configs/objects_b3.json --out_name report_cam_b3.md
log "ANALYSIS_DONE"
