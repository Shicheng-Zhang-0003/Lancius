#!/usr/bin/env bash
# Train + calibrate one small 2MC2 model per v2 leave-one-algo-out fold.
#
# The pooled v2 model is contaminated on every fold except fold 0 (other
# folds' test algorithms appear in the pooled train/val), so each fold gets
# its own 65->1024->1536->3 model trained only on that fold's train/val.
# Then threshold calibration runs on the fold val split and the fold test is
# reported at default and calibrated thresholds.
#
# Usage: generation_2/2MC/2MC2/scripts/run_v2_fold_models_2mc2.sh [family ...]
# Outputs (gitignored): training_v2_fold_<family>_<fold>/, logs next to it.
set -u
ROOT="$(git rev-parse --show-toplevel)"
BASE="$ROOT/generation_2/2MC/2MC2"
BIN="$ROOT/build/bin/train_create"
SEED=20261217
LR=0.02
EPOCHS=20
BATCH=16
CORES=6

FAMILIES=("$@")
if [ ${#FAMILIES[@]} -eq 0 ]; then
  FAMILIES=(probability combinatorics geometry logic)
fi
declare -A TAIL=([probability]=4_probability [combinatorics]=5_combinatorics
                 [geometry]=6_geometry [logic]=7_logic)

[ -x "$BIN" ] || { echo "FATAL: $BIN missing; run make build/bin/train_create"; exit 1; }

for fam in "${FAMILIES[@]}"; do
  root="$BASE/corpus_v2_family_${TAIL[$fam]}/folds"
  for fold in "$root"/*; do
    name="$(basename "$fold")"
    dir="$BASE/training_v2_fold_${fam}_${name}"
    log="$BASE/training_v2_fold_${fam}_${name}.log"
    mkdir -p "$dir"
    "$BIN" "$fold" 1024 1536 "$EPOCHS" "$BATCH" --seed "$SEED" --lr "$LR" \
      --mask-inputs "53,57,61" --cores "$CORES" --save-dir "$dir" \
      --export-lancius "$BASE/models/create_v2_fold_${fam}_${name}.lancius" \
      --lancius-rows 64 --verify-lancius > "$log" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then
      echo "train $fam $name rc=$rc (see $log)"
      continue
    fi
    python3 "$BASE/scripts/calibrate_creation_2mc2_pred.py" \
      --family "$fam" --corpus "$fold" --ckpt "$dir/best.bin" \
      --out-json "$dir/calib.json" > "$dir/calib.log" 2>&1
    rc=$?
    th="$(python3 -c "import json;print(json.load(open('$dir/calib.json'))['thresholds_csv'])" 2>/dev/null)"
    if [ -n "$th" ]; then
      python3 "$BASE/scripts/eval_creation_2mc2_pred.py" \
        --family "$fam" --corpus "$fold" --ckpt "$dir/best.bin" \
        --thresholds "$th" --out-json "$dir/eval_calibrated.json" \
        > "$dir/eval_calibrated.log" 2>&1
    fi
    echo "fold $fam $name train_rc=0 calib_rc=$rc th=${th:-none}"
  done
done
echo V2_FOLD_MODELS_DONE
