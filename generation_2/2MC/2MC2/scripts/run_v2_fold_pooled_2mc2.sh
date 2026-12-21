#!/usr/bin/env bash
# Fair leave-one-algorithm-out fold evaluation of the pooled 2MC2 model.
#
# For every fold of the four small families: build a pooled v2 corpus with
# that fold's test/val algorithm removed from train, train the 1.647M model,
# then calibrate and evaluate on the clean fold directory.  Runs three
# trainings in parallel (18 cores / 3 x 6).
#
# Usage: generation_2/2MC/2MC2/scripts/run_v2_fold_pooled_2mc2.sh [workers]
set -u
ROOT="$(git rev-parse --show-toplevel)"
BASE="$ROOT/generation_2/2MC/2MC2"
WORKERS="${1:-3}"
declare -A TAIL=([probability]=4_probability [combinatorics]=5_combinatorics
                 [geometry]=6_geometry [logic]=7_logic)

run_one() {
  local fam="$1" fold="$2"
  local tag
  tag="$(basename "$fold")"
  local corpus="$BASE/corpus_v2_pooled_fold_${fam}_${tag}"
  local dir="$BASE/training_v2_pooled_fold_${fam}_${tag}"
  local log="$BASE/training_v2_pooled_fold_${fam}_${tag}.log"
  python3 "$BASE/scripts/make_fold_pooled_corpus_2mc2.py" --family "$fam" \
    --fold "$fold" --out "$corpus" --force >/dev/null 2>&1 || return 1
  "$ROOT/build/bin/train_create" "$corpus" 1024 1536 20 256 \
    --seed 20261217 --lr 0.02 --mask-inputs "53,57,61" --cores 6 \
    --save-dir "$dir" --export-lancius \
    "$BASE/models/create_v2_pooled_fold_${fam}_${tag}.lancius" \
    --lancius-rows 64 --verify-lancius > "$log" 2>&1 || return 1
  python3 "$BASE/scripts/calibrate_creation_2mc2_pred.py" --family "$fam" \
    --corpus "$fold" --ckpt "$dir/best.bin" --out-json "$dir/calib.json" \
    > "$dir/calib.log" 2>&1 || return 1
  echo "fold_pooled $fam $tag done"
}
export -f run_one
export BASE ROOT

specs=()
for fam in probability combinatorics geometry logic; do
  for fold in "$BASE/corpus_v2_family_${TAIL[$fam]}/folds"/*; do
    specs+=("$fam $fold")
  done
done
printf '%s\n' "${specs[@]}" | xargs -P "$WORKERS" -n 1 bash -c \
  'set -- $0; run_one "$1" "$2"' 2>/dev/null
echo V2_FOLD_POOLED_DONE
