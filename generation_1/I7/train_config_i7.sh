#!/usr/bin/env bash
# I7 training configuration: 65 -> 4096 -> 2560 -> 5 (10,771,461 params)
#
# Usage:
#   source train_config_i7.sh          # exports I7_* env vars
#   ./train_config_i7.sh train-algebra # run one family trainer
#   ./train_config_i7.sh train-all     # run all 8 families sequentially
#   ./train_config_i7.sh eval          # run strict evaluation
#
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
I7_DIR="$REPO_DIR/generation_1/I7"
TRAINER="$REPO_DIR/build/bin/train_i6"
CORPUS_DIR="$I7_DIR/corpus"
MODELS_DIR="$I7_DIR/models_verified"
MUSD="$I7_DIR/corpus/mu_sd.txt"

# Architecture: 65 -> 4096 -> 2560 -> 5
I7_H1=4096
I7_H2=2560
I7_EPOCHS=80
I7_BATCH=256
I7_SEED=20261127
I7_LR=7.8125e-6  # mean-CE units == historical 0.002 at batch 256 (old 1/rows scaling)
I7_LR_MIN=0.01
I7_MOM=0.9
I7_WD=1e-4
I7_CLIP=5.0
I7_WARMUP=0.03
I7_EVAL_FRAC=0.5
I7_CORES=3
# Early stopping (0 = disabled)
I7_EARLY_STOP_PATIENCE=0
I7_EARLY_STOP_MIN_DELTA=1e-7

# Families (8)
I7_FAMILIES="algebra calculus linear_algebra number_theory probability combinatorics geometry logic"

# ---------------------------------------------------------------------------
# Train a single family
# ---------------------------------------------------------------------------
train_one() {
  local fam="$1"
  local corpus_dir="$CORPUS_DIR/$fam"
  local save_dir="$MODELS_DIR/$fam"
  local model_out="$MODELS_DIR/alu_$fam.lancius"
  local log_path="$MODELS_DIR/$fam/train.log"

  mkdir -p "$save_dir"

  echo "=== I7 train: $fam (65 -> $I7_H1 -> $I7_H2 -> 5) ==="
  env OMP_NUM_THREADS="$I7_CORES" "$TRAINER" "$corpus_dir" \
    "$I7_H1" "$I7_H2" "$I7_EPOCHS" "$I7_BATCH" \
    --seed "$I7_SEED" \
    --lr "$I7_LR" --lr-min "$I7_LR_MIN" --wd "$I7_WD" --mom "$I7_MOM" \
    --clip "$I7_CLIP" --warmup-frac "$I7_WARMUP" --eval-frac "$I7_EVAL_FRAC" \
    --mu-sd "$MUSD" \
    --overall-repeat 2 --pos-repeat 1 \
    --hard-negative-frac 0 --hard-negative-start 2 \
    --early-stop-patience "$I7_EARLY_STOP_PATIENCE" \
    --early-stop-min-delta "$I7_EARLY_STOP_MIN_DELTA" \
    --lancius-rows 128 \
    --export-lancius "$model_out" \
    --verify-lancius --strict-targets \
    --save-dir "$save_dir" 2>&1 | tee "$log_path"
}

# ---------------------------------------------------------------------------
# Train all families sequentially
# ---------------------------------------------------------------------------
train_all() {
  for fam in $I7_FAMILIES; do
    train_one "$fam" || { echo "FAILED: $fam"; return 1; }
  done
  echo "=== I7: all 8 family trainers complete ==="
}

# ---------------------------------------------------------------------------
# Evaluate (strict)
# ---------------------------------------------------------------------------
eval_all() {
  python3 "$I7_DIR/evaluate_i7.py" 1000 20261127 "$I7_DIR/results_verified" \
    --models-dir "$MODELS_DIR" \
    --corpus-dir "$CORPUS_DIR" \
    --strict-targets
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
cmd="${1:-help}"
case "$cmd" in
  train-one)
    train_one "${2:-algebra}"
    ;;
  train-all)
    train_all
    ;;
  eval)
    eval_all
    ;;
  full)
    train_all && eval_all
    ;;
  *)
    echo "Usage: $0 {train-one <fam>|train-all|eval|full|help}"
    echo "  Families: $I7_FAMILIES"
    ;;
esac
