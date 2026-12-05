#!/usr/bin/env bash
# 2M4 / 1I8: Train I7 verifier models WITH the 3D graph expansion plugin layer.
#
# This extends the I7 training pipeline (65 -> 4096 -> 2560 -> 5) with the
# graph3d plugin: features are encoded to 3D graph coordinates, ALUs sample
# the graph at those coordinates, and the model learns to traverse toward
# verdict = +1.
#
# The graph3d plugin integration works in two stages:
#   1. graph3d_train.py: encodes features → graph coords → samples ALU
#      verdicts → blends with labels → creates augmented corpus
#   2. train_i6: trains on the augmented corpus (standard CE training)
#
# Usage:
#   source generation_2/2M4/scripts/train_1i8.sh
#   train_1i8_one algebra          # single family
#   train_1i8_all                  # all 8 families sequentially
#   train_1i8_eval                 # strict evaluation with graph3d plugin
#

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "${REPO_DIR}/../.." && pwd)"
I7_DIR="${REPO_ROOT}/generation_1/I7"
I7_CORPUS="${I7_DIR}/corpus"
I7_MODELS="${I7_DIR}/models_verified"
I7_MUSD="${I7_DIR}/corpus/mu_sd.txt"
TRAINER="${REPO_ROOT}/build/bin/train_i6"
GRAPH3D_TRAIN="${REPO_DIR}/scripts/graph3d_train.py"
GRAPH3D_EVAL="${REPO_DIR}/scripts/eval_1i8.py"
GRAPH3D_PLUGIN_SRC="${REPO_DIR}/plugin/graph3d.c"
GRAPH3D_PLUGIN="${REPO_DIR}/plugin/graph3d.so"

# 2M4 / 1I8 architecture: same as I7 but WITH graph3d plugin layer
I4_H1=4096
I4_H2=2560
I4_EPOCHS=80
I4_BATCH=256
I4_SEED=20261127
I4_LR=0.002
I4_LR_MIN=0.01
I4_MOM=0.9
I4_WD=1e-4
I4_CLIP=5.0
I4_WARMUP=0.03
I4_EVAL_FRAC=0.5
I4_CORES=3

# Families (8)
I4_FAMILIES="algebra calculus linear_algebra number_theory probability combinatorics geometry logic"

# Graph3d plugin config
GRAPH3D_X_RES=64
GRAPH3D_Y_RES=8
GRAPH3D_Z_RES=5

# ---------------------------------------------------------------------------
# Build the graph3d plugin shared library
# ---------------------------------------------------------------------------
build_plugin() {
  if [ ! -f "${GRAPH3D_PLUGIN}" ] || [ "${GRAPH3D_PLUGIN_SRC}" -nt "${GRAPH3D_PLUGIN}" ]; then
    echo "=== Building graph3d plugin shared library ==="
    gcc -Wall -Wextra -g -O3 -fPIC -std=c11 \
      -I"${REPO_ROOT}/include" \
      -I"${REPO_DIR}/plugin" \
      -shared -o "${GRAPH3D_PLUGIN}" "${GRAPH3D_PLUGIN_SRC}" \
      -lm -ldl \
      || { echo "FAILED: plugin build"; return 1; }
    echo "=== Plugin built: ${GRAPH3D_PLUGIN} ==="
  else
    echo "=== Plugin already up to date: ${GRAPH3D_PLUGIN} ==="
  fi
}

CPU_BIN="${REPO_ROOT}/generation_2/2M2/bin/cpu"
ALU_PLUGIN="${REPO_DIR}/plugin/alu_verify_inprocess.so"

# ---------------------------------------------------------------------------
# Train a single family WITH graph3d plugin
# ---------------------------------------------------------------------------
train_1i8_one() {
  local fam="$1"
  build_plugin

  echo "=== 2M4/1I8 train: $fam (65 -> ${I4_H1} -> ${I4_H2} -> 5) + graph3d plugin ==="
  python3 "${GRAPH3D_TRAIN}" \
    --family "${fam}" \
    --corpus-dir "${I7_CORPUS}" \
    --models-dir "${I7_MODELS}" \
    --graph3d-plugin "${GRAPH3D_PLUGIN}" \
    --alu-plugin "${ALU_PLUGIN}" \
    --cpu-bin "${CPU_BIN}" \
    --output "${I7_MODELS}/${fam}/alu_${fam}_graph3d.lancius" \
    --n-samples 5000 \
    --epochs "${I4_EPOCHS}" \
    --blend-alpha 0.5 \
    --use-traverse \
    --max-steps 10 \
    --h1 "${I4_H1}" --h2 "${I4_H2}" \
    --batch "${I4_BATCH}" \
    --lr "${I4_LR}" \
    --seed "${I4_SEED}" \
    || { echo "FAILED: $fam"; return 1; }
}

# ---------------------------------------------------------------------------
# Train all families sequentially WITH graph3d plugin
# ---------------------------------------------------------------------------
train_1i8_all() {
  for fam in ${I4_FAMILIES}; do
    train_1i8_one "$fam" || { echo "FAILED: $fam"; return 1; }
  done
  echo "=== 2M4/1I8: all 8 family trainers complete with graph3d plugin ==="
}

# ---------------------------------------------------------------------------
# Evaluate (strict) WITH graph3d plugin
# ---------------------------------------------------------------------------
train_1i8_eval() {
  build_plugin
  python3 "${GRAPH3D_EVAL}" \
    --models-dir "${I7_MODELS}" \
    --corpus-dir "${I7_CORPUS}" \
    --graph3d-plugin "${GRAPH3D_PLUGIN}" \
    --alu-plugin "${ALU_PLUGIN}" \
    --cpu-bin "${CPU_BIN}" \
    --n-runs 100 \
    --strict-targets
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
cmd="${1:-help}"
case "$cmd" in
  train-one)
    train_1i8_one "${2:-algebra}"
    ;;
  train-all)
    train_1i8_all
    ;;
  eval)
    train_1i8_eval
    ;;
  full)
    train_1i8_all && train_1i8_eval
    ;;
  build-plugin)
    build_plugin
    ;;
  *)
    echo "Usage: $0 {train-one <fam>|train-all|eval|full|build-plugin|help}"
    echo "  Families: ${I4_FAMILIES}"
    echo ""
    echo "2M4 / 1I8: Train I7 verifier models WITH the 3D graph expansion plugin layer."
    echo "  train-one <fam>  Train one family with graph3d plugin"
    echo "  train-all        Train all 8 families sequentially with graph3d plugin"
    echo "  eval             Strict evaluation with graph3d plugin"
    echo "  full             Train all + evaluate"
    echo "  build-plugin     Build the graph3d shared library only"
    echo ""
    echo "The graph3d plugin encodes 65-dim features to 3D graph coordinates"
    echo "(x=problem bucket, y=family, z=verdict level), samples ALU verdicts"
    echo "at those coordinates, and blends them with labels as training targets."
    ;;
esac
