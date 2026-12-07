#!/usr/bin/env bash
# 2M4 / 1I8: retrain the 8 graph3d verifier families and rebuild the 64-ALU
# combined model tree.
#
# The base I7 checkpoints are the starting point; the ALU teacher is the
# verified 2M1 tree (NOT the regressed generation_1/I7/*_graph3d outputs).
# Targets are label-preserving (see README "Graph3d training").
#
# Usage:
#   ./generation_2/2M/2M4/scripts/train_1i8.sh build-plugin
#   ./generation_2/2M/2M4/scripts/train_1i8.sh train-one algebra
#   ./generation_2/2M/2M4/scripts/train_1i8.sh train-all
#   ./generation_2/2M/2M4/scripts/train_1i8.sh eval
#   ./generation_2/2M/2M4/scripts/train_1i8.sh full

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "${REPO_DIR}/../../.." && pwd)"
I7_CORPUS="${REPO_ROOT}/generation_1/I7/corpus"
I7_MODELS="${REPO_ROOT}/generation_1/I7/models_verified"
TEACHER="${REPO_ROOT}/generation_2/2M/2M1/models"
OUT_DIR="${REPO_DIR}/models_trained"
TRAINER="${REPO_ROOT}/build/bin/train_i6"
TRAIN_PY="${REPO_DIR}/scripts/graph3d_train.py"
PREPARE="${REPO_DIR}/scripts/prepare_models.sh"
ALU_PLUGIN="${REPO_DIR}/plugin/alu_verify_inprocess.so"
GRAPH3D_PLUGIN="${REPO_DIR}/plugin/graph3d.so"

FAMILIES="algebra calculus combinatorics geometry linear_algebra logic number_theory probability"

H1=4096
H2=2560
EPOCHS=3
BATCH=256
# Mean-CE LR (batch-invariant): 3.90625e-7 == historical 1e-4 at batch 256
# under train_i6's old 1/rows target scaling.
LR=3.90625e-7
SAMPLES=5000
THREADS=2

build_plugins() {
  # Rebuild whenever the .so is missing OR older than its source (the old
  # existence-only check silently kept stale plugins after C edits).
  if [ ! -f "${ALU_PLUGIN}" ] || \
     [ "${REPO_DIR}/plugin/alu_verify_inprocess.c" -nt "${ALU_PLUGIN}" ]; then
    echo "=== Building in-process ALU bridge ==="
    gcc -Wall -Wextra -O3 -fPIC -std=c11 \
      -I"${REPO_ROOT}/include" -I"${REPO_DIR}/plugin" -shared \
      -o "${ALU_PLUGIN}" "${REPO_DIR}/plugin/alu_verify_inprocess.c" \
      -L"${REPO_ROOT}/build/lib" -llancius -lm -lgomp -lpthread \
      -Wl,-rpath,"${REPO_ROOT}/build/lib"
  fi
  if [ ! -f "${GRAPH3D_PLUGIN}" ] || \
     [ "${REPO_DIR}/plugin/graph3d.c" -nt "${GRAPH3D_PLUGIN}" ]; then
    echo "=== Building graph3d plugin ==="
    gcc -Wall -Wextra -O3 -fPIC -std=c11 -shared \
      -o "${GRAPH3D_PLUGIN}" "${REPO_DIR}/plugin/graph3d.c" -lm
  fi
}

train_one() {
  local fam="$1"
  build_plugins
  mkdir -p "${OUT_DIR}/${fam}"
  echo "=== 2M4/1I8 train: ${fam} (65 -> ${H1} -> ${H2} -> 5) ==="
  python3 "${TRAIN_PY}" \
    --family "${fam}" \
    --corpus-dir "${I7_CORPUS}" \
    --models-dir "${TEACHER}" \
    --graph3d-plugin "${GRAPH3D_PLUGIN}" \
    --alu-plugin "${ALU_PLUGIN}" \
    --output "${OUT_DIR}/${fam}/alu_${fam}_graph3d.lancius" \
    --n-samples "${SAMPLES}" \
    --epochs "${EPOCHS}" \
    --lr "${LR}" --lr-min 1.0 --warmup-frac 0 \
    --resume-from "${I7_MODELS}/${fam}/best.bin" \
    --h1 "${H1}" --h2 "${H2}" --batch "${BATCH}" \
    --threads "${THREADS}"
}

train_all() {
  for fam in ${FAMILIES}; do
    train_one "${fam}"
  done
}

prepare() {
  "${PREPARE}"
}

evaluate() {
  # C evaluator preferred (clone-1 fast path, identical metrics);
  # falls back to the Python evaluator if the binary is missing.
  if [ -x "${REPO_ROOT}/build/bin/eval_batch" ]; then
    "${REPO_ROOT}/build/bin/eval_batch" \
      --plugin "${ALU_PLUGIN}" --models "${REPO_DIR}/models" \
      --corpus "${I7_CORPUS}" --rows 200
  else
    python3 "${REPO_DIR}/scripts/eval_2m4_all.py" \
      --models-dir "${REPO_DIR}/models" --n 200
  fi
}

cmd="${1:-help}"
case "$cmd" in
  build-plugin) build_plugins ;;
  train-one)    train_one "${2:-algebra}"; prepare ;;
  train-all)    train_all; prepare ;;
  eval)         evaluate ;;
  full)         train_all; prepare; evaluate ;;
  *)
    echo "Usage: $0 {build-plugin|train-one <fam>|train-all|eval|full}"
    echo "  Families: ${FAMILIES}"
    ;;
esac
