#!/usr/bin/env bash
# 2M5: build plugins, link judgement clones (2M4 models), prepare creation
# corpora, and train the per-family CREATION models (~19.4M params each).
#
# Judgement side: 10,771,461 params/family (2M4 convention, reused models).
# Creation side:  65->4096->4608->65 = 19,448,897 params/family (inpainting).
# Total per family slot: ~30.2M params.
#
# Usage:
#   ./generation_2/2M/2M5/scripts/prepare_2m5.sh [build|corpus|train|all]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEN2_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${GEN2_DIR}/../../.." && pwd)"
MODELS="${GEN2_DIR}/models"
TRAINED_JUDGE="${GEN2_DIR}/../2M4/models_trained"
FAMILIES="algebra calculus linear_algebra number_theory probability combinatorics geometry logic"
EPOCHS="${EPOCHS:-3}"
PARALLEL="${PARALLEL:-3}"
CORES_PER="${CORES_PER:-6}"

build_plugins() {
  echo "=== building judgement bridge (2M4 convention) ==="
  gcc -Wall -Wextra -O3 -fPIC -std=c11 \
    -I"${REPO_ROOT}/include" -I"${GEN2_DIR}/plugin" -shared \
    -o "${GEN2_DIR}/plugin/alu_verify_inprocess.so" \
    "${GEN2_DIR}/plugin/alu_verify_inprocess.c" \
    -L"${REPO_ROOT}/build/lib" -llancius -lm -lgomp -lpthread \
    -Wl,-rpath,"${REPO_ROOT}/build/lib"
  echo "=== building creation bridge ==="
  gcc -Wall -Wextra -O3 -fPIC -std=c11 \
    -I"${REPO_ROOT}/include" -I"${GEN2_DIR}/plugin" -shared \
    -o "${GEN2_DIR}/plugin/create_bridge.so" \
    "${GEN2_DIR}/plugin/create_bridge.c" \
    -L"${REPO_ROOT}/build/lib" -llancius -lm -lgomp -lpthread \
    -Wl,-rpath,"${REPO_ROOT}/build/lib"
}

link_judges() {
  mkdir -p "${MODELS}"
  echo "=== linking judgement clones from 2M4 trained models ==="
  for fam in ${FAMILIES}; do
    src=""
    for cand in \
      "${TRAINED_JUDGE}/${fam}/alu_${fam}_graph3d.lancius" \
      "${GEN2_DIR}/../2M4/models/alu_${fam}_clone1.lancius"; do
      if [ -f "${cand}" ]; then src="${cand}"; break; fi
    done
    if [ -z "${src}" ]; then echo "MISSING judge model for ${fam}" >&2; exit 1; fi
    for c in $(seq 1 8); do
      ln -sf "${src}" "${MODELS}/alu_${fam}_clone${c}.lancius"
    done
    echo "  ${fam}: judge <- ${src}"
  done
}

corpus_step() {
  echo "=== preparing creation corpora (I7 X subsample) ==="
  python3 "${SCRIPT_DIR}/prepare_corpus_2m5.py"
}

train_one() {
  local fam="$1"; local seed="$2"
  local out="${MODELS}/create_${fam}.lancius"
  local log="${GEN2_DIR}/training_create_${fam}.log"
  echo "=== training creation model: ${fam} (seed ${seed}) ==="
  "${REPO_ROOT}/build/bin/train_create" \
    "${GEN2_DIR}/corpus_create/${fam}" 4096 4608 "${EPOCHS}" 256 \
    --seed "${seed}" --lr 0.02 --inpaint \
    --cores "${CORES_PER}" \
    --save-dir "${GEN2_DIR}/training_create/${fam}" \
    --export-lancius "${out}" --lancius-rows 128 --verify-lancius \
    > "${log}" 2>&1
  echo "  done ${fam} (log: ${log})"
  grep "FINAL test creations" "${log}" || true
}

train_all() {
  mkdir -p "${GEN2_DIR}/training_create" "${MODELS}"
  local i=0
  local pids=()
  for fam in ${FAMILIES}; do
    i=$((i+1))
    local seed=$((20261127+i))
    (train_one "${fam}" "${seed}") &
    pids+=($!)
    echo "launched ${fam} pid=${pids[-1]} seed=${seed}"
    while [ "${#pids[@]}" -ge "${PARALLEL}" ]; do
      wait -n || echo "a creation trainer failed (see training_create_*.log)" >&2
      local alive=()
      for p in "${pids[@]}"; do
        if kill -0 "${p}" 2>/dev/null; then alive+=("${p}"); fi
      done
      pids=("${alive[@]}")
    done
  done
  for p in "${pids[@]}"; do wait "${p}" || echo "a creation trainer failed (see logs)" >&2; done
  for fam in ${FAMILIES}; do
    grep "FINAL test creations" "${GEN2_DIR}/training_create_${fam}.log" || true
  done
}

cmd="${1:-all}"
case "$cmd" in
  build) build_plugins ;;
  corpus) link_judges; corpus_step ;;
  train) train_all ;;
  all) build_plugins; link_judges; corpus_step; train_all ;;
  *) echo "Usage: $0 {build|corpus|train|all}"; exit 1 ;;
esac
echo "=== 2M5 prepare step '${cmd}' complete ==="
ls -la "${MODELS}" | head -20
