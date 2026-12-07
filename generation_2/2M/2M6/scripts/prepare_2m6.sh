#!/usr/bin/env bash
# 2M6: build plugins (judge bridge, creation bridge, graph3d translation)
# and link the 2M5 dual models into generation_2/2M/2M6/models/.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEN2_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${GEN2_DIR}/../../.." && pwd)"
MODELS="${GEN2_DIR}/models"
SRC_MODELS="${GEN2_DIR}/../2M5/models"
FAMILIES="algebra calculus linear_algebra number_theory probability combinatorics geometry logic"

build_plugins() {
  echo "=== building judgement bridge ==="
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
  echo "=== building graph3d translation plugin ==="
  gcc -Wall -Wextra -O3 -fPIC -std=c11 -shared \
    -o "${GEN2_DIR}/plugin/graph3d.so" \
    "${GEN2_DIR}/plugin/graph3d.c" -lm
}

link_models() {
  mkdir -p "${MODELS}"
  echo "=== linking 2M5 dual models ==="
  for fam in ${FAMILIES}; do
    for c in $(seq 1 8); do
      ln -sf "${SRC_MODELS}/alu_${fam}_clone${c}.lancius" \
             "${MODELS}/alu_${fam}_clone${c}.lancius"
    done
    ln -sf "${SRC_MODELS}/create_${fam}.lancius" "${MODELS}/create_${fam}.lancius"
    echo "  ${fam}: judge clones + create model linked"
  done
  if [ -f "${GEN2_DIR}/../2M5/conformal.json" ]; then
    cp "${GEN2_DIR}/../2M5/conformal.json" "${GEN2_DIR}/conformal.json"
    echo "  conformal.json copied"
  fi
}

cmd="${1:-all}"
case "$cmd" in
  build) build_plugins ;;
  link) link_models ;;
  all) build_plugins; link_models ;;
  *) echo "Usage: $0 {build|link|all}"; exit 1 ;;
esac
echo "=== 2M6 prepare '${cmd}' complete ==="
ls -la "${MODELS}" | head -12
