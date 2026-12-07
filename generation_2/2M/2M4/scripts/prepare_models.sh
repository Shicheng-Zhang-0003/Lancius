#!/usr/bin/env bash
# ===========================================================================
# 2M4 / 1I8 — build the 64-ALU combined model tree.
#
# The 2M4 combined model is 8 verifier families x 8 clones = 64 ALUs, the
# same shape as 2M3.  Each clone is linked to the family's 1I8 graph3d
# trained model (alu_<family>_graph3d.lancius).  The 2M2 CPU and the
# in-process ALU bridge both look for the canonical names:
#
#     generation_2/2M/2M4/models/alu_<family>_clone<1..8>.lancius
#
# Fallback order for the source model:
#     generation_1/I7/models_verified/<fam>/alu_<fam>_graph3d.lancius
#     generation_1/I7/models_verified/alu_<fam>_graph3d.lancius
#     generation_1/I7/models_verified/<fam>/alu_<fam>.lancius
#     generation_1/I7/models_verified/alu_<fam>.lancius
#
# Usage:
#   ./generation_2/2M/2M4/scripts/prepare_models.sh           # symlink (default)
#   ./generation_2/2M/2M4/scripts/prepare_models.sh --copy    # hard copy
#   LANCIUS_REQUIRE_DISTINCT_CLONES=1 ...                  # fail unless every
#                                                          # clone payload differs
#
# HONESTY NOTE: until per-clone models are actually trained, all 8 clones of
# a family link to the SAME payload.  The runtime detects this aliasing and
# shares one loaded graph per family; the "8-clone median" is then the single
# model's verdict repeated 8 times, not an independent ensemble.  This script
# says so loudly instead of printing "64 independent ALUs".
# ===========================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${REPO_DIR}/../../.." && pwd)"
SRC="${REPO_ROOT}/generation_1/I7/models_verified"
TRAINED="${REPO_DIR}/models_trained"
DST="${REPO_DIR}/models"
MODE="link"

if [ "${1:-}" = "--copy" ]; then
    MODE="copy"
fi

FAMILIES="algebra calculus combinatorics geometry linear_algebra logic number_theory probability"

mkdir -p "${DST}"
MANIFEST="${DST}/manifest.txt"
: > "${MANIFEST}"

echo "=== 2M4 / 1I8: preparing 64-ALU combined model tree ==="
echo "  source: ${SRC}"
echo "  dest:   ${DST}"
echo "  mode:   ${MODE}"
echo ""

missing=0
for fam in ${FAMILIES}; do
    src=""
    for candidate in \
        "${TRAINED}/${fam}/alu_${fam}_graph3d.lancius" \
        "${SRC}/${fam}/alu_${fam}_graph3d.lancius" \
        "${SRC}/alu_${fam}_graph3d.lancius" \
        "${SRC}/${fam}/alu_${fam}.lancius" \
        "${SRC}/alu_${fam}.lancius"
    do
        if [ -f "${candidate}" ]; then
            src="${candidate}"
            break
        fi
    done

    if [ -z "${src}" ]; then
        echo "  MISSING source model for ${fam}" >&2
        missing=$((missing + 1))
        continue
    fi

    kind="graph3d"
    case "${src}" in
        *graph3d*) kind="graph3d" ;;
        *)         kind="base" ;;
    esac

    for c in $(seq 1 8); do
        dst="${DST}/alu_${fam}_clone${c}.lancius"
        rm -f "${dst}"
        if [ "${MODE}" = "copy" ]; then
            cp "${src}" "${dst}"
        else
            ln -s "${src}" "${dst}"
        fi
    done

    size=$(stat -L -c '%s' "${src}")
    printf '%-16s clone1..8  %10s bytes  %-7s  %s\n' \
        "${fam}" "${size}" "${kind}" "${src}"
    for c in $(seq 1 8); do
        printf '%s clone%d %s %s\n' "${fam}" "${c}" "${size}" "${src}" \
            >> "${MANIFEST}"
    done
done

count=$(find "${DST}" -maxdepth 1 -name 'alu_*_clone*.lancius' | wc -l)
unique=$(find "${DST}" -maxdepth 1 -name 'alu_*_clone*.lancius' \
         -exec realpath {} + | sort -u | wc -l)

echo ""
echo "  ALU files: ${count} / 64"
echo "  distinct model payloads: ${unique} (of 64 clone slots)"
if [ "${unique}" -lt 64 ]; then
    echo "  WARNING: clone slots alias ${unique} distinct payload(s); per-family" >&2
    echo "  clones are NOT independent models yet.  The runtime shares one graph" >&2
    echo "  per family for aliased trees, so the clone median carries no ensemble" >&2
    echo "  diversity.  Train distinct per-clone models to make it a real ensemble." >&2
    if [ "${LANCIUS_REQUIRE_DISTINCT_CLONES:-0}" = "1" ]; then
        echo "  ERROR: LANCIUS_REQUIRE_DISTINCT_CLONES=1 but only ${unique} distinct payloads" >&2
        exit 1
    fi
fi
if [ "${missing}" -ne 0 ]; then
    echo "  ERROR: ${missing} families missing source models" >&2
    exit 1
fi
if [ "${count}" -ne 64 ]; then
    echo "  ERROR: expected 64 ALU files, found ${count}" >&2
    exit 1
fi

read -r total_kb < <(du -skL "${DST}" | awk '{print $1}')
echo "  apparent size: $((total_kb / 1024)) MB"
echo "  manifest: ${MANIFEST}"
echo ""
echo "=== 64-ALU combined model tree ready (${unique} distinct payload(s) aliased into 64 clone slots) ==="
