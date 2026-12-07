#!/bin/bash
# ============================================================================
# 2M4 / 1I8: Train ALL I7 verifier families with 3D graph expansion plugin
#
# Trains each family sequentially with the graph3d plugin:
#   1. Calibrates feature vectors via graph3d plugin
#   2. Samples ALU verdicts via in-process liblancius
#   3. Blends labels with graph3d verdicts for training targets
#   4. Trains with train_i6 C trainer
#
# Usage:
#   ./generation_2/2M/2M4/scripts/train_all_2m4.sh [family1 family2 ...]
#
# Families (if none specified, all 8):
#   arithmetic, algebra, calculus, linear_algebra, number_theory,
#   probability, combinatorics, geometry, logic
# ============================================================================

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "${REPO_DIR}/../../.." && pwd)"
I7_DIR="${REPO_DIR}/generation_2/../../generation_1/I7"
I7_CORPUS="${I7_DIR}/corpus"
I7_MODELS="${I7_DIR}/models_verified"
I7_MUSD="${I7_DIR}/corpus/mu_sd.txt"
TRAINER="${REPO_ROOT}/build/bin/train_i6"
GRAPH3D_PLUGIN="${REPO_DIR}/plugin/graph3d.so"
ALU_PLUGIN="${REPO_DIR}/plugin/alu_verify_inprocess.so"
CPU_BIN="${REPO_DIR}/../../generation_2/2M/2M2/bin/cpu"

# Training hyperparameters
EPOCHS=40
BATCH=256
LR=7.8125e-6  # mean-CE units == historical 0.002 at batch 256 (old 1/rows scaling)
SEED=20261127
N_SAMPLES=5000
BLEND_ALPHA=0.5
MAX_STEPS=10

# Families to train (default: all 8)
FAMILIES="${@:-algebra calculus linear_algebra number_theory probability combinatorics geometry logic}"

echo "=============================================="
echo "2M4 / 1I8: Train ALL I7 families with 3D graph expansion"
echo "=============================================="
echo "Families: ${FAMILIES}"
echo "CPU binary: ${CPU_BIN}"
echo "Graph3D plugin: ${GRAPH3D_PLUGIN}"
echo "ALU plugin: ${ALU_PLUGIN}"
echo ""

# Verify prerequisites
for f in "${GRAPH3D_PLUGIN}" "${ALU_PLUGIN}" "${CPU_BIN}" "${TRAINER}"; do
    if [ ! -f "${f}" ]; then
        echo "ERROR: Missing file: ${f}"
        exit 1
    fi
done

for fam in ${FAMILIES}; do
    echo ""
    echo "=============================================="
    echo "Training ${fam}..."
    echo "=============================================="

    # Remove old log
    rm -f "${I7_MODELS}/${fam}/train_graph3d_${fam}.log"

    nohup python3 "${REPO_DIR}/scripts/graph3d_train.py" \
        --family "${fam}" \
        --corpus-dir "${I7_CORPUS}" \
        --models-dir "${I7_MODELS}" \
        --graph3d-plugin "${GRAPH3D_PLUGIN}" \
        --alu-plugin "${ALU_PLUGIN}" \
        --cpu-bin "${CPU_BIN}" \
        --output "${I7_MODELS}/${fam}/alu_${fam}_graph3d.lancius" \
        --n-samples ${N_SAMPLES} \
        --epochs ${EPOCHS} \
        --blend-alpha ${BLEND_ALPHA} \
        --use-traverse \
        --max-steps ${MAX_STEPS} \
        --h1 4096 --h2 2560 \
        --batch ${BATCH} \
        --lr ${LR} \
        --seed ${SEED} \
        > "${I7_MODELS}/${fam}/train_graph3d_${fam}.log" 2>&1 &

    TRAIN_PID=$!
    echo "Started ${fam} training (PID: ${TRAIN_PID})"

    # Wait for this family to complete
    while ps -p ${TRAIN_PID} > /dev/null 2>&1; do
        sleep 30
        echo "  ${fam} training in progress..."
    done

    echo "${fam} training complete!"
    echo ""

    # Check if model was created
    if [ -f "${I7_MODELS}/${fam}/alu_${fam}_graph3d.lancius" ]; then
        echo "  Model: $(ls -lh ${I7_MODELS}/${fam}/alu_${fam}_graph3d.lancius | awk '{print $5}')"
        build/bin/lancius info "${I7_MODELS}/${fam}/alu_${fam}_graph3d.lancius" 2>/dev/null | head -5
    else
        echo "  ERROR: Model file not found!"
        tail -20 "${I7_MODELS}/${fam}/train_graph3d_${fam}.log"
        exit 1
    fi
done

echo ""
echo "=============================================="
echo "ALL FAMILIES TRAINED SUCCESSFULLY"
echo "=============================================="
echo ""
echo "Trained models:"
for fam in ${FAMILIES}; do
    model="${I7_MODELS}/${fam}/alu_${fam}_graph3d.lancius"
    if [ -f "${model}" ]; then
        echo "  ${fam}: $(ls -lh ${model} | awk '{print $5}')"
    else
        echo "  ${fam}: MISSING!"
    fi
done