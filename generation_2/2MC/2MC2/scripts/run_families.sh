#!/usr/bin/env bash
# Sequential 2MC2 family queue.
#
# Waits for any running trainer, then trains the requested families (or
# every prepared corpus_family_* directory) one at a time.  Run it from
# anywhere: the repository root is resolved with git, not with "../..".
#
# Usage:
#   scripts/run_families.sh                 # the four large evaluable families
#   scripts/run_families.sh algebra calculus
#   scripts/run_families.sh geometry        # thin family: name it explicitly
#   DRY_RUN=1 scripts/run_families.sh       # print commands, train nothing
#   EPOCHS=20 H1=4096 H2=7168 scripts/run_families.sh algebra
set -u

ROOT=$(git rev-parse --show-toplevel) || {
    echo "run_families: not inside a git repository" >&2
    exit 1
}
cd "$ROOT" || exit 1

BIN=build/bin/train_create
OUT=generation_2/2MC/2MC2
H1=${H1:-4096}
H2=${H2:-7168}
EPOCHS=${EPOCHS:-20}
BATCH=${BATCH:-256}
LR=${LR:-0.02}
SEED=${SEED:-20261217}
DRY_RUN=${DRY_RUN:-0}

if [ ! -x "$BIN" ]; then
    echo "run_families: missing executable $BIN (build it first)" >&2
    exit 1
fi

if [ "$#" -gt 0 ]; then
    families=("$@")
else
    # P2 scope: the four large families with usable held-out test rows.
    # geometry is deliberately excluded from the default (thin: 1 test algo)
    # and must be requested by name.
    families=()
    for name in algebra calculus linear_algebra number_theory; do
        matches=("$OUT"/corpus_family_*_"$name")
        if [ -d "${matches[0]}" ]; then
            families+=("$name")
        fi
    done
    if [ "${#families[@]}" -eq 0 ]; then
        echo "run_families: no prepared corpus_family_* directories under $OUT;" >&2
        echo "  run scripts/prepare_family_pred_corpus_2mc2.py --all first" >&2
        exit 1
    fi
fi

for name in "${families[@]}"; do
    # Accept both "algebra" and "0_algebra"; resolve to a corpus directory.
    if [ -d "$OUT/corpus_family_$name" ]; then
        corpus="$OUT/corpus_family_$name"
    else
        matches=("$OUT"/corpus_family_*_"$name")
        if [ ! -d "${matches[0]}" ]; then
            echo "run_families: no prepared corpus for '$name'" >&2
            exit 1
        fi
        corpus="${matches[0]}"
    fi
    suffix=$(basename "$corpus")
    suffix=${suffix#corpus_family_}
    suffix=${suffix#*_}
    save_dir="$OUT/models_$suffix"

    echo "[queue] waiting for any train_create to finish before $suffix" >&2
    while command -v pgrep >/dev/null 2>&1 && pgrep -x train_create >/dev/null 2>&1; do
        sleep 60
    done

    cmd=("$BIN" "$corpus" "$H1" "$H2" "$EPOCHS" "$BATCH"
         --mask-inputs "53,57,61" --seed "$SEED" --lr "$LR"
         --save-dir "$save_dir"
         --export-lancius "$OUT/models/create_2mc2_$suffix.lancius"
         --lancius-rows 128 --verify-lancius)
    echo "[queue] starting $suffix at $(date): ${cmd[*]}" >&2
    if [ "$DRY_RUN" = "1" ]; then
        continue
    fi
    "${cmd[@]}" >> "$OUT/training_$suffix.log" 2>&1
    rc=$?
    echo "[queue] $suffix done rc=$rc at $(date)" >&2
    if [ "$rc" -ne 0 ]; then
        exit "$rc"
    fi
done
echo "[queue] all requested families done" >&2
