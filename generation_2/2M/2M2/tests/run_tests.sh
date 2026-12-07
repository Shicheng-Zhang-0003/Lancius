#!/usr/bin/env bash
# 2M2 CPU test suite.
# Run from anywhere; the script locates the repo root itself.

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
M2="$(dirname "$HERE")"
ROOT="$(cd "$M2/../.." && pwd)"
CPU="$M2/bin/cpu"
PROGS="$M2/programs"

PASS=0
FAIL=0

SOCK=""
SRV_PID=""
cleanup_server() {
    if [ -n "$SRV_PID" ]; then
        kill "$SRV_PID" 2>/dev/null || true
        wait "$SRV_PID" 2>/dev/null || true
    fi
    [ -n "$SOCK" ] && rm -f "$SOCK"
}
trap cleanup_server EXIT

check() {
    local name="$1"; shift
    if "$@" >/dev/null 2>&1; then
        echo "PASS  $name"
        PASS=$((PASS + 1))
    else
        echo "FAIL  $name"
        FAIL=$((FAIL + 1))
    fi
}

contains() {
    local output="$1" pattern="$2"
    grep -q -- "$pattern" <<<"$output"
}

cd "$ROOT" || exit 1

echo "== Building 2M2 =="
make -C "$M2" >/dev/null || { echo "FAIL  build"; exit 1; }
echo "PASS  build"

echo
echo "== Tests =="

out="$("$CPU" --program 0 --max-cycles 50 2>&1)"
check "built-in program halts" contains "$out" "Halted=1"
check "built-in program executed an ALU" contains "$out" "ALU executions:       1"

out="$("$CPU" --asm-file "$PROGS/test_program.asm" --max-cycles 50 2>&1)"
check "label assembler + branch (test_program.asm)" contains "$out" "Halted=1"

out="$("$CPU" --asm-file "$PROGS/math_verify.asm" --max-cycles 50 2>&1)"
check "multi-family fallback reaches calculus" contains "$out" "calculus: calls=1"
check "fallback changes flags to P" contains "$out" "flags=0x0c"

out="$("$CPU" --asm-file "$PROGS/multi_family_chain.asm" --max-cycles 50 2>&1)"
check "4-family chain halts" contains "$out" "Halted=1"
check "4-family chain executes at least 2 ALUs" grep -qE "ALU executions:       [2-9]" <<<"$out"

out="$("$CPU" --asm-file "$PROGS/ensemble.asm" --max-cycles 10 2>&1)"
check "VERIFYALL runs all 8 clones" contains "$out" "algebra: calls=8"
check "VERIFYALL counts 8 ALU executions" contains "$out" "ALU executions:       8"

out="$("$CPU" --program 0 --max-cycles 50 2>&1)"
sr_verdict="$(grep -o 'verdict=[^ ]*' <<<"$out" | head -1)"
out="$("$CPU" --program 0 --max-cycles 50 --full-batch 2>&1)"
fb_verdict="$(grep -o 'verdict=[^ ]*' <<<"$out" | head -1)"
check "single-row matches full-batch verdict" test -n "$sr_verdict" -a "$sr_verdict" = "$fb_verdict"

out="$("$CPU" --program 0 --max-cycles 50 --alu-cli 2>&1)"
check "alu-cli subprocess path halts" contains "$out" "Halted=1"
check "alu-cli subprocess path executes an ALU" contains "$out" "ALU executions:       1"

out="$("$CPU" --load-qwen --problem "Solve for x: 2x + 3 = 7" \
        --qwen-cmd "python3 $M2/scripts/qwen_cu.py --dry-run" \
        --max-cycles 20 2>&1)"
check "Qwen planner emits a plan" contains "$out" "Qwen CU plan"
check "planner chooses algebra first" contains "$out" "VERIFY R0, algebra"
check "planner plan halts" contains "$out" "Halted=1"

out="$("$CPU" --load-qwen --problem "Solve for x: 2x + 3 = 7" \
        --qwen-cmd "python3 $M2/scripts/qwen_cu.py --dry-run" \
        --ensemble --max-cycles 20 2>&1)"
check "planner ensemble mode uses VERIFYALL" contains "$out" "VERIFYALL R0, algebra"

# Resident planner: exercise the Unix-socket protocol with a dry-run server.
SOCK="/tmp/2m2_qwen_test_$$.sock"
rm -f "$SOCK"
python3 "$M2/scripts/qwen_cu.py" --serve --socket "$SOCK" --dry-run \
    >/dev/null 2>&1 &
SRV_PID=$!
for _ in $(seq 1 100); do [ -S "$SOCK" ] && break; sleep 0.05; done

out="$("$CPU" --load-qwen --problem "Solve for x: 2x + 3 = 7" \
        --qwen-socket "$SOCK" --max-cycles 20 2>&1)"
check "planner socket emits a plan" contains "$out" "Qwen CU plan"
check "planner socket plan halts" contains "$out" "Halted=1"

cleanup_server
SRV_PID=""

echo
echo "== $PASS passed, $FAIL failed =="
[ "$FAIL" -eq 0 ]
