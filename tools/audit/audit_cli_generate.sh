#!/usr/bin/env bash
# CLI contract gate for `lancius generate`.
#
# The C audit (audit_creation_ops) proves the decode session and sampler.
# train_generate proves sparse-CE training + KV-cache parity. This script
# proves the user-facing verb is wired to them:
#
#   - a 1-token decode graph exported by the audit fixture is accepted
#   - greedy generation is deterministic and returns the expected ids
#   - --bos is used when no prompt is given
#   - temperature/top-k/top-p are accepted and deterministic per seed
#   - prompt/position/flag/model errors fail loud (nonzero exit)
#
# The fixture has no ATTENTION nodes on purpose: it isolates CLI plumbing.
# Cache-bound decode is covered by train_generate and audit_creation_ops.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
BIN=build/bin
OUT=temp/audit/cli_generate
CLI="$BIN/lancius"
AUDIT="$BIN/audit_creation_ops"
checks=0
fails=0

pass() { checks=$((checks + 1)); }
fail() {
    checks=$((checks + 1))
    fails=$((fails + 1))
    echo "  FAIL: $*" >&2
}

[ -x "$CLI" ] || { echo "CLI GENERATE AUDIT: FAIL: missing $CLI (run make)" >&2; exit 1; }
[ -x "$AUDIT" ] || { echo "CLI GENERATE AUDIT: FAIL: missing $AUDIT (run make)" >&2; exit 1; }
mkdir -p "$OUT" || exit 1
MODEL="$OUT/fixture.lancius"

if "$AUDIT" --write-decode-fixture "$MODEL"; then pass; else fail "fixture export failed"; fi

# Greedy echo: the model maps token -> argmax token, so the prompt's last id
# repeats. Generation feeds prompt tokens 1..n and samples from the last one.
out=$("$CLI" generate "$MODEL" --prompt 1,3 --tokens 4 2>&1)
if [ $? -eq 0 ]; then pass; else fail "greedy generation exited nonzero: $out"; fi
echo "$out" | grep -qx 'generated: 3 3 3 3' && pass || fail "greedy generated ids: $(echo "$out" | grep '^generated:')"
echo "$out" | grep -qx 'output: 1 3 3 3 3 3' && pass || fail "greedy full output"
echo "$out" | grep -q 'vocab=4 max_seq=8 layers=0' && pass || fail "model introspection line"

# No prompt: one BOS token seeds the sequence.
out=$("$CLI" generate "$MODEL" --bos 2 --tokens 3 2>&1)
if [ $? -eq 0 ]; then pass; else fail "bos generation exited nonzero: $out"; fi
echo "$out" | grep -qx 'generated: 2 2 2' && pass || fail "bos generated ids"

# Sampled decode is deterministic for a fixed seed.
a=$("$CLI" generate "$MODEL" --prompt 1 --tokens 6 --temp 0.9 --top-k 3 --top-p 0.95 --seed 99 2>&1)
ra=$?
b=$("$CLI" generate "$MODEL" --prompt 1 --tokens 6 --temp 0.9 --top-k 3 --top-p 0.95 --seed 99 2>&1)
rb=$?
[ $ra -eq 0 ] && [ $rb -eq 0 ] && pass || fail "sampled generation exited nonzero"
[ "$a" = "$b" ] && pass || fail "same seed produced different output"
echo "$a" | grep -q '^generated: ' && pass || fail "sampled output line missing"

# Error contract: each must exit nonzero.
expect_fail() {
    local what="$1"
    shift
    if "$@" >/dev/null 2>&1; then fail "$what was accepted"; else pass; fi
}
expect_fail "out-of-vocabulary prompt" "$CLI" generate "$MODEL" --prompt 4 --tokens 1
expect_fail "malformed prompt" "$CLI" generate "$MODEL" --prompt 1,x --tokens 1
expect_fail "negative prompt" "$CLI" generate "$MODEL" --prompt -1 --tokens 1
expect_fail "position overflow" "$CLI" generate "$MODEL" --prompt 1,2,3 --tokens 7
expect_fail "unknown option" "$CLI" generate "$MODEL" --prompt 1 --nope 2
expect_fail "invalid top-p" "$CLI" generate "$MODEL" --prompt 1 --top-p 0
expect_fail "missing model" "$CLI" generate "$OUT/absent.lancius" --prompt 1
expect_fail "non-decode model" "$CLI" generate "$ROOT/test_model.lancius" --prompt 1

# Text I/O: a vocab file (a, b, ab, c) and the byte-level mode.
printf 'a\nb\nab\nc\n' > "$OUT/vocab.txt"
out=$("$CLI" generate "$MODEL" --vocab "$OUT/vocab.txt" --prompt-text ab --tokens 3 2>&1)
if [ $? -eq 0 ]; then pass; else fail "vocab generation exited nonzero: $out"; fi
echo "$out" | grep -qx 'generated: 2 2 2' && pass || fail "vocab prompt-text ids"
echo "$out" | grep -qx 'text: abababab' && pass || fail "vocab text output: $(echo "$out" | grep '^text:')"

BYTEMODEL="$OUT/byte_fixture.lancius"
if "$AUDIT" --write-byte-fixture "$BYTEMODEL"; then pass; else fail "byte fixture export failed"; fi
out=$("$CLI" generate "$BYTEMODEL" --bytes --prompt-text hi --tokens 4 2>&1)
if [ $? -eq 0 ]; then pass; else fail "byte generation exited nonzero: $out"; fi
echo "$out" | grep -qx 'generated: 105 105 105 105' && pass || fail "byte generated ids"
echo "$out" | grep -qx 'text: hiiiii' && pass || fail "byte text output"

printf 'a\na\n' > "$OUT/dup_vocab.txt"
expect_fail "duplicate vocab" "$CLI" generate "$MODEL" --vocab "$OUT/dup_vocab.txt" --prompt 1
expect_fail "vocab + bytes" "$CLI" generate "$MODEL" --vocab "$OUT/vocab.txt" --bytes --prompt 1
expect_fail "prompt-text without tokenizer" "$CLI" generate "$MODEL" --prompt-text ab
expect_fail "prompt and prompt-text" "$CLI" generate "$MODEL" --vocab "$OUT/vocab.txt" --prompt 1 --prompt-text ab

if "$CLI" generate --help >/dev/null 2>&1; then pass; else fail "--help exited nonzero"; fi
if "$CLI" help generate | grep -q '^usage: lancius generate'; then pass; else fail "help generate"; fi

echo "CLI GENERATE AUDIT: $checks checks, $fails failures"
[ $fails -eq 0 ]
