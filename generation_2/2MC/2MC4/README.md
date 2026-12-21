# 2MC4 - FDE integration of creation models

Status: **P0+P1 landed (2026-12-21)**. This phase wires 2MC creation into the
2M8-lineage forced-FDE solver. Creation proposes and ranks; the exact
checker and the frozen judge ensemble accept. No training is started in
this phase without a separate go-ahead.

## Goal

Make checker-accepted constructions available inside a verify-revise loop:
the model drafts a construction, the exact checker (and the judge contract)
decides, and the revision prompt carries the checker's residual, never a
model's own verdict.

## Non-goals / standing rules

- Creation never accepts. Acceptance is the exact checker (or the frozen
  judge) only; false accepts must be structurally impossible.
- Any decoder that injects prompt parameters is declared, and its results
  are reported separately from pure-model proposals (2MC2/2MC3 contract).
- No model-generated label enters acceptance.
- No training in 2MC4 P0-P2; a training decision needs explicit approval.

## Integration points (2M8 lineage)

`generation_2/2M/2M8/solve.py`:

- `CreateBridge` (`plugin/create_bridge.so`, ctypes): the creation model
  hook. 2MC4 will wrap the 2MC pooled predicate model and the program policy
  behind the same `lancius_create_init/run/cleanup` interface.
- `_verify` / `AluEnsemble`: produces the exact verdict and creation
  consistency label used by `fde_turn`.
- `fde_turn` EXECUTE/DECODE/WRITEBACK: the revise prompt should carry
  `created_oracle`, the checker residual and the per-algo weak spots, never
  a claimed acceptance.

## P0 contract (this milestone)

`scripts/creation_roundtrip.py` is a solver-free harness for the loop
contract on the audited 2MC3 wild tasks:

1. PROPOSE: a frozen proposer emits candidates (no training, no acceptance).
2. VERIFY: the exact checker labels each candidate.
3. DECODE: accept iff the checker accepts; otherwise keep the draft with
   the smallest exact residual.
4. REVISE: subtract the exact residual from the constant terms (clamped to
   the declared rational form) and re-check; repeat for a fixed round cap.
5. RECORD: acceptance per round, checker calls, distinct accepted
   witnesses, wall time and zero false accepts.

The revision operator is declared symbolic (it uses checker residuals). The
neural proposal's contribution is `round0_accept`; the loop's contribution
is `final_accept`. Both are reported separately.

## Gates

| Gate | Target |
|---|---|
| False accepts | 0 (checker gates every acceptance) |
| Round-trip coverage | final acceptance >= pooled predicate baseline on the same tasks |
| Revision efficiency | mean rounds and checker calls recorded; revision must not reduce acceptance |
| Masked/export invariance | exact, inherited from 2MC2/2MC3 |
| Live replay | the 2026-12-06 transcript battery passes with 0 false accepts (P3) |

## Milestones

- **P0** round-trip harness + metrics on wild tasks (this landing).
- **P1** `create_bridge` variant wrapping the 2MC pooled predicate model;
  parity with the existing 2M8 bridge on the same inputs (done: 44/44
  checks in `scripts/check_create_bridge_2mc.py`; both bridges run, the
  2MC bridge leaves non-masked coords bit-identical, its three predicates
  match the Python evaluator to <=1.5e-15, and it is deterministic and
  family-invariant).
- **P2** solver integration behind a flag; creation advisory in the
  revision prompt only (verified at wrapper level: no solver code change is
  needed because 2M8 already exposes `--create-plugin` and `--models-dir`.
  Point them at `plugin/create_bridge_2mc.so` and `2MC4/models/`; the 2MC
  bridge is ctypes-API compatible, `CreateBridge.create` preserves every
  non-masked coordinate and `consistency` returns its MSE/label. A live
  run still needs Ollama, so the live battery remains P3.)
- **P3** live replay of the 2026-12-06 battery; record accepted / invalid /
  unverifiable per case.
- **P4** promotion decision (still advisory unless the gates say otherwise).

## Layout

```
generation_2/2MC/2MC4/
  README.md                  # this contract
  scripts/
    creation_roundtrip.py    # P0 propose-verify-revise harness
    check_create_bridge_2mc.py # P1 bridge interface + model parity
  plugin/
    create_bridge_2mc.c      # P1 pooled creation bridge (same ctypes API)
  models/                    # gitignored exports
  training_*/                # gitignored (none yet)
```

Artifacts are gitignored; only scripts and docs are tracked.
