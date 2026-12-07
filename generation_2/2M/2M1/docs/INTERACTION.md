# 2M1 Interaction Design: Qwen2.5-3B Teacher ↔ Lancius ALU Verifiers

**Status:** Phase 1 design record. Subject to change in phase 2.

## Core idea

The teacher (Qwen2.5-3B) is a generalist text model that can reason but cannot
reliably verify its own math. The Lancius I7 clones are narrow verifiers that
cannot speak text but can score a mathematical claim as a 5-level verdict.
2M1 wires them together: **teacher proposes, verifiers dispose, teacher revises.**

## Data contract

### Lancius input (65-dim, f64)

Only 8 coordinates are nonzero; every other coordinate is exactly 0.

| Coord | Meaning |
|---|---|
| 50 | structural validity |
| 53 | final-step validity |
| 55 | undecidability |
| 57 | any wrong step present |
| 58 | family ID (0=algebra, 1=calculus, 2=combinatorics, 3=geometry, 4=linear_algebra, 5=logic, 6=number_theory, 7=probability) |
| 59 | overall row |
| 60 | final-step row |
| 61 | local-step validity |

The bridge normalizes with the I7 mu/sd (z-score, clamped to [-8, 8]) and
writes the 65 f64 values as a raw binary file for
`lancius run --input f.bin --mode static`.

### Lancius output (5-level verdict)

The model emits a 5-class softmax over logits; the continuous verdict is:

```
verdict = dot(softmax(logits), [-1, -0.5, 0, 0.5, 1])   # in (-1, 1)
```

- verdict ≈ +1  → fully valid
- verdict ≈  0  → neutral / uncertain
- verdict ≈ -1  → invalid
- verdict = -2  → fault / non-logic error

### CLI invocation

```
lancius run <family>_clone<N>.lancius --input f.bin --mode static --show 5
```

## Interaction loop (per problem)

```
1. Problem text ───▶ Qwen (teacher)
2. Qwen writes candidate solution + reasoning (text)
3. Bridge extracts features → 65-dim vector → f.bin
4. Router picks family; all 8 clones of that family run f.bin
5. Each clone returns a verdict; ensemble = median verdict
6. Bridge appends verdict to Qwen context:
      "Verifier (algebra, ensemble median = +0.3) reports your step 3 is
       partially valid but not fully sound. Revise."
7. Qwen revises candidate; return to step 3
8. Stop when verdict ≥ +0.8 (sound) or max 5 iterations
```

## Ensemble voting (why 8 clones)

A single Lancius clone is a point estimate of validity. Running the same
65-dim input through all 8 clones of a family and taking the **median**
verdict reduces variance and surfaces disagreements:

- All 8 agree → high-confidence verdict, pass to teacher.
- Clones split → low-confidence; flag for teacher review, try a neighboring
  family or request more reasoning from Qwen.

## Router

Maps a problem's domain to a family, then to that family's 8 clones:

| Domain keywords | Family | Model glob |
|---|---|---|
| solve, equation, simplify | algebra | `algebra_*.lancius` |
| derivative, integral, limit | calculus | `calculus_*.lancius` |
| count, permute, combine | combinatorics | `combinatorics_*.lancius` |
| shape, area, volume, angle | geometry | `geometry_*.lancius` |
| matrix, vector, linear system | linear_algebra | `linear_algebra_*.lancius` |
| proof, iff, contradiction | logic | `logic_*.lancius` |
| prime, gcd, mod, divisibility | number_theory | `number_theory_*.lancius` |
| chance, distribution, expectation | probability | `probability_*.lancius` |

If the router is uncertain, it runs the input through all 8 families
(64 clones) and takes the family with the highest |verdict|.

## Bridge responsibilities (`bridge.py`)

- Load Qwen2.5-3B (torch, CPU) from `generation_2/2M/2M1/teacher/`
- `encode(problem, candidate, family) -> 65-dim f64 vector` (I7 sparse schema + mu/sd)
- `run_verifier(model_path, f.bin) -> verdict` (subprocess `lancius run`)
- `ensemble(family, f.bin) -> median verdict across 8 clones`
- `verify_loop(problem, max_iters=5) -> (final_answer, trace)` — the outer loop
- Prompt templates that inject verdicts back into Qwen

## What is NOT in scope (phase 1)

- No fine-tuning of Qwen or the Lancius verifiers.
- No gradients flowing from Lancius back to Qwen (verifiers are black-box
  scorers, not differentiable layers).
- No language generation from Lancius (it only scores).
- No GPU; everything runs CPU.

## Files

- `bridge.py` — torch loader + encoder + subprocess runner + verify loop
- `router.py` — domain → family + clone selection + ensemble median
- `README.md` — this project's model card
- `models/*` — 64 cloned Lancius verifiers (gitignored)
- `teacher/*` — Qwen2.5-3B weights (gitignored)