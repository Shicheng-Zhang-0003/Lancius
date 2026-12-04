# 2M3 — Asymmetric FDE Cycle: Qwen Preliminary + ALU Gate

**2M3 introduces the Asymmetric FDE (AFDE) cycle**: instead of running the full
2M2 FDE cycle for every problem, Qwen first produces a preliminary answer with
a self-reported confidence score. The ALUs run exactly one small verification
pass. The full 2M2 FDE cycle (plan + verify + revise) only fires when Qwen is
uncertain or the ALU disagrees.

## The AFDE Cycle

```
┌─────────────────────────────────────────────────────────────────┐
│ 1. FETCH: Qwen preliminary solve                                │
│    → answer + self-reported confidence (0.0–1.0)                │
└──────────────────┬──────────────────────────────────────────────┘
                   ▼
┌─────────────────────────────────────────────────────────────────┐
│ 2. EXECUTE: one small ALU pass                                  │
│    → 1 family × 8 clones, median verdict                        │
└──────────────────┬──────────────────────────────────────────────┘
                   ▼
┌─────────────────────────────────────────────────────────────────┐
│ 3. DECODE: asymmetric decision gate                             │
│                                                                 │
│    Qwen conf ≥ θ  AND  ALU verdict ≥ +0.8   → ACCEPT (fast)    │
│    Qwen conf < θ                              → FULL 2M2 FDE    │
│    Qwen conf ≥ θ  AND  ALU verdict < +0.8   → FULL 2M2 FDE    │
│                                                                 │
│    θ = confidence threshold (default 0.7)                       │
└──────────────────┬──────────────────────────────────────────────┘
                   ▼
┌─────────────────────────────────────────────────────────────────┐
│ 4. WRITEBACK: accepted answer or revised answer                 │
└─────────────────────────────────────────────────────────────────┘
```

## Key Properties

| Property | Value |
|----------|-------|
| Qwen runs | Every problem (it's the teacher/CU) |
| ALUs run | Exactly once per problem (one small pass, 8 clones) |
| 2M2 FDE cycle | Only when uncertain or ALU disagrees |
| Fast path savings | Skips full 2M2 FDE (~7–40s → ~7s) |
| ALU verdict scale | `[-1, 1]` softmax dot product (unchanged) |

## Build

Build 2M2 first (2M3 reuses its CPU binary and models):

```bash
make -j"$(nproc)"          # from repository root
make -C generation_2/2M2   # builds bin/cpu
```

## Run

All commands from the repository root:

```bash
# Built-in calibrated demo set
python3 generation_2/2M3/solve.py

# Single problem
python3 generation_2/2M3/solve.py --problem "Solve for x: 2x + 3 = 7"

# Adjust confidence threshold
python3 generation_2/2M3/solve.py --threshold 0.8

# Single pass, no revision (even on ALU disagreement)
python3 generation_2/2M3/solve.py --problem "2x + 3 = 7" --no-revise

# List supported verifier algorithms
python3 generation_2/2M3/solve.py --list-algos
```

## Measured Results (float32, threshold 0.7)

| Problem | Qwen answer | Conf | ALU verdict | Path | Time |
|---------|-------------|------|-------------|------|------|
| `2x + 3 = 7` | `x = 2` | 1.00 | +1.000 | FAST | ~7 s |
| `x^2 - 5x + 6 = 0` | `x = 2, 3` | 1.00 | +1.000 | FAST | ~8 s |
| derivative of `x^3` | `3x^2` | 1.00 | +1.000 | FAST | ~7 s |
| `gcd(48, 18)` | `gcd(48, 18) = 6` | n/a | +1.000 | FDE | ~16 s |
| `det([[1,2],[3,4]])` | `-2` | 1.00 | +1.000 | FAST | ~21 s |
| `2^4 mod 7` | `2` | 1.00 | +1.000 | FAST | ~11 s |

Path breakdown: **5 fast-path, 1 full-FDE** out of 6 problems.

The one FDE trigger was `gcd(48, 18)` where Qwen didn't output a confidence score
(`conf=n/a`), which is treated as uncertain → full 2M2 FDE cycle.

## ALU Disagreement Catch

When Qwen is confident but wrong, the ALU gate catches it:

```
Qwen: "x = 5"  Confidence: 0.95
ALU gate: algebra verdict=-0.000
Gate: conf=0.95 ≥ 0.7 BUT verdict=-0.000 < +0.8 → TRIGGER 2M2 FDE
```

## Relationship to 2M2

- **2M2**: Runs Qwen + full FDE cycle for every problem. ALUs used per-iteration.
- **2M3**: Qwen runs once, ALUs run once per problem. Full 2M2 FDE only fires
  when Qwen is uncertain or ALU disagrees. Asymmetric — the cost scales with
  problem difficulty, not uniformly.

## Files

```
generation_2/2M3/
├── solve.py     # Asymmetric FDE solve loop (Python bridge)
└── README.md    # This document
```

Reuses 2M2 infrastructure:
- `generation_2/2M2/bin/cpu` — C CPU binary
- `generation_2/2M1/feature_extractor.py` — I7 feature extraction
- `generation_2/2M2/scripts/qwen_cu.py` — Qwen planner
- `generation_2/2M1/models/` — 64 Lancius verifiers
- `generation_2/2M1/teacher/` — Qwen2.5-3B
