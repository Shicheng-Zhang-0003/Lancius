# Generation 2 — Model 2M1

**Status:** Phase 1 — scaffolding only. The v13 series is dedicated to Lancius
Generation 2 Models; 2M1 is the first model in that series.

## What 2M1 is

2M1 is a **verifier-augmented teacher** system, not a standalone Lancius model.
It pairs:

| Component | Role | Source |
|---|---|---|
| **Teacher** | Qwen2.5-3B (3B params, downloaded, fp16) | `generation_2/2M/2M1/teacher/` |
| **Verifiers** | 64× cloned Lancius I7 ALU models (8 families × 8 clones) | `generation_2/2M/2M1/models/` |

The teacher reasons in natural language; the Lancius verifiers score
mathematical claims as 5-level verdicts. The teacher proposes, the verifiers
check, and the teacher revises — a verify-then-refine loop.

## Directory layout

```
generation_2/2M/2M1/
├── README.md            # this file
├── docs/
│   └── INTERACTION.md   # Qwen ↔ Lancius interaction design
├── bridge.py            # Qwen2.5-3B → Lancius verifier bridge (skeleton)
├── router.py            # problem domain → family clone selection (skeleton)
├── models/              # 64× cloned I7 .lancius verifiers (gitignored, 5.2G)
└── teacher/             # Qwen2.5-3B weights (gitignored, 5.8G)
```

## Verifier inventory

Each of the 8 I7 families (algebra, calculus, combinatorics, geometry,
linear_algebra, logic, number_theory, probability) was cloned 8×:

```
generation_2/2M/2M1/models/<family>_clone<N>.lancius   # N = 1..8
```

All 64 clones validated as Lancius v2 models (`lancius info` reports
magic=0x32434E41, version=2, 15 nodes, CRC OK).

Each verifier is a 65→4096→2560→5 tanh network (10.77M params) that takes a
65-dim sparse feature vector (nonzero semantic coords 50, 53, 55, 57, 58,
59, 60, 61) and emits a 5-level veracity verdict:

```
LEVELS = [-1.0, -0.5, 0.0, 0.5, 1.0]
verdict = dot(softmax(logits), LEVELS)   # in (-1, 1); -2 = fault
```

## Teacher inventory

`generation_2/2M/2M1/teacher/` holds Qwen2.5-3B (3B parameters, fp16),
downloaded from Hugging Face (`Qwen/Qwen2.5-3B`, not gated). All files
verified complete: 434/434 tensors, 6,171,877,376 bytes, 0 missing.

## How it works (phase 1 design)

See `docs/INTERACTION.md`. In summary:

1. Teacher (Qwen) receives a math problem in text.
2. Teacher writes a candidate solution/reasoning.
3. Bridge encodes problem + candidate into a 65-dim Lancius feature vector.
4. Router selects the right family clone(s); all 8 clones of a family run for
   ensemble voting (majority/median verdict).
5. `lancius run <clone>.lancius --input f.bin --mode static` emits the verdict.
6. Bridge parses the verdict and injects it back into Qwen's context.
7. Qwen revises; loop until verdict converges or max iterations.

## Git hygiene

`models/` (cloned Lancius verifiers) and `teacher/` (downloaded Qwen weights)
are **gitignored** — they are reproducible/downloaded artifacts, not
repository content. Only `README.md`, `docs/`, `bridge.py`, and `router.py`
are tracked.

## Next steps (phase 2+)

- Implement `bridge.py` end-to-end (torch load → encode → subprocess run → decode → re-prompt)
- Implement `router.py` (domain → family mapping + ensemble voting)
- Add a small eval harness that drives 2M1 through a set of problems
- Record verdict→revision trace for the v13R1 gate