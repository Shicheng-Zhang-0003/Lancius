# 2M6 — the 2M3 group on 2M5 dual models with 2M4 graph3d translation

2M6 reassembles the pieces by their native generations:

| Layer | Source | What it does here |
|---|---|---|
| CU group | 2M3 | Conversational Qwen CU; `[VERIFY <family> <answer>]` tags intercepted mid-turn, verdicts fed back, revise rounds; multi-candidate generative mode |
| Dual models | 2M5 | Judgement clones (~10M/family, in-process bridge) + creation models (~20M/family, inpainting) — ~30M per family slot |
| Graph translation | 2M4 | `plugin/graph3d.so`: feature ↔ (x,y,z) encode/decode, multigrid+expander+heat-walk traversal sampling VERIFYALL through the 2M2 CPU |

## What is real here that was not in 2M3

- **`graph3d_guided_revision` is implemented.** In 2M3 it was a stub
  returning `(None, None)` ("Not yet implemented in C bridge"). Here:
  on an invalid verdict, traversal searches the coordinate graph from
  the candidate's encoding, decodes the best coordinate, and judges
  the created pattern — the hint fed to the CU is pattern-level only
  (no answer leak). Verified: gcd(48,18)=12 → traversal finds the +1
  region, judge(created pattern) = +1.000, oracle label 4.
- **The multi-candidate path no longer crashes.** 2M3 referenced an
  undefined `family_name` there (NameError on use); fixed and regression-tested.
- **Verification is in-process** (~60 ms ensemble vs ~2 s CPU subprocess);
  the CPU subprocess path survives only inside graph3d sampling, which
  is the 2M4 translation mechanism itself.
- **Exact oracle labeling is in C** (`lancius_oracle_label` in
  `create_bridge.c`, same predicate logic as `verifier5`), with the
  Python implementation kept only as a fallback.

## Layout

```
generation_2/2M6/
├── solve.py                 # CU chat + tag flow + guided revision (Ollama HTTP: hard Python requirement)
├── plugin/
│   ├── alu_verify_inprocess.c/.so   # judgement bridge (2M5/2M4)
│   ├── create_bridge.c/.so          # creation bridge + C oracle (2M5)
│   └── graph3d.c/.h/.so             # 2M4 translation (+2M5 multigrid traversal)
├── scripts/
│   ├── prepare_2m6.sh       # build plugins, link 2M5 models, copy conformal.json
│   └── stress_2m6.py        # dual + graph + CU-flow tests (19 checks)
├── conformal.json           # copied from 2M5 (sound thresholds)
├── models/                  # symlinks to 2M5 dual models (gitignored)
└── README.md
```

## Run / validate

```bash
./generation_2/2M6/scripts/prepare_2m6.sh
python3 generation_2/2M6/solve.py --chat
python3 generation_2/2M6/solve.py --problem "What is the gcd of 48 and 18?" --generate
python3 generation_2/2M6/scripts/stress_2m6.py    # 19/19 PASS
```

Chat commands: `/help`, `/quit`, `/threshold`, `/verify <fam> <ans>`,
`/create <fam> <ans>`. The CU may also emit `[VERIFY <family> <answer>]`
tags mid-conversation; invalid verdicts trigger creation-consistency
reporting and, when available, graph3d guided-revision hints.

## Honest limits

- Guided revision searches *pattern space* (predicate vectors), not answer
  space: it can point at a valid derivation structure but cannot invent
  the corrected numeric answer — the CU still has to produce it.
- Creation consistency remains advisory (prior-driven in the sparse
  schema, as measured in 2M5); the judge + exact feature contract decide.
- Graph traversal sampling goes through the CPU subprocess per sample
  (~1–2 s each); it is a deliberate, bounded search (early exit at +1),
  not a hot path.
- Judgement clones remain aliases (2M4 convention); see 2M5 README.
