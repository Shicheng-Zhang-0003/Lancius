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
generation_2/2M/2M6/
├── solve.py                 # CU chat + tag flow + guided revision (Ollama HTTP: hard Python requirement)
├── plugin/
│   ├── alu_verify_inprocess.c/.so   # judgement bridge (2M5/2M4)
│   ├── create_bridge.c/.so          # creation bridge + C oracle (2M5)
│   └── graph3d.c/.h/.so             # 2M4 translation (+2M5 multigrid traversal)
├── scripts/
│   ├── prepare_2m6.sh       # build plugins, link 2M5 models, copy conformal.json
│   ├── stress_2m6.py        # dual + graph + CU-flow + store tests (22 checks)
│   └── stress_creation_2m6.py  # raw creation on unseen problems, live CU (measurement)
├── conformal.json           # copied from 2M5 (sound thresholds)
├── models/                  # symlinks to 2M5 dual models (gitignored)
└── README.md
```

## Run / validate

```bash
./generation_2/2M/2M6/scripts/prepare_2m6.sh
python3 generation_2/2M/2M6/solve.py --chat
python3 generation_2/2M/2M6/solve.py --problem "What is the gcd of 48 and 18?" --generate
python3 generation_2/2M/2M6/scripts/stress_2m6.py    # 22/22 PASS
python3 generation_2/2M/2M6/scripts/stress_creation_2m6.py   # raw creation, ~20 min live
```

## Raw creation stress (2026-12-06)

`stress_creation_2m6.py` feeds fresh-parameter problems (not in
KNOWN_PROBLEMS) to the live CU and scores the created final answers
against independently computed ground truth, in both modes:

- **Soundness: 0 false accepts / 36 runs; 0 false rejects on verifiable
  rows.** The judge saturated +1.000 on correct finals and −0.500 on
  wrong finals it was shown.
- **Tag mode:** first-shot 13/14 (92.9%); final 12/14 before the
  confirm-only fix below — both failures reproduced twice
  (det [[4,1],[2,5]]: CU revised a verified 18 into 1;
  integral of 3x 2→5: CU arithmetic failed twice, 2 then −1/2).
- **Generate mode:** final 13/14 (92.9%); only gcd(126,84) missed
  (CU revised to 63 after a −0.500 best verdict; judge correctly
  rejected it). Across modes, every primary problem was solved by at
  least one mode at least once.
- **Secondary (out-of-domain) probes:** judge fail-closed (missing)
  on all 8 — no false accepts. CU first-shot 7/8 correct, but with no
  verifiable verdict the creation is unjudgeable (series/arithmetic
  parser gaps; probability/combinatorics/geometry/logic have no base
  algorithm). Guided hints no longer fire on unverifiable rows.

Fixes landed from this stress: confirm-only follow-up after an
all-valid verdict round; hint gating on missing rows; and two
`feature_full.c` parity bugs (linear "Solve for x:" prefix parsing;
claimed-final marker semantics on CU prose), now bit-exact over
125 equivalence cases.

Chat commands: `/help`, `/quit`, `/threshold`, `/verify <fam> <ans>`,
`/create <fam> <ans>`, `/generate`, `/candidates <n>`, `/rounds <n>`.
The CU may also emit `[VERIFY <family> <answer>]` tags mid-conversation;
invalid verdicts trigger creation-consistency reporting and, when
available, graph3d guided-revision hints.

### Full 2M3 chatbot configuration

2M6's REPL is configured as the complete 2M3 chatbot, with the two
capabilities 2M3 documented but never wired up made real:

- **Tag flow** (default): CU answers conversationally, embeds
  `[VERIFY <family> <answer>]`, verdicts are fed back mid-turn, revise
  rounds repeat (confirm-only after an all-valid round).
- **Generative mode**: Qwen proposes `--max-candidates` candidates,
  the ALUs verify all, graph3d hints when all are invalid, CU confirms
  or revises. Enter it per-session (`--chat --generate`), by toggle
  (`/generate`), or one-shot (`/generate <problem>`) — in 2M3 this
  mode was unreachable from the CLI/chat.
- **Self-improvement store**: every judge-verified answer (tag or best
  candidate, verifiable rows only) is appended as JSONL training data
  to `chat_verified.jsonl` (gitignored; `--session-log` to redirect
  or disable). Invalid/unverifiable verdicts store nothing.

## Honest limits

- Guided revision searches *pattern space* (predicate vectors), not answer
  space: it can point at a valid derivation structure but cannot invent
  the corrected numeric answer — the CU still has to produce it.
- Creation consistency remains advisory (prior-driven in the sparse
  schema, as measured in 2M5); the judge + exact feature contract decide.
- Graph traversal sampling goes through the CPU subprocess per sample
  (~1–2 s each); it is a deliberate, bounded search (early exit at +1),
  not a hot path.
- Revision is CU prose, not a contract: after an invalid verdict the
  CU can still land wrong (integral-of-3x case), and on unverifiable
  rows it may garble a first-shot-correct answer (probability probe).
  The judge never false-accepts either way; final-answer quality is
  bounded by the CU's arithmetic, with verification as a filter
  and (in generate mode) a candidate selector.
- Judgement clones remain aliases (2M4 convention); see 2M5 README.
