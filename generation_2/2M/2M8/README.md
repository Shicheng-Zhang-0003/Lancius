# 2M8 — forced FDE cycle on the 2M6 dual-model chatbot (no AFDE)

2M8 is a hard modification of the 2M6 chassis:

- **AFDE removed.** No asymmetric gate, no confidence fast-path, no
  theta/SPRT/VoI skip decision (2M4/2M5 `solve_one_afde` DECODE stage).
- **Old FDE, forced.** Every turn runs the full forced cycle:
  FETCH (CU draft) → EXECUTE (ALU verdict + creation consistency,
  always) → DECODE (accept iff verdict ≥ conformal sound threshold
  on a verifiable row) → WRITEBACK (forced revision prompt, loop).
  Nothing is verified or skipped at the CU's discretion — there are
  no `[VERIFY]` tags in 2M8; the system extracts the claimed final
  answer from every CU response and routes it through the ALUs.
- Bounded by `--max-rounds` with cycle detection; unverifiable rows
  fail closed (never accepted) but first get one forced self-check
  revision round (CU substitutes prescribed values into every
  component/condition and fixes failures — transcript hole:
  `<t-5, 1>` for "zeroes at t=5" shipped unchallenged before this).
  Exhausted rounds return the best answer seen, explicitly marked
  NOT ACCEPTED with its verdict.
- Coverage: the live-chat polynomial-vector family
  (`poly_vector_zero`: `<p(t), q(t)>` expanded quadratics, common
  rational roots as acceptable finals) is implemented in both the
  Python extractor and `feature_full.c` (bit-exact); the trained
  judge accepts/rejects it correctly (+1.000/−0.500 measured live).
  Creation prompts without parseable components stay unverifiable
  and rely on the self-check round.

## Creation-ALU stress (run first, 2026-12-06)

`scripts/stress_creation_alus_2m8.py` over the I7 test split
(n=3,388 rows): masked MSE 0.080–0.136/family, created-oracle
agreement 0.80–0.92, balanced accuracy of created-label==4 as a
classifier of true==4: **0.907 aggregate** (TPR 0.906 / TNR 0.909) —
creation carries real context signal, not just prior (label
distribution spread over {0,2,3,4}; label 1 is never recreated).
Masked-input invariance is exact (0.0 max diff).

Two consequences baked into the FDE design:

- The usable creation signal is the **created oracle label**
  (advisory, in the revision prompt), never the MSE: MSE separation
  is inverted (true-4 rows recreate at MSE ≈0.16–0.18 vs ≈0.05–0.10
  for other rows), because hard 0/1 targets penalize soft outputs.
- Creation still never accepts: false-valid rate 1.3–17% per family.
  The judge + exact feature contract decide, as in 2M5.

## Layout

```
generation_2/2M/2M8/
├── solve.py                 # forced-FDE chatbot (CU draft -> forced ALU execute -> accept/revise)
├── plugin/                  # judge bridge, creation bridge, graph3d (2M6 sources)
├── scripts/
│   ├── prepare_2m8.sh       # build plugins, link 2M5 models, copy conformal.json
│   ├── stress_creation_alus_2m8.py   # creation ALU fidelity/discrimination (33 checks)
│   └── stress_2m8.py        # forced-cycle FakeLLM tests
├── conformal.json           # copied from 2M5 (sound thresholds)
├── models/                  # symlinks to 2M5 dual models (gitignored)
└── README.md
```

## Run / validate

```bash
./generation_2/2M/2M8/scripts/prepare_2m8.sh
python3 generation_2/2M/2M8/solve.py --chat                 # forced FDE every turn
python3 generation_2/2M/2M8/solve.py --chat --generate      # + multi-candidate per cycle
python3 generation_2/2M/2M8/solve.py --problem "gcd of 84 and 30?"
python3 generation_2/2M/2M8/scripts/stress_creation_alus_2m8.py   # 33/33 PASS
python3 generation_2/2M/2M8/scripts/stress_2m8.py                 # forced-cycle checks
```

Chat commands: `/help`, `/quit`, `/verify <fam> <ans>` (diagnostic),
`/create <fam> <ans>`, `/generate` (toggle candidates), `/candidates`,
`/rounds`. Judge-verified answers append to `chat_verified.jsonl`
(2M3 self-improvement store, as in 2M6).

## Honest limits

- Forced verification cannot create decidability: problems outside
  the verifier cover stay UNVERIFIABLE (fail closed, by contract;
  the self-check round improves the draft but cannot accept it).
- The FDE loop's revision quality is bounded by the CU (default
  qwen2.5:3b); the cycle guarantees every claim is judged and only
  sound-verdict answers are marked accepted — it cannot make a wrong
  CU derivation right. `--ollama-model` accepts larger local models.
- Creation consistency remains advisory (label signal only, per the
  stress above); graph3d hints are pattern-level, never answer leaks.
