# 2M5 — Dual Judgement + Creation Mathematics Model

**2M5** is the first generation in which judgement and creation are
baked into one system, following the 2M4 model convention:

| Side | Architecture (per family) | Params | Models |
|------|--------------------------|--------|--------|
| Judgement | 65 → 4096 → 2560 → 5 (tanh/tanh) | 10,771,461 (~10M) | `models/alu_<family>_clone1..8.lancius` (2M4 tree, 8 alias clones) |
| Creation | 65 → 4096 → 4608 → 65 (tanh/tanh/linear) | 19,448,897 (~20M) | `models/create_<family>.lancius` (inpainting) |
| **Total per family slot** | | **30,220,358 (~30M)** | |

The judgement side is exactly 2M4: same AFDE gate, same sound
final-answer feature contract (the audited `feature_extractor`), same
in-process bridge (`plugin/alu_verify_inprocess.so`, copied from 2M4),
same clone aliasing auto-detection. What is new is the creation side
and its integration:

- **Creation models** (`plugin/create_bridge.so`,
  `models/create_<family>.lancius`) are inpainting generative heads
  trained by `train_create --inpaint`: given a sparse verdict row with
  the answer-bearing predicates (53 = final-exact, 57 = any-wrong,
  61 = local-exact) masked out, they *create* those predicates back
  from context. Exported graphs fold input masking and both
  normalizations into their weights: raw-in/raw-out, self-contained.
- **Consistency signal**: for any candidate, 2M5 additionally asks
  "does the creation model, shown this row with answer predicates
  hidden, recreate the candidate's own predicates?" This is reported
  as an advisory trace. Measured honestly: the sparse schema carries
  no problem parameters, so masked recreation is largely
  prior-driven (family-level masked-MSE 0.09–0.17, oracle agreement
  0.79–0.93, but per-candidate ranking is unreliable — gcd(48,18):
  mse(6)=0.218 vs mse(12)=0.186). The judge + exact feature contract
  decide acceptance; creation never selects.
- **Chat**: `/create <family> <answer>` runs the creation consistency
  check explicitly against the last problem in context.

## Layout

```
generation_2/2M/2M5/
├── solve.py                    # dual AFDE solver/chat (judge gate + creation consistency)
├── plugin/
│   ├── alu_verify_inprocess.c/.so   # judgement bridge (2M4 convention)
│   ├── create_bridge.c/.so          # creation bridge (new)
│   ├── graph3d.c/.h/.so             # graph3d memory (2M4)
├── scripts/
│   ├── prepare_2m5.sh          # build plugins, link judges, prepare corpora, train creation
│   ├── prepare_corpus_2m5.py   # I7 X subsample -> corpus_create/<family>
│   └── stress_2m5.py           # dual stress test
├── corpus_create/<family>/     # subsampled I7 X (train 12000 / val 3000 / test 3000)
├── training_create/<family>/   # creation checkpoints (best.bin/last.bin)
├── models/
│   ├── alu_<family>_clone1..8.lancius   # judgement (symlinks to 2M4 trained)
│   └── create_<family>.lancius          # creation (trained here)
└── README.md
```

## Training the creation side

```bash
./generation_2/2M/2M5/scripts/prepare_2m5.sh          # plugins + corpora + train all
./generation_2/2M/2M5/scripts/prepare_2m5.sh build    # plugins only
./generation_2/2M/2M5/scripts/prepare_2m5.sh corpus   # judge links + corpora only
EPOCHS=3 PARALLEL=3 ./generation_2/2M/2M5/scripts/prepare_2m5.sh train
```

Creation training (`train_create --inpaint`, 65→4096→4608→65, batch 256):
initial 3-epoch runs on a 12k stride subsample (lr 0.02), then
**to-limit training** warm-started from those checkpoints on 25k-row
subsamples with cosine LR and plateau early stopping
(`--early-stop-patience 4 --early-stop-min-delta 0.001`): families
plateaued at epochs 6–17 (probability ran 17 epochs without triggering;
all promoted on held-out MSE). Final test creation MSE per family:
0.0037–0.0063 (MAE 0.0092–0.0193, within-0.01 tolerance 75–98%) —
see `training_create_<family>.log` / limit-training logs and
`scripts/stress_2m5.py` for masked-MSE / oracle-agreement numbers.
Note the limit is in full-row reconstruction: masked-predicate MSE
remains prior-limited (0.09–0.17) because the sparse context carries
no problem parameters, unchanged by longer training.

## Run / validate

```bash
python3 generation_2/2M/2M5/solve.py --chat
python3 generation_2/2M/2M5/solve.py --problem "What is the gcd of 48 and 18?" --generate
python3 generation_2/2M/2M5/scripts/stress_2m5.py
```

## New mathematics in the gate and traversal (2M5)

The AFDE gate and graph traversal now use the classical objects their
heuristics were approximating:

- **SPRT gate + HARQ evidence ledger** (`solve.py:evidence_llr`): clone
  verdicts accumulate as log-likelihood ratios (aliased clones count
  once — they are one observation); accept/reject boundaries are Wald's
  A/B for α=0.01/β=0.10. FDE iterations soft-combine discounted LLR
  instead of best-replaces-best.
- **Value-of-information triggering**: in the undecided zone, revise
  only if P(wrong)·COST_ERR > COST_REV.
- **Conformal thresholds** (`conformal.json`, `scripts/calibrate_conformal_2m5.py`):
  per-family acceptance thresholds with empirical false-accept ≤1% on
  calibration data (all land at +0.5+ε — verdicts saturate at discrete
  levels, so this is equivalent to any threshold in (0.5, 1) and
  strictly more conservative than it looks).
- **D-optimal-lite family choice**: deterministic parse+keyword scoring
  replaces the LLM planner call in the FDE loop whenever it has signal.
- **Log-opinion clone combining** when clones genuinely differ
  (aliased trees keep the bridge median exactly).
- **Residual memoization**: identical (problem, candidate, family)
  queries are cached across FDE iterations.
- **Cycle/stall detection**: repeated (candidate, family) or two
  sub-1e-3 improvements stop the revision loop (Lyapunov-style
  non-progress certificate) instead of burning max_iters.
- **Multigrid + expander + heat-kernel traversal** (`plugin/graph3d.c`:
  coarse-to-fine x strides, deterministic hash-jump long-range edges,
  short random-walk endpoints) replacing the ±1/±2 neighbour crawl.
- **Spectral x-axis** (`spectral/spectral_<family>.json`,
  `scripts/spectral_axis_2m5.py`): Laplacian-eigenmap Nyström weights
  override the predicate-bit x in graph memory coordinates. Measured
  honestly: spectral 2D label purity (0.66–1.00) is *below* predicate
  bits (0.91–0.96) — bits remain the stronger label signal; spectral
  is retained for traversal geometry, not discrimination.
- **Diagnostics** (`tools/audit/sheaf_coherence_2m5.py`,
  `tools/audit/persistence_2m5.py`): sheaf incoherence is vacuous at
  saturated fluid verdicts (zero variance — needs logit-level access
  to bite); 0-dim persistence finds **4–6 disconnected solution
  basins per family** at the sound threshold — real coverage
  structure. Poincaré vs Euclidean stress is indistinguishable at
  this coordinate scale, so hyperbolic x is not pursued.

Not yet: Fisher-geodesic traversal and Ricci routing (need exposed
judge distributions and an irregular graph), tensor-network ensemble
contraction (needs genuinely independent clones), sheaf-gated
acceptance (needs a non-degenerate incoherence signal).

## Honest limits

- Creation operates in the sparse feature space: it recreates
  derivation *predicate patterns*, not answer values. Answer values
  still come from the CU and the exact feature contract; creation is
  a consistency/generation signal over patterns, not an answer solver.
  Because sparse rows contain no problem parameters (coords 0–49 are
  structural zeros), masked recreation is prior-conditioned pattern
  completion — strong at family level, weak per candidate.
- Judgement clones are alias clones (8 payloads in 64 slots), as in
  2M4; the runtime shares one graph per family for aliased trees.
- Simultaneous joint training of both heads on a shared trunk exists
  as `train_unified` (with on-policy oracle relabeling); 2M5's
  shipped tree pairs the two independently-trained sides above.
  Folding them into one 30M unified network is the next generation's
  work, along with autoregressive token creation (embedding op and
  backward now exist; the sequence trainer does not yet).
- Corpus accuracy claims inherit 2M4's caveat: they measure
  reproduction of a deterministic label rule, not open-ended proof.
