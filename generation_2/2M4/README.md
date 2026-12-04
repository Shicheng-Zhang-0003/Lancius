# 2M4 / 1I8 — I7 Verifier Training WITH 3D Graph Expansion Plugin

**2M4** (unofficially codenamed **1I8**) trains I7 Lancius verifier models
**with** the 3D graph expansion plugin layer. This is the memory-layout
translation / fluid-layer idea that was reserved for 2M3+ and never built
until now.

## The Core Idea

Standard I7 training feeds raw 65-dim sparse semantic features directly to
the model: `features → verdict`. This works for verification but **cannot
create** — Qwen can check `t=2` is a root but cannot engineer two quadratics
that both vanish at `t=2` without degenerating.

The 3D graph expansion plugin adds a structured navigation layer:

```
Language space (Qwen output)
         │
         ▼ (graph3d_encode)
Graph space (3D lattice: x×y×z)
   x = problem variable bucket (64)
   y = verifier family       (8)
   z = verdict level         (5)
         │
         ▼ (graph3d_sample)
ALU space (64 Lancius verifiers)
         │
         ▼ (graph3d_traverse → verdict +1)
Refined verdict
```

During training, each sample is:
1. **Encoded** from 65-dim features to a 3D graph coordinate `(x, y, z)`
2. **Sampled**: the graph3d plugin queries the ALU ensemble at that coordinate
3. **Traversed**: the plugin moves through the graph toward verdict = `+1`
4. **Blended**: the original label is blended with the graph3d-sampled verdict
   as the training target: `target = α·label + (1−α)·graph_verdict`

This teaches the model not just to verify answers, but to **navigate the
verification graph toward correctness** — giving it generative capability.

## Build

Build the Lancius library first, then the graph3d plugin:

```bash
make -j"$(nproc)"                    # from repository root
cd generation_2/2M4
./scripts/train_1i8.sh build-plugin  # builds plugin/graph3d.so
```

## Train

Train a single family with the graph3d plugin:

```bash
./scripts/train_1i8.sh train-one algebra
```

Train all 8 families:

```bash
./scripts/train_1i8.sh train-all
```

Full pipeline (train all + evaluate):

```bash
./scripts/train_1i8.sh full
```

### Training Options

| Option | Description |
|--------|-------------|
| `train-one <fam>` | Train one family with graph3d plugin |
| `train-all` | Train all 8 families sequentially |
| `eval` | Strict evaluation with graph3d plugin |
| `full` | Train all + evaluate |
| `build-plugin` | Build graph3d.so only |

### Graph3dTrain.py (direct Python control)

For fine-grained control over blend ratio, traversal, and sample count:

```bash
python3 scripts/graph3d_train.py \
    --family algebra \
    --corpus-dir ../../generation_1/I7/corpus \
    --models-dir ../../generation_1/I7/models_verified \
    --graph3d-plugin plugin/graph3d.so \
    --output model_1i8_algebra.lancius \
    --n-samples 5000 \
    --epochs 40 \
    --blend-alpha 0.5 \
    --use-traverse
```

| Flag | Description |
|------|-------------|
| `--blend-alpha` | Blend: `α·label + (1−α)·graph_verdict` (0=graph only, 1=label only, default 0.5) |
| `--use-traverse` | Use graph traversal toward `+1` as graph signal (default on) |
| `--no-traverse` | Disable traversal, use direct sample only |
| `--max-steps` | Max graph traversal steps (default 10) |
| `--n-samples` | Number of training samples (default 5000) |

## Evaluate

```bash
./scripts/train_1i8.sh eval
```

Evaluation runs each family expert with the graph3d plugin active and reports:
- Model verdict MAE/MSE (baseline)
- Graph3D verdict MAE/MSE (plugin sampling)
- Traverse verdict MAE/MSE (plugin + traversal)
- Improvement: does graph3d help?

Strict targets: Graph3D MAE < 1e-3 per family.

## Architecture

| Item | Value |
|------|-------|
| Input width | 65 (sparse semantic features) |
| Hidden 1 | 4096 (tanh) |
| Hidden 2 | 2560 (tanh) |
| Output width | 5 (veracity levels) |
| Parameters | 10,771,461 |
| Plugin | graph3d.so (3D graph expansion) |
| Graph dims | 64 × 8 × 5 = 2560 cells |
| Export file | `alu_<family>_graph3d.lancius` (~86 MB) |

## Plugin API (`plugin/graph3d.h`)

| Function | Description |
|----------|-------------|
| `graph3d_encode()` | 65-dim features → 3D graph coordinate |
| `graph3d_decode()` | 3D graph coordinate → 65-dim features |
| `graph3d_sample()` | Query ALU verdict at a graph coordinate |
| `graph3d_sample_batch()` | Batch sample multiple coordinates |
| `graph3d_traverse()` | Traverse graph toward verdict = +1 |
| `graph3d_plugin_get()` | Get plugin interface table |

## Graph Coordinate Space

| Axis | Dimension | Meaning |
|------|-----------|---------|
| X | 64 buckets | Problem variable quantization from semantic predicates |
| Y | 8 families | algebra, calculus, linear_algebra, number_theory, probability, combinatorics, geometry, logic |
| Z | 5 levels | −1.0, −0.5, 0.0, +0.5, +1.0 (verdict scale) |

## Files

```
generation_2/2M4/
├── plugin/
│   ├── graph3d.h      # Plugin header (public API)
│   └── graph3d.c      # Plugin implementation
├── scripts/
│   ├── train_1i8.sh   # Training orchestration (build + train + eval)
│   ├── graph3d_train.py  # Graph3D-guided training (Python)
│   └── eval_1i8.py    # Strict evaluation with graph3d plugin
├── configs/           # Training configurations (reserved)
├── models/            # Trained .lancius exports (reserved)
└── README.md          # This document
```

## Relationship to 2M1/2M2/2M3

| Generation | Focus |
|------------|-------|
| 2M1 | Flat verify-revise loop (Python) |
| 2M2 | C CPU with 64 ALUs, Qwen-as-CU |
| 2M3 | CU-controlled chatbot, ALU gate |
| **2M4 / 1I8** | **Train I7 models WITH 3D graph expansion plugin** |

2M4/1I8 is the training counterpart to 2M3's chatbot: while 2M3 shows Qwen
using ALUs at inference time, 2M4 trains the ALUs themselves with graph3d
plugin supervision so they can guide generation, not just verification.

## Prerequisites

- `build/bin/train_i6` (Lancius trainer, built via `make`)
- `generation_1/I7/corpus/` (I7 corpus, generated by `gen_data_i7.py`)
- `generation_1/I7/models_verified/` (base I7 models, for reference)
- gcc, Python 3 + numpy + ctypes
- `lancius.h` headers in `include/`
