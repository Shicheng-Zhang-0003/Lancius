# 2M3 — Asymmetric FDE Cycle: Ollama-native Chatbot

**2M3 introduces the Asymmetric FDE (AFDE) cycle with Ollama-native chatbot support.**
Instead of running the full 2M2 FDE cycle for every problem, Qwen (via Ollama) first
produces a preliminary answer with a self-reported confidence score. The ALUs run
exactly one small verification pass. The full 2M2 FDE cycle only fires when Qwen is
uncertain or the ALU disagrees.

## The AFDE Cycle

```
┌─────────────────────────────────────────────────────────────────┐
│ 1. FETCH:  Ollama preliminary solve                             │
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

## Ollama-native (default backend)

2M3 talks to a local Ollama instance via HTTP API instead of loading Qwen
through transformers/torch. No 12 GB of model memory needed locally — Ollama
handles the model.

```bash
# Start Ollama (if not already running)
ollama serve

# Pull a model (qwen3.5:4b is the intended teacher)
ollama pull qwen3.5:4b

# Run 2M3 via Ollama
python3 generation_2/2M3/solve.py --problem "Solve for x: 2x + 3 = 7"
```

## Chatbot mode (interactive REPL)

```bash
python3 generation_2/2M3/solve.py --chat
```

```
2M3 Asymmetric FDE chatbot — Ollama backend
  Model: qwen3.5:4b
  Confidence threshold θ = 0.7
  Type 'quit', 'exit', or '/quit' to exit. Type '/help' for help.

Problem: Solve for x: 2x + 3 = 7
  Qwen: x = 2  conf=1.00 (8.4s)
  ALU gate: algebra verdict=+1.000 (2.5s)
  GATE: ACCEPT (fast path: conf=1.00 ≥ θ=0.7, verdict=+1.000 ≥ +0.8)
  → [FAST] 2
     verdict=+1.000 conf=1.00 accepted=True time=10.9s

Problem: What is the derivative of x^3?
  Qwen: 3x^2  conf=1.00 (10.2s)
  ALU gate: calculus verdict=+1.000 (2.6s)
  GATE: ACCEPT (fast path: conf=1.00 ≥ θ=0.7, verdict=+1.000 ≥ +0.8)
  → [FAST] 3x^2
     verdict=+1.000 conf=1.00 accepted=True time=12.8s

Problem: /quit
Goodbye.
```

Chat commands:
- `/help` or `?` — show help
- `/quit`, `quit`, `exit` — exit
- `/threshold <n>` — set confidence threshold (default 0.7)
- Anything else — treated as a math problem

## CLI usage

```bash
# Single problem via Ollama (default backend)
python3 generation_2/2M3/solve.py --problem "2x + 3 = 7"

# Specify Ollama model, host, port
python3 generation_2/2M3/solve.py --problem "2x + 3 = 7" \
    --ollama-model qwen3.5:4b --ollama-host localhost:11434

# Adjust confidence threshold
python3 generation_2/2M3/solve.py --problem "2x + 3 = 7" --threshold 0.8

# Single pass, no revision loop
python3 generation_2/2M3/solve.py --problem "2x + 3 = 7" --no-revise

# Use transformers backend instead (requires local Qwen weights)
python3 generation_2/2M3/solve.py --problem "2x + 3 = 7" --backend transformers

# List supported verifier algorithms
python3 generation_2/2M3/solve.py --list-algos
```

## Measured Results (Ollama + llama3.1:8b, threshold 0.7)

| Problem | Answer | Conf | ALU verdict | Path | Time |
|---------|--------|------|-------------|------|------|
| `2x + 3 = 7` | `2` | 1.00 | +1.000 | FAST | ~11 s |
| `x^2 - 5x + 6 = 0` | `2, 3` | 1.00 | +1.000 | FAST | ~13 s |
| derivative of `x^3` | `3x^2` | 1.00 | +1.000 | FAST | ~17 s |
| `gcd(48, 18)` | `6` | 1.00 | +1.000 | FAST | ~25 s |
| `det([[1,2],[3,4]])` | `-2` | 1.00 | +1.000 | FAST | ~14 s |
| `2^4 mod 7` | `2` | 1.00 | +1.000 | FAST | ~8 s |

Path breakdown: **6 fast-path, 0 full-FDE** out of 6 problems.

## ALU Disagreement Catch

When Qwen is confident but wrong, the ALU gate catches it:

```
Qwen: "x = 5"  Confidence: 0.95
ALU gate: algebra verdict=-0.000
Gate: conf=0.95 ≥ 0.7 BUT verdict=-0.000 < +0.8 → TRIGGER 2M2 FDE
```

## Backends

| Backend | Default | Requirements |
|---------|---------|--------------|
| `ollama` | Yes | Local Ollama instance (`ollama serve`) |
| `transformers` | No | Qwen2.5-3B weights at `generation_2/2M1/teacher/` (~12 GB RAM) |

## Build

Build 2M2 first (2M3 reuses its CPU binary and models):

```bash
make -j"$(nproc)"          # from repository root
make -C generation_2/2M2   # builds bin/cpu
```

## Files

```
generation_2/2M3/
├── solve.py     # Ollama-native AFDE solve loop + chatbot REPL
└── README.md    # This document
```

Reuses 2M2 infrastructure:
- `generation_2/2M2/bin/cpu` — C CPU binary
- `generation_2/2M1/feature_extractor.py` — I7 feature extraction
- `generation_2/2M1/models/` — 64 Lancius verifiers
