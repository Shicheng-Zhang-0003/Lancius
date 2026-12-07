# 2M3 — CU-Controlled Conversational Chatbot (Ollama + Lancius ALUs)

**2M3 is a true chatbot**: you talk to Qwen (the Control Unit) conversationally,
and Qwen decides when to invoke ALU verification and run the FDE cycle
mid-conversation. Qwen is in control — it chooses which verifier family to
consult, which answer to check, and whether to accept or revise based on the
ALU verdict.

## The CU-Controlled Loop

```
You:  Solve for x: 2x + 3 = 7
Qwen: 2x = 4, so x = 2. [VERIFY algebra x = 2]
System: ALU(algebra) verdict = +1.000 (valid)     ← C CPU runs 8-clone ensemble
Qwen: The algebra verifier confirms x = 2 is correct.
      Final answer: x = 2
```

Qwen embeds verification requests using `[VERIFY <family> <answer>]` tags.
The chatbot intercepts them, runs the Lancius ALU ensemble through the C CPU,
feeds the verdict back to Qwen, and lets Qwen continue or revise — all within
one conversational turn.

## Ollama-native (default backend)

2M3 talks to a local Ollama instance via HTTP API — no transformers/torch or
12 GB of local model memory needed.

```bash
# Start Ollama
ollama serve

# Pull the teacher model
ollama pull qwen2.5:3b

# Run the chatbot
python3 generation_2/2M/2M3/solve.py --chat
```

## Chat Session Example

```
2M3 CU-Controlled Chatbot — Ollama + Lancius ALUs
  Model: qwen2.5:3b
  ALUs:  64 Lancius verifiers (8 families x 8 clones) via C CPU
  CU:    Qwen (qwen2.5:3b) controls when to verify

You: Solve for x: 2x + 3 = 7
Qwen: (thinking...)
    ALU(algebra) verdict = valid (+1.000) (2384ms CPU)
Qwen: The algebra verifier confirms x = 2 is correct.
      Final answer: x = 2.

You: What is the derivative of x^3?
Qwen: (thinking...)
    ALU(calculus) verdict = valid (+1.000) (2462ms CPU)
Qwen: Using the power rule, d/dx x^3 = 3x^2. The calculus verifier confirms this.
      Final answer: 3x^2

You: Actually, I think the answer is 5x^4. What do you say?
Qwen: (thinking...)
    ALU(calculus) verdict = invalid/uncertain (-1.000) (2331ms CPU)
Qwen: Based on the ALU verification, 5x^4 is incorrect. The correct answer is 3x^2.
      Final answer: 3x^2

You: /quit
Qwen: Goodbye.
```

Qwen caught that `5x^4` was wrong via the ALU and revised to `3x^2`.

## Chat Commands

| Command | Description |
|---------|-------------|
| `/help`, `?` | Show help |
| `/quit`, `/exit` | Exit the chatbot |
| `/threshold <n>` | Set verification threshold (default 0.7) |
| `/verify <family> <answer>` | Manually trigger ALU verification |
| Anything else | Sent to Qwen (the CU) as a conversational message |

## CLI Usage

```bash
# Interactive chatbot (default when no --problem given)
python3 generation_2/2M/2M3/solve.py --chat

# Specify Ollama model
python3 generation_2/2M/2M3/solve.py --chat --ollama-model qwen2.5:3b

# Single problem (non-chat, Qwen runs one verify-revise turn)
python3 generation_2/2M/2M3/solve.py --problem "Solve for x: 2x + 3 = 7"

# List supported verifier algorithms
python3 generation_2/2M/2M3/solve.py --list-algos
```

## Verification Families

| Family | Use for |
|--------|---------|
| algebra | linear equations, quadratics, arithmetic |
| calculus | derivatives, integrals |
| number_theory | GCD, modular arithmetic |
| linear_algebra | determinants, matrices, vectors |
| combinatorics, geometry, logic, probability | (available via ALUs) |

## Build

Build 2M2 first (2M3 reuses its CPU binary and models):

```bash
make -j"$(nproc)"          # from repository root
make -C generation_2/2M/2M2   # builds bin/cpu
```

## Files

```
generation_2/2M/2M3/
├── solve.py     # CU-controlled chatbot + AFDE verify-revise loop
└── README.md    # This document
```

Reuses 2M2 infrastructure:
- `generation_2/2M/2M2/bin/cpu` — C CPU binary
- `generation_2/2M/2M1/feature_extractor.py` — I7 feature extraction
- `generation_2/2M/2M1/models/` — 64 Lancius verifiers

## Prerequisites
- Ollama instance running (`ollama serve`)
- `generation_2/2M/2M1/models/` with 64 cloned I7 models (gitignored)
- gcc, Python 3 + numpy
