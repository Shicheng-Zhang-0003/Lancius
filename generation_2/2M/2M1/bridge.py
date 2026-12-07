#!/usr/bin/env python3
"""
2M1 bridge: Qwen2.5-3B teacher <-> Lancius I7 ALU verifiers.

Phase 1 skeleton. Encodes problems into 65-dim Lancius feature vectors, runs
the cloned I7 verifiers via `lancius run`, parses 5-level verdicts, and drives
a verify-then-revise loop that feeds verdicts back into Qwen.

Usage:
    python3 generation_2/2M/2M1/bridge.py --problem "solve 2x + 3 = 7"
    python3 generation_2/2M/2M1/bridge.py --interactive
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
MODELS_DIR = os.path.join(HERE, "models")
TEACHER_DIR = os.path.join(HERE, "teacher")
MUSD_PATH = os.path.join(REPO, "generation_1", "I7", "corpus", "mu_sd.txt")

LANCIUS_CLI = os.path.join(REPO, "build", "bin", "lancius")

# I7 source files are named alu_<family>.lancius; clones keep that prefix.
MODEL_PREFIX = "alu_"

# Canonical I7 corpus order (generation_1/I7/gen_data_i7.py).  This order is
# also the coord-58 family id and the routing index everywhere in 2M1/2M2/2M4.
FAMILIES = [
    "algebra", "calculus", "linear_algebra", "number_theory",
    "probability", "combinatorics", "geometry", "logic",
]
FAM_ID = {f: i for i, f in enumerate(FAMILIES)}

# I7 sparse schema: only these coords are nonzero; everything else is 0.
SEMANTIC_COORDS = (50, 53, 55, 57, 58, 59, 60, 61)
FEAT_DIM = 65
BATCH_SIZE = 128          # static batch the exported verifiers expect
LEVELS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float64)

# Verdict thresholds
SOUND = 0.8      # verdict >= SOUND  => fully valid
REVISE = -0.2    # verdict <= REVISE => clearly invalid, must revise
MAX_ITERS = 5

# ---------------------------------------------------------------------------
# I7 mu/sd normalization (matches train_i6.c: pinned z-score, clamp at 8)
# ---------------------------------------------------------------------------


def load_musd(path: str = MUSD_PATH) -> tuple[np.ndarray, np.ndarray]:
    mu, sd = [], []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("MU "):
                mu.append(float(line[3:]))
            elif line.startswith("SD "):
                sd.append(float(line[3:]))
    mu = np.asarray(mu[:FEAT_DIM], dtype=np.float64)
    sd = np.asarray(sd[:FEAT_DIM], dtype=np.float64)
    sd[~(sd > 1e-12)] = 1.0
    return mu, sd


MU, SD = load_musd()


def normalize(vec: np.ndarray) -> np.ndarray:
    """Pinned z-score followed by the training clamp at 8."""
    return np.clip((vec - MU) / SD, -8.0, 8.0)


# ---------------------------------------------------------------------------
# Feature encoding (I7 sparse schema)
# ---------------------------------------------------------------------------


def empty_vector() -> np.ndarray:
    return np.zeros(FEAT_DIM, dtype=np.float64)


def encode_sparse(semantic: dict[int, float], family: str) -> np.ndarray:
    """Build a 65-dim I7 feature vector from explicit semantic coordinates.

    `semantic` maps coord -> value for the 7 semantic coords
    (50, 53, 55, 57, 59, 60, 61). Family ID is written to coord 58.
    All other coordinates are 0.
    """
    vec = empty_vector()
    fam = FAM_ID.get(family, 0)
    for coord, value in semantic.items():
        if coord in SEMANTIC_COORDS and coord != 58:
            vec[coord] = float(value)
    vec[58] = float(fam)
    return vec


def encode_problem(
    problem: str,
    candidate: str,
    family: str,
    structural_validity: float = 0.0,
    final_step_validity: float = 0.0,
    undecidability: float = 0.0,
    any_wrong_step: float = 0.0,
    overall_row: float = 0.0,
    final_step_row: float = 0.0,
    local_step_validity: float = 0.0,
) -> np.ndarray:
    """Encode a (problem, candidate) pair into a 65-dim Lancius vector.

    Phase 1: the semantic coordinates are supplied explicitly (defaults 0).
    Phase 2: these will be derived from Qwen's candidate via a feature
    extractor that mirrors I7's row_features_i6.
    """
    semantic = {
        50: structural_validity,
        53: final_step_validity,
        55: undecidability,
        57: any_wrong_step,
        59: overall_row,
        60: final_step_row,
        61: local_step_validity,
    }
    return normalize(encode_sparse(semantic, family))


def save_vector(vec: np.ndarray, path: str, batch_size: int = BATCH_SIZE) -> None:
    """Write a 65-dim f64 vector as a raw binary file for lancius --input.

    The exported verifiers use a static batch of 128 rows, so the single
    65-dim vector is tiled to (batch_size, 65) = 8320 f64 elements.
    """
    assert vec.shape == (FEAT_DIM,), vec.shape
    assert vec.dtype == np.float64
    batch = np.tile(vec, (batch_size, 1)).reshape(-1)  # batch_size * 65
    assert batch.shape[0] == batch_size * FEAT_DIM
    batch.astype(np.float64).tofile(path)


# ---------------------------------------------------------------------------
# Lancius verifier runner
# ---------------------------------------------------------------------------


def verifier_path(family: str, clone: int) -> str:
    return os.path.join(MODELS_DIR, f"{MODEL_PREFIX}{family}_clone{clone}.lancius")


@dataclass
class Verdict:
    value: float          # continuous verdict in (-1, 1), or -2 = fault
    family: str
    clone: int
    raw_output: str


def run_one(model_path: str, vec_path: str) -> Optional[Verdict]:
    """Run a single Lancius verifier on a feature vector.

    Returns a Verdict, or None if the binary failed to produce a parseable
    verdict.
    """
    if not os.path.isfile(model_path):
        return None
    try:
        out = subprocess.run(
            [LANCIUS_CLI, "run", model_path,
             "--input", vec_path, "--mode", "static", "--show", "5"],
            capture_output=True, text=True, timeout=120,
        )
        if out.returncode != 0:
            return None
        # lancius run prints top-K classes; we extract the verdict from the
        # probability distribution.  Phase 1: parse the top-1 class index and
        # map to LEVELS; phase 2: read the full distribution if the CLI emits
        # it.
        text = out.stdout + out.stderr
        verdict = _parse_verdict(text)
        base = os.path.basename(model_path)
        # strip "alu_" prefix and "_cloneN.lancius" suffix to recover family
        fam = base.split("_clone")[0]
        if fam.startswith(MODEL_PREFIX):
            fam = fam[len(MODEL_PREFIX):]
        clone = int(base.split("_clone")[1].split(".")[0])
        return Verdict(value=verdict, family=fam, clone=clone, raw_output=text)
    except Exception:
        return None


def _parse_verdict(text: str) -> float:
    """Parse a lancius run row-0 top5 line and return the continuous verdict.

    Output line looks like:
        row 0: argmax=4 (61.7211) | top5: 4:61.721 3:10.490 2:-1.728 0:-26.791 1:-43.115
    With exactly 5 classes, top5 lists all of them. We compute the proper
    continuous verdict = dot(softmax(logits), LEVELS), matching evaluate_i7.py.
    """
    import re
    # Find the row-0 top5 segment.
    m = re.search(r"top5:\s*((?:\d+:-?\d+(?:\.\d+)?\s+)+)", text)
    if not m:
        return 0.0
    pairs = re.findall(r"(\d+):(-?\d+(?:\.\d+)?)", m.group(1))
    if not pairs:
        return 0.0
    logits = np.full(LEVELS.shape[0], -1e9, dtype=np.float64)
    for cls, val in pairs:
        ci = int(cls)
        if 0 <= ci < len(LEVELS):
            logits[ci] = float(val)
    # Softmax (numerically stable) then continuous verdict.
    z = logits - logits.max()
    e = np.exp(z)
    prob = e / e.sum()
    verdict = float(np.dot(prob, LEVELS))
    return min(1.0 - 1e-6, max(-1.0 + 1e-6, verdict))


def ensemble(family: str, vec_path: str) -> tuple[float, list[Verdict]]:
    """Run all 8 clones of a family; return (median verdict, per-clone verdicts)."""
    verdicts = []
    for n in range(1, 9):
        mp = verifier_path(family, n)
        v = run_one(mp, vec_path)
        if v is not None:
            verdicts.append(v)
    if not verdicts:
        return 0.0, []
    values = sorted(v.value for v in verdicts)
    median = values[len(values) // 2]
    return median, verdicts


# ---------------------------------------------------------------------------
# Qwen2.5-3B teacher (torch, CPU)
# ---------------------------------------------------------------------------


class QwenTeacher:
    """Lazy loader for Qwen2.5-3B on CPU."""

    def __init__(self, teacher_dir: str = TEACHER_DIR):
        self.teacher_dir = teacher_dir
        self.model = None
        self.tokenizer = None

    def load(self):
        if self.model is not None:
            return
        # Transformers is not installed in this environment (torch only).
        # Phase 1: load via transformers once available; for now the teacher
        # is a placeholder that echoes a fixed verification prompt.
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "transformers is required to load Qwen2.5-3B. "
                "Install it (pip install transformers) or use --dry-run."
            ) from exc
        self.tokenizer = AutoTokenizer.from_pretrained(self.teacher_dir, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.teacher_dir, torch_dtype="auto", trust_remote_code=True,
        )
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int = 256) -> str:
        """Generate text from Qwen. Phase 1 dry-run returns a stub."""
        if self.model is None:
            return (
                "[DRY-RUN teacher] I would solve this with Qwen2.5-3B here. "
                "Install transformers to enable real generation."
            )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        return self.tokenizer.decode(out[0], skip_special_tokens=True)


# ---------------------------------------------------------------------------
# Prompt templates (verdict injected back into Qwen)
# ---------------------------------------------------------------------------


def verification_prompt(problem: str, candidate: str, verdict: float,
                        family: str) -> str:
    return (
        "You are a careful mathematical reasoner. A Lancius verifier "
        f"({family} family) has scored your candidate answer.\n\n"
        f"Problem: {problem}\n\n"
        f"Your candidate answer:\n{candidate}\n\n"
        f"Verifier verdict: {verdict:+.3f}  "
        f"(+1 = fully valid, 0 = uncertain, -1 = invalid, -2 = fault)\n\n"
        "If the verdict is below +0.8, revise your answer step by step and "
        "output only the corrected final answer. If the verdict is >= +0.8, "
        "confirm the answer is sound.\n\nCorrected answer:"
    )


# ---------------------------------------------------------------------------
# Verify-then-revise loop
# ---------------------------------------------------------------------------


class Bridge:
    def __init__(self, dry_run: bool = True):
        self.dry_run = dry_run
        self.teacher = QwenTeacher() if not dry_run else None

    def verify(self, problem: str, family: str,
               candidate: Optional[str] = None,
               max_iters: int = MAX_ITERS) -> dict:
        """Run the verify-then-revise loop for one problem.

        Returns a dict with the final answer, verdict trace, and family used.
        """
        trace = []
        if candidate is None:
            candidate = "<no candidate yet>"

        for it in range(max_iters):
            # Encode problem + candidate into a Lancius feature vector.
            # Phase 1: semantic coords are heuristics (0 = unknown).
            vec = encode_problem(
                problem=problem,
                candidate=candidate,
                family=family,
                structural_validity=0.0,
                final_step_validity=0.0,
                undecidability=0.0,
                any_wrong_step=0.0,
                overall_row=0.0,
                final_step_row=0.0,
                local_step_validity=0.0,
            )
            vec_path = os.path.join(HERE, ".2m1_vec.bin")
            save_vector(vec, vec_path)

            # Run the ensemble of 8 clones for this family.
            median_verdict, per_clone = ensemble(family, vec_path)

            trace.append({
                "iter": it,
                "family": family,
                "median_verdict": median_verdict,
                "per_clone": [(v.family, v.clone, v.value) for v in per_clone],
            })

            if median_verdict >= SOUND:
                break

            # Feed verdict back to Qwen for revision.
            if self.teacher is not None:
                prompt = verification_prompt(problem, candidate, median_verdict, family)
                candidate = self.teacher.generate(prompt)
            else:
                candidate = (
                    f"[DRY-RUN] Iteration {it+1}: verdict {median_verdict:+.3f} "
                    f"from {family} ensemble. Revise the candidate."
                )

        return {
            "problem": problem,
            "family": family,
            "final_answer": candidate,
            "trace": trace,
            "final_verdict": trace[-1]["median_verdict"] if trace else 0.0,
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="2M1 bridge: Qwen + Lancius verifiers")
    ap.add_argument("--problem", type=str, help="Math problem to verify")
    ap.add_argument("--family", type=str, default="algebra",
                    choices=FAMILIES, help="Verifier family to consult")
    ap.add_argument("--interactive", action="store_true",
                    help="Interactive verify-then-revise loop")
    ap.add_argument("--dry-run", action="store_true", default=True,
                    help="Do not load Qwen (teacher stub only)")
    ap.add_argument("--load-qwen", action="store_true",
                    help="Actually load Qwen2.5-3B (overrides --dry-run)")
    args = ap.parse_args()

    dry_run = args.dry_run and not args.load_qwen
    bridge = Bridge(dry_run=dry_run)

    if args.interactive:
        print("2M1 interactive verify loop. Type 'quit' to exit.")
        while True:
            problem = input("\nProblem: ").strip()
            if problem.lower() in ("quit", "exit"):
                break
            result = bridge.verify(problem, family=args.family)
            print(f"\nFinal verdict ({result['family']}): "
                  f"{result['final_verdict']:+.3f}")
            print(f"Answer: {result['final_answer']}")
    elif args.problem:
        result = bridge.verify(args.problem, family=args.family)
        print(json.dumps(result, indent=2))
    else:
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
