#!/usr/bin/env python3
"""
2M1 Combined Model: Qwen2.5-3B teacher + Lancius I7 ALU verifiers.

Architecture (verify-then-revise loop):
  1. Qwen2.5-3B receives a math problem and generates a candidate answer.
  2. The bridge encodes (problem, candidate) into a 65-dim Lancius feature vector
     using the real I7 check() + row_features_i6() machinery.
  3. All 8 clones of the routed family run via `lancius run`, returning 5-level verdicts.
  4. Ensemble median verdict is fed back to Qwen as revision guidance.
  5. Qwen revises; loop until verdict >= SOUND or max iterations.
  6. Qwen's final output is scored one last time (post-loop scoring pass).

Usage:
    python3 generation_2/2M/2M1/combined_2M1.py "solve 2x + 3 = 7"
    python3 generation_2/2M/2M1/combined_2M1.py --interactive
    python3 generation_2/2M/2M1/combined_2M1.py --suite  # built-in problem suite
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
TEACHER_DIR = os.path.join(HERE, "teacher")
MODELS_DIR = os.path.join(HERE, "models")
LANCIUS_CLI = os.path.join(REPO, "build", "bin", "lancius")
RESULTS_PATH = os.path.join(HERE, "combined_2M1_results.json")

# Canonical I7 corpus order (see feature_extractor.I7_FAMILIES).
FAMILIES = [
    "algebra", "calculus", "linear_algebra", "number_theory",
    "probability", "combinatorics", "geometry", "logic",
]
FAM_ID = {f: i for i, f in enumerate(FAMILIES)}

FEAT_DIM = 65
BATCH_SIZE = 128
LEVELS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float64)

SOUND = 0.8
REVISE = -0.2
MAX_ITERS = 5

# Domain -> family keyword map
DOMAIN_TO_FAMILY = {
    "solve": "algebra", "equation": "algebra", "simplify": "algebra",
    "factor": "algebra", "expand": "algebra", "polynomial": "algebra",
    "linear": "algebra", "quadratic": "algebra",
    "derivative": "calculus", "integral": "calculus", "limit": "calculus",
    "differentiate": "calculus", "integrate": "calculus",
    "count": "combinatorics", "permute": "combinatorics",
    "combin": "combinatorics", "choose": "combinatorics",
    "area": "geometry", "volume": "geometry", "angle": "geometry",
    "triangle": "geometry", "circle": "geometry",
    "matrix": "linear_algebra", "vector": "linear_algebra",
    "proof": "logic", "theorem": "logic", "prime": "number_theory",
    "gcd": "number_theory", "chance": "probability",
    "probability": "probability",
}

# Import the real feature extractor (check() + row_features_i6)
sys.path.insert(0, HERE)
from feature_extractor import extract_features, save_vector  # noqa: E402


# ---------------------------------------------------------------------------
# Qwen2.5-3B teacher
# ---------------------------------------------------------------------------

class QwenTeacher:
    def __init__(self, teacher_dir: str = TEACHER_DIR):
        self.teacher_dir = teacher_dir
        self.model = None
        self.tokenizer = None

    def load(self):
        if self.model is not None:
            return
        print("Loading Qwen2.5-3B (CPU)...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.teacher_dir, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.teacher_dir, torch_dtype="auto", trust_remote_code=True,
            device_map="cpu",
        )
        self.model.eval()
        print(f"Qwen loaded: {sum(p.numel() for p in self.model.parameters()):,} parameters")

    def generate(self, prompt: str, max_new_tokens: int = 150) -> str:
        if self.model is None:
            self.load()
        system = (
            "You are a careful mathematical reasoner. Solve the problem step by step "
            "and give a clear final answer.\n\n"
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Lancius verifier runner
# ---------------------------------------------------------------------------

@dataclass
class Verdict:
    value: float
    family: str
    clone: int
    raw_output: str


def verifier_path(family: str, clone: int) -> str:
    return os.path.join(MODELS_DIR, f"alu_{family}_clone{clone}.lancius")


def run_one(model_path: str, vec_path: str) -> Optional[Verdict]:
    import subprocess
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
        verdict = _parse_verdict(out.stdout + out.stderr)
        base = os.path.basename(model_path)
        fam = base.split("_clone")[0]
        if fam.startswith("alu_"):
            fam = fam[4:]
        clone = int(base.split("_clone")[1].split(".")[0])
        return Verdict(value=verdict, family=fam, clone=clone, raw_output=out.stdout)
    except Exception:
        return None


def _parse_verdict(text: str) -> float:
    import re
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
    z = logits - logits.max()
    e = np.exp(z)
    prob = e / e.sum()
    verdict = float(np.dot(prob, LEVELS))
    return min(1.0 - 1e-6, max(-1.0 + 1e-6, verdict))


def ensemble(family: str, vec_path: str) -> tuple[float, list[Verdict]]:
    verdicts = []
    for n in range(1, 9):
        v = run_one(verifier_path(family, n), vec_path)
        if v is not None:
            verdicts.append(v)
    if not verdicts:
        return 0.0, []
    values = sorted(v.value for v in verdicts)
    median = values[len(values) // 2]
    return median, verdicts


# ---------------------------------------------------------------------------
# Prompt templates (Qwen outputs structured derivations with parseable "=" values)
# ---------------------------------------------------------------------------

def initial_prompt(problem: str) -> str:
    return (
        f"Solve this math problem step by step: {problem}\n\n"
        "Output format — use EXACTLY this structure, one step per line:\n"
        "  Step 1: <name>: <expression> = <value>\n"
        "  Step 2: <name>: <expression> = <value>\n"
        "  ...\n"
        "  Final: <answer> = <value>\n\n"
        "Example for 2x + 3 = 7:\n"
        "  Step 1: isolate: c - b = 4\n"
        "  Step 2: divide: (c - b)/a = 2\n"
        "  Final: x = 2\n\n"
        "Use exact integers or fractions. Each line must contain exactly one '='\n"
        "with the step result on the right-hand side. No extra text."
    )


def revision_prompt(problem: str, candidate: str, verdict: float,
                    family: str) -> str:
    return (
        "You are a careful mathematical reasoner. A Lancius verifier "
        f"({family} family) scored your candidate answer.\n\n"
        f"Problem: {problem}\n\n"
        f"Your candidate answer:\n{candidate}\n\n"
        f"Verifier verdict: {verdict:+.3f}  "
        "(+1 = fully valid, 0 = uncertain, -1 = invalid, -2 = fault)\n\n"
        "If the verdict is below +0.8, revise your answer step by step and "
        "output only the corrected derivation with step values:\n"
        "  Step N: <name>: <expression> = <value>\n"
        "  Final: <answer> = <value>\n"
        "If the verdict is >= +0.8, confirm the answer is sound.\n\nCorrected derivation:"
    )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

def route_family(problem: str) -> str:
    text = problem.lower()
    matches: dict[str, int] = {}
    for kw, fam in DOMAIN_TO_FAMILY.items():
        if kw in text:
            matches[fam] = matches.get(fam, 0) + 1
    if not matches:
        return "algebra"
    return max(FAMILIES, key=lambda f: (matches.get(f, 0), -FAM_ID[f]))


# ---------------------------------------------------------------------------
# Combined 2M1: verify-then-revise loop
# ---------------------------------------------------------------------------

@dataclass
class TraceEntry:
    iter: int
    family: str
    candidate: str
    median_verdict: float
    per_clone: list[list]


@dataclass
class CombinedResult:
    problem: str
    family: str
    initial_candidate: str
    final_answer: str
    final_verdict: float
    passed: bool
    iters: int
    trace: list[TraceEntry]
    generation_time: float


class Combined2M1:
    def __init__(self, dry_run: bool = False):
        self.dry_run = dry_run
        self.teacher = None if dry_run else QwenTeacher()

    def _score(self, problem: str, candidate: str, family: str,
               algo_name: Optional[str], params: Optional[dict],
               iter_num: int) -> TraceEntry:
        """Score a single candidate: extract features → run ensemble → record."""
        vec = extract_features(problem, candidate, family,
                               algo_name=algo_name, params=params,
                               step_idx=-1)
        vec_path = os.path.join(HERE, ".2m1_combined_vec.bin")
        save_vector(vec, vec_path)

        median_verdict, per_clone = ensemble(family, vec_path)

        return TraceEntry(
            iter=iter_num, family=family, candidate=candidate,
            median_verdict=median_verdict,
            per_clone=[[v.family, v.clone, v.value] for v in per_clone],
        )

    def verify(self, problem: str, family: Optional[str] = None,
               max_iters: int = MAX_ITERS,
               algo_name: Optional[str] = None,
               params: Optional[dict] = None) -> CombinedResult:
        if family is None:
            family = route_family(problem)
        t0 = time.time()
        trace = []

        # Match problem → algorithm for real feature extraction
        if algo_name is None:
            sys.path.insert(0, HERE)
            from feature_extractor import match_algorithm, KNOWN_PROBLEMS  # noqa: E402
            # First check if problem is in KNOWN_PROBLEMS (exact match)
            if problem in KNOWN_PROBLEMS:
                algo_name = KNOWN_PROBLEMS[problem][0]
                params = KNOWN_PROBLEMS[problem][1]
            else:
                algo_name = match_algorithm(problem)
                if algo_name:
                    # Find params for this problem
                    for pname, (aname, pparams) in KNOWN_PROBLEMS.items():
                        if aname == algo_name and pname in problem:
                            params = pparams
                            break

        # Initial candidate from Qwen
        if self.teacher is not None:
            candidate = self.teacher.generate(initial_prompt(problem))
        else:
            candidate = f"[DRY-RUN] Candidate for: {problem}"
        initial_candidate = candidate

        for it in range(max_iters):
            trace.append(self._score(problem, candidate, family,
                                     algo_name, params, it))

            if trace[-1].median_verdict >= SOUND:
                break

            # Feed verdict back to Qwen for revision
            if self.teacher is not None:
                candidate = self.teacher.generate(
                    revision_prompt(problem, candidate, trace[-1].median_verdict,
                                    family),
                    max_new_tokens=150,
                )
            else:
                candidate = (
                    f"[DRY-RUN] Iteration {it+1}: verdict "
                    f"{trace[-1].median_verdict:+.3f} from {family}. Revise."
                )

        # Score Qwen's FINAL output after the loop (the bug fix)
        final_trace = self._score(problem, candidate, family,
                                  algo_name, params, len(trace))
        trace.append(final_trace)

        dt = time.time() - t0
        passed = trace[-1].median_verdict >= SOUND if trace else False
        return CombinedResult(
            problem=problem, family=family,
            initial_candidate=initial_candidate,
            final_answer=candidate,
            final_verdict=trace[-1].median_verdict if trace else 0.0,
            passed=passed, iters=len(trace),
            trace=trace, generation_time=dt,
        )


# ---------------------------------------------------------------------------
# Built-in problem suite
# ---------------------------------------------------------------------------

SUITE = [
    # Algebra - linear
    ("What is 2 + 2?", None, None),  # no ALGO match expected
    ("Solve for x: 2x + 3 = 7", "algebra", None),
    ("Solve for x: 3x - 5 = 10", "algebra", None),
    ("5x - 2 = 13", "algebra", None),
    ("4x + 7 = 15", "algebra", None),
    # Algebra - quadratic
    ("Solve for x: x^2 - 5x + 6 = 0", "algebra", None),
    ("Solve for x: x^2 + 4x + 4 = 0", "algebra", None),
    ("Solve for x: x^2 - 9 = 0", "algebra", None),
    ("2x^2 - 8 = 0", "algebra", None),
    # Calculus - power rule
    ("derivative of x^3", "calculus", None),
    ("derivative of x^5", "calculus", None),
    ("derivative of x^2", "calculus", None),
    # Calculus - definite integral
    ("integral of x from 0 to 2", "calculus", None),
    ("integral of 2x from 1 to 3", "calculus", None),
    # Number theory - GCD
    ("gcd of 48 and 18", "number_theory", None),
    ("gcd of 56 and 32", "number_theory", None),
    # Linear algebra - matrix determinant
    ("determinant of [[1,2],[3,4]]", "linear_algebra", None),
    ("determinant of [[2,3],[5,7]]", "linear_algebra", None),
    # Number theory - modular exponentiation
    ("2^4 mod 7", "number_theory", None),
    ("3^5 mod 11", "number_theory", None),
]


def run_suite(combined: Combined2M1) -> list[CombinedResult]:
    results = []
    for problem, expected_family, _ in SUITE:
        print(f"\n{'='*60}")
        print(f"Problem: {problem}")
        print(f"{'='*60}")
        result = combined.verify(problem, family=expected_family)
        results.append(result)
        print(f"\n>>> Family: {result.family}")
        print(f">>> Iters: {result.iters}")
        print(f">>> Final verdict: {result.final_verdict:+.3f}")
        print(f">>> Passed: {result.passed}")
        print(f">>> Time: {result.generation_time:.1f}s")
        print(f">>> Final answer: {result.final_answer[:200]}")
        for t in result.trace:
            print(f"    iter {t.iter}: verdict {t.median_verdict:+.3f}")
    return results


def main():
    ap = argparse.ArgumentParser(description="2M1 Combined Model: Qwen + Lancius verifiers")
    ap.add_argument("problem", nargs="?", help="Math problem to solve")
    ap.add_argument("--interactive", action="store_true",
                    help="Interactive verify-then-revise loop")
    ap.add_argument("--suite", action="store_true",
                    help="Run the built-in problem suite")
    ap.add_argument("--dry-run", action="store_true", default=True,
                    help="Do not load Qwen (teacher stub only)")
    ap.add_argument("--load-qwen", action="store_true",
                    help="Actually load Qwen2.5-3B")
    args = ap.parse_args()

    dry_run = args.dry_run and not args.load_qwen
    combined = Combined2M1(dry_run=dry_run)

    if args.suite:
        results = run_suite(combined)
        passed = sum(1 for r in results if r.passed)
        print(f"\n{'='*60}")
        print(f"SUITE SUMMARY: {passed}/{len(results)} passed")
        print(f"{'='*60}")
        out = {
            "model": "2M1 Combined (Qwen2.5-3B + Lancius I7 verifiers)",
            "suite_size": len(results),
            "passed": passed,
            "results": [asdict(r) for r in results],
        }
        with open(RESULTS_PATH, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Results saved to {RESULTS_PATH}")
    elif args.interactive:
        print("2M1 interactive mode. Type 'quit' to exit.")
        while True:
            problem = input("\nProblem: ").strip()
            if problem.lower() in ("quit", "exit"):
                break
            result = combined.verify(problem)
            print(f"\nVerdict: {result.final_verdict:+.3f} | "
                  f"Passed: {result.passed} | Iters: {result.iters}")
            print(f"Answer: {result.final_answer}")
    elif args.problem:
        result = combined.verify(args.problem)
        print(json.dumps(asdict(result), indent=2))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
