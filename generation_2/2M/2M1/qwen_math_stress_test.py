#!/usr/bin/env python3
"""
Qwen2.5-3B math stress test: increasingly harder mathematics, measured accuracy.

Runs Qwen2.5-3B (CPU) on curated math problems across 6 difficulty levels,
checks whether the ground-truth answer appears in the model's output, and
reports accuracy per level and overall.

Usage:
    python3 generation_2/2M/2M1/qwen_math_stress_test.py [--problems-per-level N]
    python3 generation_2/2M/2M1/qwen_math_stress_test.py --level 3
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, asdict
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
TEACHER_DIR = os.path.join(HERE, "teacher")
RESULTS_PATH = os.path.join(HERE, "stress_test_results.json")

# ---------------------------------------------------------------------------
# Problem bank: (problem, ground_truth_keywords, difficulty_level, category)
# ---------------------------------------------------------------------------
# ground_truth_keywords: strings that, if ANY appears in the model output,
# count as correct. Multiple acceptable forms allowed.

PROBLEMS = [
    # ---------------- Level 1: Basic Arithmetic ----------------
    ("What is 2 + 2?", ["4"], 1, "arithmetic"),
    ("What is 15 - 7?", ["8"], 1, "arithmetic"),
    ("What is 6 times 8?", ["48"], 1, "arithmetic"),
    ("What is 100 divided by 4?", ["25"], 1, "arithmetic"),
    ("What is 2 to the power of 10?", ["1024"], 1, "arithmetic"),

    # ---------------- Level 2: Basic Algebra ----------------
    ("Solve for x: 2x + 3 = 7", ["2", "x = 2"], 2, "algebra"),
    ("Solve for x: 3x - 5 = 10", ["5", "x = 5"], 2, "algebra"),
    ("Solve for x: x / 2 + 4 = 9", ["10", "x = 10"], 2, "algebra"),
    ("Simplify: 3(x + 2) - 2x", ["x + 6", "x+6"], 2, "algebra"),
    ("Solve for x: 5x = 20", ["4", "x = 4"], 2, "algebra"),

    # ---------------- Level 3: Quadratics & Intermediate Algebra ----------------
    ("Solve for x: x^2 - 5x + 6 = 0", ["2", "3", "x = 2", "x = 3"], 3, "quadratic"),
    ("Solve for x: x^2 + 4x + 4 = 0", ["-2", "x = -2"], 3, "quadratic"),
    ("Factor: x^2 - 9", ["(x-3)", "(x+3)", "x^2 - 9"], 3, "quadratic"),
    ("Solve for x: 2x^2 - 8 = 0", ["2", "-2", "x = 2"], 3, "quadratic"),
    ("What is the discriminant of x^2 - 4x + 4?", ["0"], 3, "quadratic"),

    # ---------------- Level 4: Pre-Calculus / Functions ----------------
    ("If f(x) = 2x + 3, what is f(5)?", ["13", "f(5) = 13"], 4, "functions"),
    ("What is the domain of 1/(x - 2)?", ["x ≠ 2", "x != 2", "all real except 2"], 4, "functions"),
    ("What is sin(pi/6)?", ["0.5", "1/2"], 4, "trigonometry"),
    ("What is log base 2 of 8?", ["3"], 4, "logarithms"),
    ("What is e^0?", ["1"], 4, "exponentials"),

    # ---------------- Level 5: Calculus ----------------
    ("What is the derivative of x^2?", ["2x", "d/dx"], 5, "calculus"),
    ("What is the derivative of sin(x)?", ["cos(x)", "cos x"], 5, "calculus"),
    ("What is the integral of x dx?", ["x^2/2", "x²/2", "0.5x^2"], 5, "calculus"),
    ("What is the derivative of e^x?", ["e^x"], 5, "calculus"),
    ("What is the limit of sin(x)/x as x approaches 0?", ["1"], 5, "calculus"),

    # ---------------- Level 6: Advanced / Number Theory ----------------
    ("Is 17 a prime number?", ["yes", "prime"], 6, "number_theory"),
    ("What is the greatest common divisor of 48 and 18?", ["6", "gcd = 6"], 6, "number_theory"),
    ("What is the least common multiple of 12 and 18?", ["36", "lcm = 36"], 6, "number_theory"),
    ("What is the 10th Fibonacci number?", ["55"], 6, "number_theory"),
    ("What is 100 choose 2?", ["4950"], 6, "combinatorics"),
]


@dataclass
class ProblemResult:
    problem: str
    ground_truth: list[str]
    level: int
    category: str
    model_output: str
    correct: bool
    matched_keyword: Optional[str]
    generation_time: float


def load_model():
    print("Loading Qwen2.5-3B (CPU)...")
    tok = AutoTokenizer.from_pretrained(TEACHER_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        TEACHER_DIR, torch_dtype="auto", trust_remote_code=True, device_map="cpu",
    )
    model.eval()
    print(f"Model loaded: {sum(p.numel() for p in model.parameters()):,} parameters")
    return tok, model


def generate(tok, model, prompt: str, max_new_tokens: int = 128) -> str:
    system = (
        "You are a helpful assistant. Answer the math problem directly. "
        "Give the final answer clearly. Do not add unnecessary fluff.\n\n"
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    # Decode only the newly generated tokens
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(new_tokens, skip_special_tokens=True).strip()


def check_correctness(output: str, ground_truth: list[str]) -> Optional[str]:
    """Return the matched keyword if any ground truth appears in output."""
    output_lower = output.lower()
    for kw in ground_truth:
        if kw.lower() in output_lower:
            return kw
    return None


def run_stress_test(problems_per_level: Optional[int] = None, level_filter: Optional[int] = None):
    tok, model = load_model()

    # Filter problems
    problems = PROBLEMS
    if level_filter is not None:
        problems = [p for p in problems if p[2] == level_filter]
    if problems_per_level is not None:
        by_level = {}
        for p in problems:
            by_level.setdefault(p[2], []).append(p)
        problems = []
        for lvl in sorted(by_level):
            problems.extend(by_level[lvl][:problems_per_level])

    results = []
    total = len(problems)
    print(f"\nRunning stress test on {total} problems...\n")

    for i, (problem, gt, level, category) in enumerate(problems, 1):
        print(f"[{i}/{total}] Level {level} [{category}]: {problem}", end=" ... ", flush=True)
        t0 = time.time()
        output = generate(tok, model, problem)
        dt = time.time() - t0
        matched = check_correctness(output, gt)
        correct = matched is not None
        results.append(ProblemResult(
            problem=problem, ground_truth=gt, level=level, category=category,
            model_output=output, correct=correct, matched_keyword=matched,
            generation_time=dt,
        ))
        status = "PASS" if correct else "FAIL"
        print(f"{status} ({dt:.1f}s)  model: {output[:80]}")

    # ---- Summary ----
    print("\n" + "=" * 70)
    print("STRESS TEST SUMMARY")
    print("=" * 70)

    by_level: dict[int, dict] = {}
    overall_correct = 0
    for r in results:
        d = by_level.setdefault(r.level, {"correct": 0, "total": 0, "cats": {}})
        d["total"] += 1
        if r.correct:
            d["correct"] += 1
            overall_correct += 1
        d["cats"].setdefault(r.category, {"correct": 0, "total": 0})
        d["cats"][r.category]["total"] += 1
        if r.correct:
            d["cats"][r.category]["correct"] += 1

    level_names = {1: "Arithmetic", 2: "Algebra", 3: "Quadratics",
                   4: "Pre-Calc/Functions", 5: "Calculus", 6: "Advanced/NT"}

    for lvl in sorted(by_level):
        d = by_level[lvl]
        acc = d["correct"] / d["total"] * 100
        bar = "#" * int(acc / 5) + "-" * (20 - int(acc / 5))
        print(f"  Level {lvl} ({level_names.get(lvl, '?')}): "
              f"{d['correct']}/{d['total']} = {acc:5.1f}%  [{bar}]")
        for cat, cd in sorted(d["cats"].items()):
            cacc = cd["correct"] / cd["total"] * 100
            print(f"      {cat:20s} {cd['correct']}/{cd['total']} = {cacc:5.1f}%")

    overall_acc = overall_correct / total * 100
    print("-" * 70)
    print(f"  OVERALL: {overall_correct}/{total} = {overall_acc:.1f}%")
    print("=" * 70)

    # Save results
    out = {
        "model": "Qwen2.5-3B",
        "device": "cpu",
        "total_problems": total,
        "overall_correct": overall_correct,
        "overall_accuracy": overall_acc,
        "by_level": {str(k): v for k, v in by_level.items()},
        "results": [asdict(r) for r in results],
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {RESULTS_PATH}")
    return overall_acc


def main():
    ap = argparse.ArgumentParser(description="Qwen2.5-3B math stress test")
    ap.add_argument("--problems-per-level", type=int, default=None,
                    help="Limit problems per difficulty level")
    ap.add_argument("--level", type=int, default=None, choices=[1, 2, 3, 4, 5, 6],
                    help="Run only one difficulty level")
    args = ap.parse_args()
    run_stress_test(problems_per_level=args.problems_per_level,
                    level_filter=args.level)


if __name__ == "__main__":
    main()
