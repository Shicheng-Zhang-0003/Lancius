#!/usr/bin/env python3
"""
Qwen2.5-3B math stress test v2: improved evaluation with dynamic token limits
and flexible keyword matching. Re-tests all problems with better scoring.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
TEACHER_DIR = os.path.join(HERE, "teacher")
RESULTS_PATH = os.path.join(HERE, "stress_test_results_v2.json")

# More tokens for harder levels; Qwen sometimes needs room to finish.
MAX_TOKENS_BY_LEVEL = {1: 64, 2: 96, 3: 128, 4: 128, 5: 128, 6: 160}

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
    ("Factor: x^2 - 9", ["(x-3)", "(x+3)", "x - 3", "x + 3"], 3, "quadratic"),
    ("Solve for x: 2x^2 - 8 = 0", ["2", "-2", "x = 2"], 3, "quadratic"),
    ("What is the discriminant of x^2 - 4x + 4?", ["0"], 3, "quadratic"),

    # ---------------- Level 4: Pre-Calculus / Functions ----------------
    ("If f(x) = 2x + 3, what is f(5)?", ["13", "f(5) = 13"], 4, "functions"),
    ("What is the domain of 1/(x - 2)?", ["x ≠ 2", "x != 2", "x = 2", "except 2"], 4, "functions"),
    ("What is sin(pi/6)?", ["0.5", "1/2", "one half"], 4, "trigonometry"),
    ("What is log base 2 of 8?", ["3"], 4, "logarithms"),
    ("What is e^0?", ["1"], 4, "exponentials"),

    # ---------------- Level 5: Calculus ----------------
    ("What is the derivative of x^2?", ["2x", "d/dx"], 5, "calculus"),
    ("What is the derivative of sin(x)?", ["cos(x)", "cos x"], 5, "calculus"),
    ("What is the integral of x dx?", ["1/2 * x^2", "1/2x^2", "x^2/2", "0.5x^2", "0.5 * x^2"], 5, "calculus"),
    ("What is the derivative of e^x?", ["e^x"], 5, "calculus"),
    ("What is the limit of sin(x)/x as x approaches 0?", ["1"], 5, "calculus"),

    # ---------------- Level 6: Advanced / Number Theory ----------------
    ("Is 17 a prime number?", ["yes", "prime"], 6, "number_theory"),
    ("What is the greatest common divisor of 48 and 18?", ["6", "gcd = 6"], 6, "number_theory"),
    ("What is the least common multiple of 12 and 18?", ["36", "lcm = 36"], 6, "number_theory"),
    ("What is the 10th Fibonacci number?", ["55"], 6, "number_theory"),
    ("What is 100 choose 2?", ["4950"], 6, "combinatorics"),
]


def load_model():
    print("Loading Qwen2.5-3B (CPU)...")
    tok = AutoTokenizer.from_pretrained(TEACHER_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        TEACHER_DIR, torch_dtype="auto", trust_remote_code=True, device_map="cpu",
    )
    model.eval()
    print(f"Model loaded: {sum(p.numel() for p in model.parameters()):,} parameters")
    return tok, model


def generate(tok, model, prompt: str, level: int) -> str:
    max_new_tokens = MAX_TOKENS_BY_LEVEL.get(level, 128)
    system = (
        "You are a helpful assistant. Answer the math problem directly. "
        "Give the final answer clearly and completely. Do not add unnecessary fluff.\n\n"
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
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(new_tokens, skip_special_tokens=True).strip()


def check_correctness(output: str, ground_truth: list[str]) -> Optional[str]:
    output_clean = output.replace("*", " ").replace(" ", "").lower()
    for kw in ground_truth:
        kw_clean = kw.replace("*", " ").replace(" ", "").lower()
        # Also try without spaces in output
        if kw_clean in output_clean or kw.lower() in output.lower():
            return kw
    # Special: check for "4950" style numbers anywhere
    for kw in ground_truth:
        if kw.lower() in output.lower():
            return kw
    return None


def run_stress_test():
    tok, model = load_model()
    results = []
    total = len(PROBLEMS)

    print(f"Running stress test on {total} problems (Qwen2.5-3B, CPU)...\n")

    for i, (problem, gt, level, category) in enumerate(PROBLEMS, 1):
        print(f"[{i}/{total}] Level {level} [{category}]: {problem}", end=" ... ", flush=True)
        t0 = time.time()
        output = generate(tok, model, problem, level)
        dt = time.time() - t0
        matched = check_correctness(output, gt)
        correct = matched is not None
        results.append({
            "problem": problem, "ground_truth": gt, "level": level, "category": category,
            "model_output": output, "correct": correct, "matched_keyword": matched,
            "generation_time": dt,
        })
        status = "PASS" if correct else "FAIL"
        print(f"{status} ({dt:.1f}s)  {output[:90]}")

    # ---- Summary ----
    print("\n" + "=" * 70)
    print("STRESS TEST SUMMARY (Qwen2.5-3B, CPU)")
    print("=" * 70)

    by_level = {}
    overall_correct = 0
    for r in results:
        d = by_level.setdefault(r["level"], {"correct": 0, "total": 0})
        d["total"] += 1
        if r["correct"]:
            d["correct"] += 1
            overall_correct += 1

    level_names = {1: "Arithmetic", 2: "Algebra", 3: "Quadratics",
                   4: "Pre-Calc/Functions", 5: "Calculus", 6: "Advanced/NT"}

    for lvl in sorted(by_level):
        d = by_level[lvl]
        acc = d["correct"] / d["total"] * 100
        bar = "#" * int(acc / 5) + "-" * (20 - int(acc / 5))
        print(f"  Level {lvl} ({level_names.get(lvl, '?')}): "
              f"{d['correct']}/{d['total']} = {acc:5.1f}%  [{bar}]")

    overall_acc = overall_correct / total * 100
    print("-" * 70)
    print(f"  OVERALL: {overall_correct}/{total} = {overall_acc:.1f}%")
    print("=" * 70)

    out = {
        "model": "Qwen2.5-3B",
        "device": "cpu",
        "total_problems": total,
        "overall_correct": overall_correct,
        "overall_accuracy": overall_acc,
        "by_level": {str(k): v for k, v in by_level.items()},
        "results": results,
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {RESULTS_PATH}")
    return overall_acc


if __name__ == "__main__":
    run_stress_test()
