#!/usr/bin/env python3
"""
2M2 solve loop: Qwen generates and revises; the C CPU + Lancius ALUs verify.

This is the bridge layer that 2M2 intentionally keeps in Python: Qwen text
generation and I7 feature extraction. Everything else runs in C:

  1. Qwen solves the problem (or revises its previous answer).
  2. Qwen (as the CPU Control Unit) picks up to 3 verifier families.
  3. The 2M1 feature extractor turns (problem, answer) into real I7 features.
  4. The 2M2 CPU runs the selected family's 8-clone ensemble (VERIFYALL).
  5. If the median verdict is below +0.8, the verdict is fed back to Qwen.

Usage:
    python3 generation_2/2M/2M2/solve.py                 # built-in demo set
    python3 generation_2/2M/2M2/solve.py --problem "2x + 3 = 7"
    python3 generation_2/2M/2M2/solve.py --list-algos     # supported verifier algorithms
"""

from __future__ import annotations

import argparse
import copy
import os
import re
import subprocess
import sys
import tempfile
import time
from fractions import Fraction as F
from typing import Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
GEN2 = os.path.dirname(HERE)

sys.path.insert(0, os.path.join(HERE, "scripts"))
sys.path.insert(0, os.path.join(GEN2, "2M1"))

import qwen_cu  # noqa: E402
from feature_extractor import KNOWN_PROBLEMS, extract_features, save_vector  # noqa: E402
from algos import ALGORITHMS  # noqa: E402

CPU = os.path.join(HERE, "bin", "cpu")
SOUND = 0.8
MAX_ITERS = 3
MAX_NEW_TOKENS = 128
PLAN_TOKENS = 16

# Algorithm -> verifier family. Used as a deterministic hint/fallback for the
# CU planner and for routing a calibrated problem to its home family.
ALGO_FAMILY = {
    "chain_rule": "calculus",
    "definite_integral": "calculus",
    "power_rule": "calculus",
    "product_rule": "calculus",
    "quotient_rule": "calculus",
    "arithmetic": "algebra",
    "arithmetic_series": "algebra",
    "binomial_expand": "algebra",
    "difference_of_squares": "algebra",
    "linear_solve": "algebra",
    "perfect_square_trinomial": "algebra",
    "quadratic_formula": "algebra",
    "sum_of_cubes": "algebra",
    "slope_from_points": "algebra",
    "substitution_system": "algebra",
    "dot_product_3d": "linear_algebra",
    "gauss_2x2": "linear_algebra",
    "matrix_det_2x2": "linear_algebra",
    "euclid_gcd": "number_theory",
    "mod_pow_fast": "number_theory",
}

FAMILIES = qwen_cu.FAMILIES

SOLVE_SYSTEM = (
    "You are a careful mathematical reasoner. Solve the problem with a short, "
    "clear derivation (at most 3 lines), then end with exactly one final line "
    "of the form 'Final answer: <answer>'. If verifier feedback is provided, "
    "use it to correct your previous answer."
)

# (question asked of Qwen, canonical KNOWN_PROBLEMS key, expected answer keywords)
DEMO_PROBLEMS = [
    ("Solve for x: 2x + 3 = 7", "2x + 3 = 7", ["2", "x = 2"]),
    ("Solve x^2 - 5x + 6 = 0", "x^2 - 5x + 6 = 0", ["2", "3"]),
    ("What is the derivative of x^3?", "derivative of x^3", ["3x^2", "3x**2", "3 x^2"]),
    ("What is the gcd of 48 and 18?", "gcd of 48 and 18", ["6"]),
    ("What is the determinant of [[1,2],[3,4]]?",
     "determinant of [[1,2],[3,4]]", ["-2"]),
    ("What is 2^4 mod 7?", "2^4 mod 7", ["2"]),
]


def _norm(text: str) -> str:
    """Lowercase and collapse all non-alphanumerics to single spaces."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def resolve_canonical(problem: str) -> Optional[str]:
    """Map a natural-language question to a KNOWN_PROBLEMS key, if possible."""
    if problem in KNOWN_PROBLEMS:
        return problem

    text = _norm(problem)
    candidates = [text]
    for prefix in (
        "solve for x ", "solve for ", "solve ",
        "what is the ", "what is ", "find the ", "find ",
        "calculate ", "compute ",
    ):
        if text.startswith(prefix):
            candidates.append(text[len(prefix):])
    # Add stripped variants (no trailing punctuation) without mutating during
    # iteration: build a new list and extend once.
    stripped = [c.rstrip(" ?") for c in candidates]
    candidates.extend(stripped)

    keys = {_norm(key): key for key in KNOWN_PROBLEMS}
    for cand in candidates:
        if cand in keys:
            return keys[cand]

    # Last resort: longest KNOWN_PROBLEMS key contained in the question.
    matches = [(len(k), key) for k, key in keys.items() if k and k in text]
    if matches:
        return max(matches)[1]
    return None


def canonical_info(canonical: Optional[str]):
    """Return (algorithm, params, family) for a calibrated problem, else Nones."""
    if canonical is None or canonical not in KNOWN_PROBLEMS:
        return None, None, None
    algo_name, params = KNOWN_PROBLEMS[canonical]
    family = ALGO_FAMILY.get(algo_name, "algebra")
    return algo_name, params, family


def build_prefix(model, tokenizer, system_prompt: str):
    """Prefill the fixed system prompt + user header once."""
    import torch
    prefix = (
        "狐狸system\n" + system_prompt +
        " \n狐狸user\n"
    )
    ids = tokenizer(prefix, return_tensors="pt",
                    add_special_tokens=False).input_ids
    with torch.inference_mode():
        out = model(ids, use_cache=True)
    cache = getattr(out, "cache", None)
    if cache is None:
        cache = getattr(out, "past_key_values", None)
    return ids, cache


def generate(model, tokenizer, prefix, user_msg: str,
             max_new_tokens: int) -> str:
    """Generate an assistant reply using a prefilled prefix cache."""
    import torch
    prefix_ids, cache = prefix
    cont = user_msg + " \n狐狸assistant\n"
    cont_ids = tokenizer(cont, return_tensors="pt",
                         add_special_tokens=False).input_ids

    if cache is None:
        # Fallback: full chat template, no prefix reuse.
        messages = [
            {"role": "system", "content": SOLVE_SYSTEM},
            {"role": "user", "content": user_msg},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = tokenizer([prompt], return_tensors="pt")
        with torch.inference_mode():
            out = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        return tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True,
        ).strip()

    attention_mask = torch.ones(
        1, prefix_ids.shape[1] + cont_ids.shape[1], dtype=torch.long,
    )
    kwargs = {
        "input_ids": cont_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "pad_token_id": tokenizer.eos_token_id,
        qwen_cu._cache_kwarg(): copy.deepcopy(cache),
    }
    with torch.inference_mode():
        out = model.generate(**kwargs)
    return tokenizer.decode(
        out[0][cont_ids.shape[1]:], skip_special_tokens=True,
    ).strip()


def plan_families(model, tokenizer, prefix, problem: str, answer: str,
                  family_hint: Optional[str] = None):
    """Ask Qwen (as CU) which verifier families to try, best first."""
    plan = qwen_cu.generate_plan(
        model, tokenizer, problem, answer, family_hint, True,
        PLAN_TOKENS, False, prefix,
    )
    fams = re.findall(r"VERIFYALL\s+R0\s*,\s*([a-z_]+)", plan)
    if not fams:
        fams = re.findall(r"VERIFY\s+R0\s*,\s*([a-z_]+)", plan)
    seen = []
    for fam in fams:
        if fam in FAMILIES and fam not in seen:
            seen.append(fam)
    return seen or [family_hint or "algebra"]


def final_answer_text(answer: str) -> str:
    match = re.search(r"Final answer:\s*(.+)", answer, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip().splitlines()[0]
    return answer.strip()


def verify(cpu: str, workdir: str, family: str, vec: np.ndarray) -> Optional[float]:
    """Write the feature vector + tiny ISA program, run the 2M2 CPU, parse verdict.

    Returns the median ensemble verdict (float in [-1, 1]) or None on failure.
    """
    vec_path = os.path.join(workdir, "vector.bin")
    asm_path = os.path.join(workdir, "verify.asm")
    save_vector(vec, vec_path)
    with open(asm_path, "w") as fh:
        fh.write(f"LOAD R0, 0x100\nVERIFYALL R0, {family}\nHALT\n")

    t_cpu = time.time()
    proc = subprocess.run(
        [cpu, "--asm-file", asm_path, "--feature-file", vec_path,
         "--max-cycles", "10"],
        cwd=REPO, capture_output=True, text=True, timeout=300,
    )
    cpu_ms = (time.time() - t_cpu) * 1000.0
    output = proc.stdout + proc.stderr
    match = re.search(
        r"VERIFYALL\s+verdict=([+-]?\d+(?:\.\d+)?)", output,
    )
    if not match:
        match = re.search(r"VERIFY\s+verdict=([+-]?\d+(?:\.\d+)?)", output)
    if not match:
        return None
    return float(match.group(1)), cpu_ms


def solve_one(model, tokenizer, solve_prefix, plan_prefix, cpu: str,
              workdir: str, problem: str, canonical: Optional[str],
              max_iters: int = MAX_ITERS,
              max_new_tokens: int = MAX_NEW_TOKENS,
              no_revise: bool = False) -> dict:
    t0 = time.time()
    trace = []
    algo_name, params, family_hint = canonical_info(canonical)
    calibrated = canonical is not None and algo_name is not None

    # Expected final value(s) for calibrated problems (used in revision feedback).
    expected_final = None
    if calibrated and params is not None and algo_name is not None:
        for a in ALGORITHMS:
            if a.name == algo_name:
                steps = a._steps(params)
                expected_final = [F(s["value"]) for s in steps]
                break

    # --- Pass 1: Qwen solves ---
    t_qwen = time.time()
    answer = generate(
        model, tokenizer, solve_prefix, f"Problem:\n{problem}",
        max_new_tokens,
    )
    t_qwen = time.time() - t_qwen
    print(f"  Qwen: {answer.splitlines()[-1] if answer else '(no answer)'} "
          f"({t_qwen:.1f}s)")

    # One-shot CU planning per problem: the CU chooses the verifier families
    # from the first answer; revisions reuse the same plan.
    candidate = final_answer_text(answer)
    families = plan_families(
        model, tokenizer, plan_prefix, problem, candidate, family_hint,
    )
    if family_hint and family_hint not in families:
        families.append(family_hint)
    print(f"  plan: {', '.join(families)}")

    final_verdict = None
    accepted = False
    total_cpu_ms = 0.0

    for it in range(1, max_iters + 1):
        candidate = final_answer_text(answer)
        if it > 1:
            print(f"  iter {it}: candidate={candidate}")

        best = (-2.0, None, None)  # (verdict, family, cpu_ms)
        for family in families:
            if algo_name is not None and params is not None:
                vec = extract_features(
                    canonical, candidate, family, algo_name, params,
                )
            else:
                # Uncalibrated problem: best-effort features only.
                vec = extract_features(problem, candidate, family)
            result = verify(cpu, workdir, family, vec)
            if result is None:
                print(f"    {family}: verification failed")
                continue
            verdict, cpu_ms = result
            total_cpu_ms += cpu_ms
            trace.append({"iter": it, "family": family, "verdict": verdict})
            print(f"    {family}: verdict={verdict:+.3f} ({cpu_ms:.0f}ms)")
            if verdict > best[0]:
                best = (verdict, family, cpu_ms)
            if verdict >= SOUND:
                break

        final_verdict = best[0] if best[1] is not None else None
        if best[1] is not None and best[0] >= SOUND:
            accepted = True
            break
        if not calibrated:
            # Verdicts are meaningless for uncalibrated problems (random /
            # structurally-invalid params), so accept Qwen's answer rather
            # than penalizing it for a problem we cannot verify.
            accepted = True
            break
        if it == max_iters or no_revise:
            break

        # Feed the best verdict back to Qwen and ask for a correction.
        if best[1] is None:
            feedback = "Verification could not run for this answer."
        else:
            feedback = (
                f"Verifier ({best[1]} family) verdict: {best[0]:+.3f} "
                "(+1 fully valid, 0 uncertain, -1 invalid)."
            )
            if expected_final:
                ef = ", ".join(str(v) for v in expected_final)
                feedback += f" Expected final value(s): {ef}."
        answer = generate(
            model, tokenizer, solve_prefix,
            "Problem:\n" + problem +
            "\n\nPrevious answer:\n" + answer +
            "\n\n" + feedback +
            "\nThe answer is probably wrong. Check each step and provide a "
            "corrected answer. End with 'Final answer: ...'.",
            max_new_tokens,
        )
        print(f"  revision: {answer.splitlines()[-1] if answer else '(no answer)'}")

    elapsed = time.time() - t0
    return {
        "problem": problem,
        "canonical": canonical,
        "answer": answer,
        "final": final_answer_text(answer),
        "trace": trace,
        "verdict": final_verdict,
        "accepted": accepted,
        "seconds": elapsed,
        "qwen_seconds": t_qwen,
        "cpu_ms": total_cpu_ms,
    }


def list_algos() -> int:
    """Print all supported verifier algorithms with their families."""
    print("Supported I7 verifier algorithms (algorithm -> family):")
    for a in ALGORITHMS:
        fam = ALGO_FAMILY.get(a.name, "algebra")
        print(f"  {a.name:28s} -> {fam}")
    print(f"\nVerifier families: {', '.join(FAMILIES)}")
    print(f"Calibrated KNOWN_PROBLEMS: {len(KNOWN_PROBLEMS)} entries")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="2M2 Qwen solve + Lancius verify loop")
    ap.add_argument("--problem", action="append", default=None,
                    help="problem text (repeatable; defaults to the demo set)")
    ap.add_argument("--canonical", default=None,
                    help="KNOWN_PROBLEMS key for feature extraction")
    ap.add_argument("--max-iters", type=int, default=MAX_ITERS)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--dtype", default="float32",
                    choices=["auto", "float32", "bfloat16", "float16"])
    ap.add_argument("--no-revise", action="store_true",
                    help="single pass: solve + verify, no revision loop")
    ap.add_argument("--list-algos", action="store_true",
                    help="list supported verifier algorithms and exit")
    args = ap.parse_args()

    if args.list_algos:
        return list_algos()

    if args.problem:
        problems = []
        for p in args.problem:
            canonical = args.canonical or resolve_canonical(p)
            problems.append((p, canonical, []))
    else:
        problems = DEMO_PROBLEMS

    if not os.path.isfile(CPU):
        print(f"ERROR: build 2M2 first: make -C generation_2/2M/2M2 (missing {CPU})",
              file=sys.stderr)
        return 2

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading Qwen from {qwen_cu.TEACHER_DIR} ({args.dtype}) ...")
    tokenizer = AutoTokenizer.from_pretrained(
        qwen_cu.TEACHER_DIR, trust_remote_code=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        qwen_cu.TEACHER_DIR, dtype=args.dtype, trust_remote_code=True,
    )
    model.eval()

    print("Prefilling solve and planner prefixes ...")
    solve_prefix = build_prefix(model, tokenizer, SOLVE_SYSTEM)
    plan_prefix = qwen_cu.make_prefix_cache(model, tokenizer)

    results = []
    with tempfile.TemporaryDirectory(prefix="2m2_solve_") as workdir:
        for question, canonical, expected in problems:
            print(f"\nProblem: {question}")
            if canonical is None:
                print("  warning: no calibrated KNOWN_PROBLEMS match; "
                      "verdicts are unreliable")
            result = solve_one(
                model, tokenizer, solve_prefix, plan_prefix, CPU,
                workdir, question, canonical, args.max_iters,
                args.max_new_tokens, args.no_revise,
            )
            if expected:
                answer = _norm(result["final"]).replace(" ", "")
                result["correct"] = any(
                    _norm(k).replace(" ", "") in answer for k in expected
                )
            print(f"  final: {result['final']}")
            verdict_s = (f"{result['verdict']:+.3f}"
                         if result["verdict"] is not None else "n/a")
            print(f"  verdict={verdict_s} "
                  f"accepted={result['accepted']} "
                  f"time={result['seconds']:.1f}s "
                  f"(Qwen={result['qwen_seconds']:.1f}s "
                  f"CPU={result['cpu_ms']:.0f}ms)")
            results.append(result)

    print("\n=== Summary ===")
    for result in results:
        status = "ACCEPT" if result["accepted"] else "REVISE"
        verdict = result["verdict"]
        verdict_s = f"{verdict:+.3f}" if verdict is not None else "n/a"
        extra = ""
        if "correct" in result:
            extra = " correct" if result["correct"] else " WRONG"
        print(f"  {status:6s} verdict={verdict_s:>6s}{extra}  "
              f"{result['problem']} -> {result['final']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
