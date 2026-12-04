#!/usr/bin/env python3
"""
2M3 solve loop: Asymmetric FDE Cycle — Preliminary Qwen + ALU Gate.

Architecture:

    1. FETCH: Qwen preliminary solve → answer + self-reported confidence (0-1)
    2. EXECUTE: ALUs run one small verification pass (1 family × 8 clones)
    3. DECODE: Decision gate
       - Qwen conf ≥ θ AND ALU verdict ≥ +0.8 → ACCEPT (fast path)
       - Qwen conf < θ   → TRIGGER full 2M2 FDE cycle (plan + verify + revise)
       - Qwen conf ≥ θ AND ALU verdict < +0.8 → TRIGGER full 2M2 FDE cycle
    4. WRITEBACK: Return accepted or revised answer

ALUs run exactly once per problem (one small pass), never per instruction.
The expensive 2M2 FDE cycle only fires when Qwen is uncertain or ALU disagrees.

Usage:
    python3 generation_2/2M3/solve.py                    # built-in demo set
    python3 generation_2/2M3/solve.py --problem "2x + 3 = 7"
    python3 generation_2/2M3/solve.py --list-algos
    python3 generation_2/2M3/solve.py --threshold 0.8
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
REPO = os.path.dirname(os.path.dirname(HERE))
GEN2 = os.path.dirname(HERE)

sys.path.insert(0, os.path.join(HERE, "scripts"))
sys.path.insert(0, os.path.join(GEN2, "2M2", "scripts"))
sys.path.insert(0, os.path.join(GEN2, "2M1"))

import qwen_cu  # noqa: E402
from feature_extractor import KNOWN_PROBLEMS, extract_features, save_vector  # noqa: E402
from algos import ALGORITHMS  # noqa: E402
import importlib.util  # noqa: E402

# Load 2M2's solve module explicitly (avoid self-import).
_2m2_solve_path = os.path.join(GEN2, "2M2", "solve.py")
_2m2_solve_spec = importlib.util.spec_from_file_location("solve2m2", _2m2_solve_path)
solve2m2 = importlib.util.module_from_spec(_2m2_solve_spec)
_2m2_solve_spec.loader.exec_module(solve2m2)  # noqa: E402

CPU = os.path.join(GEN2, "2M2", "bin", "cpu")
SOUND = 0.8
DEFAULT_THETA = 0.7
MAX_NEW_TOKENS = 128
PLAN_TOKENS = 16

# Algorithm -> verifier family.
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
    "clear derivation (at most 3 lines), then end with exactly two final lines: "
    "first 'Final answer: <answer>', then 'Confidence: <score>' where <score> "
    "is a number from 0.0 (completely unsure) to 1.0 (completely sure)."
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
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def resolve_canonical(problem: str) -> Optional[str]:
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
    stripped = [c.rstrip(" ?") for c in candidates]
    candidates.extend(stripped)
    keys = {_norm(key): key for key in KNOWN_PROBLEMS}
    for cand in candidates:
        if cand in keys:
            return keys[cand]
    matches = [(len(k), key) for k, key in keys.items() if k and k in text]
    if matches:
        return max(matches)[1]
    return None


def canonical_info(canonical: Optional[str]):
    if canonical is None or canonical not in KNOWN_PROBLEMS:
        return None, None, None
    algo_name, params = KNOWN_PROBLEMS[canonical]
    family = ALGO_FAMILY.get(algo_name, "algebra")
    return algo_name, params, family


def build_prefix(model, tokenizer, system_prompt: str):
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
    import torch
    prefix_ids, cache = prefix
    cont = user_msg + " \n狐狸assistant\n"
    cont_ids = tokenizer(cont, return_tensors="pt",
                         add_special_tokens=False).input_ids

    if cache is None:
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


def parse_confidence(text: str) -> Optional[float]:
    """Extract Qwen's self-reported confidence score (0.0-1.0)."""
    m = re.search(r"Confidence:\s*([0-9]*\.?[0-9]+)", text, re.IGNORECASE)
    if not m:
        return None
    try:
        val = float(m.group(1))
        if 0.0 <= val <= 1.0:
            return val
    except ValueError:
        pass
    return None


def final_answer_text(answer: str) -> str:
    match = re.search(r"Final answer:\s*(.+)", answer, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip().splitlines()[0]
    return answer.strip()


def verify_once(cpu: str, workdir: str, family: str, vec: np.ndarray):
    """Run ONE ALU verification pass (8 clones, median verdict).

    Returns (verdict, cpu_ms) or (None, None) on failure.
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
    m = re.search(
        r"VERIFYALL\s+verdict=([+-]?\d+(?:\.\d+)?)", output,
    )
    if not m:
        m = re.search(r"VERIFY\s+verdict=([+-]?\d+(?:\.\d+)?)", output)
    if not m:
        return None, None
    return float(m.group(1)), cpu_ms


def plan_families(model, tokenizer, prefix, problem: str, answer: str,
                  family_hint: Optional[str] = None):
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


def run_2m2_fde(model, tokenizer, solve_prefix, plan_prefix, cpu: str,
                workdir: str, problem: str, canonical: Optional[str],
                max_iters: int, max_new_tokens: int,
                no_revise: bool = False) -> dict:
    """Delegate to the full 2M2 solve/revise loop."""
    return solve2m2.solve_one(
        model, tokenizer, solve_prefix, plan_prefix, cpu,
        workdir, problem, canonical, max_iters, max_new_tokens,
        no_revise,
    )


def solve_one_afde(model, tokenizer, solve_prefix, plan_prefix, cpu: str,
                   workdir: str, problem: str, canonical: Optional[str],
                   theta: float = DEFAULT_THETA,
                   max_iters: int = 3,
                   max_new_tokens: int = MAX_NEW_TOKENS,
                   no_revise: bool = False) -> dict:
    t_total = time.time()
    trace = []
    algo_name, params, family_hint = canonical_info(canonical)
    calibrated = canonical is not None and algo_name is not None

    # --- FETCH: Qwen preliminary solve ---
    t_qwen = time.time()
    answer = generate(
        model, tokenizer, solve_prefix, f"Problem:\n{problem}",
        max_new_tokens,
    )
    t_qwen = time.time() - t_qwen

    candidate = final_answer_text(answer)
    confidence = parse_confidence(answer)
    conf_str = f"{confidence:.2f}" if confidence is not None else "n/a"
    print(f"  Qwen: {candidate[:80]}  conf={conf_str} ({t_qwen:.1f}s)")

    # --- EXECUTE: one small ALU pass ---
    # Pick family: home family if calibrated, else Qwen's plan hint.
    if family_hint:
        gate_family = family_hint
    else:
        families = plan_families(model, tokenizer, plan_prefix, problem,
                                 candidate, None)
        gate_family = families[0]

    if algo_name is not None and params is not None:
        vec = extract_features(canonical, candidate, gate_family,
                               algo_name, params)
    else:
        vec = extract_features(problem, candidate, gate_family)

    t_alu = time.time()
    verdict, alu_cpu_ms = verify_once(cpu, workdir, gate_family, vec)
    t_alu = time.time() - t_alu
    verdict_str = f"{verdict:+.3f}" if verdict is not None else "n/a"
    print(f"  ALU gate: {gate_family} verdict={verdict_str} "
          f"({t_alu:.1f}s, {alu_cpu_ms:.0f}ms CPU)")
    trace.append({"stage": "alu_gate", "family": gate_family,
                  "verdict": verdict, "cpu_ms": alu_cpu_ms})

    # --- DECODE: asymmetric gate ---
    conf_ok = (confidence is not None and confidence >= theta)
    alu_ok = (verdict is not None and verdict >= SOUND)

    if conf_ok and alu_ok:
        # Fast path: Qwen confident AND ALU agrees → accept immediately.
        accepted = True
        fde_triggered = False
        final_verdict = verdict
        final_answer = candidate
        conf_disp = f"{confidence:.2f}" if confidence is not None else "n/a"
        print(f"  GATE: ACCEPT (fast path: conf={conf_disp} ≥ θ={theta}, "
              f"verdict={verdict:+.3f} ≥ +0.8)")
    elif not conf_ok:
        # Qwen uncertain → full 2M2 FDE cycle.
        conf_disp = f"{confidence:.2f}" if confidence is not None else "n/a"
        print(f"  GATE: TRIGGER 2M2 FDE (conf={conf_disp} < θ={theta})")
        fde_result = run_2m2_fde(
            model, tokenizer, solve_prefix, plan_prefix, cpu,
            workdir, problem, canonical, max_iters, max_new_tokens,
            no_revise,
        )
        accepted = fde_result["accepted"]
        final_verdict = fde_result["verdict"]
        final_answer = fde_result["final"]
        fde_triggered = True
        trace.append({"stage": "2m2_fde", **fde_result})
    else:
        # Qwen confident but ALU disagrees → ALU caught an error → full FDE.
        conf_disp = f"{confidence:.2f}" if confidence is not None else "n/a"
        print(f"  GATE: TRIGGER 2M2 FDE (ALU verdict={verdict:+.3f} < +0.8 "
              f"despite conf={conf_disp} ≥ θ={theta})")
        fde_result = run_2m2_fde(
            model, tokenizer, solve_prefix, plan_prefix, cpu,
            workdir, problem, canonical, max_iters, max_new_tokens,
            no_revise,
        )
        accepted = fde_result["accepted"]
        final_verdict = fde_result["verdict"]
        final_answer = fde_result["final"]
        fde_triggered = True
        trace.append({"stage": "2m2_fde", **fde_result})

    elapsed = time.time() - t_total
    return {
        "problem": problem,
        "canonical": canonical,
        "qwen_answer": answer,
        "final": final_answer,
        "confidence": confidence,
        "gate_family": gate_family,
        "gate_verdict": verdict,
        "gate_verdict_str": verdict_str,
        "fde_triggered": fde_triggered,
        "accepted": accepted,
        "verdict": final_verdict,
        "trace": trace,
        "seconds": elapsed,
        "qwen_seconds": t_qwen,
        "alu_seconds": t_alu,
        "alu_cpu_ms": alu_cpu_ms,
    }


def list_algos() -> int:
    print("Supported I7 verifier algorithms (algorithm -> family):")
    for a in ALGORITHMS:
        fam = ALGO_FAMILY.get(a.name, "algebra")
        print(f"  {a.name:28s} -> {fam}")
    print(f"\nVerifier families: {', '.join(FAMILIES)}")
    print(f"Calibrated KNOWN_PROBLEMS: {len(KNOWN_PROBLEMS)} entries")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="2M3 Asymmetric FDE: Qwen preliminary + ALU gate")
    ap.add_argument("--problem", action="append", default=None,
                    help="problem text (repeatable; defaults to the demo set)")
    ap.add_argument("--canonical", default=None,
                    help="KNOWN_PROBLEMS key for feature extraction")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THETA,
                    help="confidence threshold θ (default 0.7)")
    ap.add_argument("--max-iters", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--dtype", default="float32",
                    choices=["auto", "float32", "bfloat16", "float16"])
    ap.add_argument("--no-revise", action="store_true",
                    help="single pass: no revision loop even on ALU disagreement")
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
        print(f"ERROR: build 2M2 first: make -C generation_2/2M2 "
              f"(missing {CPU})", file=sys.stderr)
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
    fast_path_count = 0
    fde_count = 0
    with tempfile.TemporaryDirectory(prefix="2m3_afde_") as workdir:
        for question, canonical, expected in problems:
            print(f"\nProblem: {question}")
            if canonical is None:
                print("  warning: no calibrated KNOWN_PROBLEMS match; "
                      "verdicts are unreliable")
            result = solve_one_afde(
                model, tokenizer, solve_prefix, plan_prefix, CPU,
                workdir, question, canonical, args.threshold,
                args.max_iters, args.max_new_tokens, args.no_revise,
            )
            if expected:
                answer = _norm(result["final"]).replace(" ", "")
                result["correct"] = any(
                    _norm(k).replace(" ", "") in answer for k in expected
                )
            if result["fde_triggered"]:
                fde_count += 1
            else:
                fast_path_count += 1
            print(f"  final: {result['final']}")
            verdict_s = (f"{result['verdict']:+.3f}"
                         if result["verdict"] is not None else "n/a")
            print(f"  verdict={verdict_s} "
                  f"accepted={result['accepted']} "
                  f"fde={'yes' if result['fde_triggered'] else 'no'} "
                  f"time={result['seconds']:.1f}s "
                  f"(Qwen={result['qwen_seconds']:.1f}s "
                  f"ALU={result['alu_seconds']:.1f}s "
                  f"CPU={result['alu_cpu_ms']:.0f}ms)")
            results.append(result)

    print("\n=== Summary ===")
    for result in results:
        status = "ACCEPT" if result["accepted"] else "REVISE"
        verdict = result["verdict"]
        verdict_s = f"{verdict:+.3f}" if verdict is not None else "n/a"
        path = "FAST" if not result["fde_triggered"] else "FDE"
        extra = ""
        if "correct" in result:
            extra = " correct" if result["correct"] else " WRONG"
        conf_disp = f"{result['confidence']:.2f}" if result["confidence"] is not None else "n/a"
        print(f"  {status:6s} [{path:4s}] verdict={verdict_s:>6s}{extra}  "
              f"conf={conf_disp:>4s}  "
              f"{result['problem']} -> {result['final'][:60]}")
    print(f"\nPath breakdown: {fast_path_count} fast-path, "
          f"{fde_count} full-FDE out of {len(results)} problems")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
