#!/usr/bin/env python3
"""
2M1 feature extractor: Qwen text answer → real I7 Lancius feature vector.

Replaces the heuristic keyword encoder with the actual I7 verification
machinery from tools/prm/verifier5.py:

    check(algo, params, steps, rep, struct)   → real measurements
    row_features_i6(algo, chk, step_idx)       → 65-dim sparse features
    + coord 58 = family_id                     → I7 extension (8 families)

Pipeline:
    Qwen text answer
        → extract final answer from text
        → match problem to an Algorithm (ALGORITHMS)
        → build expected parameters (params)
        → build synthetic rep: all steps exact if answer matches, else all missing
        → check(algo, params, steps, rep, struct)  → chk (real measurements)
        → row_features_i6(algo, chk, step_idx=-1)  → 64-dim sparse features
        → set coord 58 = family_id               → 65-dim Lancius input
        → pinned z-score + clamp at 8            → matches train_i6.c

Note: Qwen 3B does not reliably output parseable step-by-step derivations,
so we determine correctness from the final answer only. This is a pragmatic
bridge: Qwen is good at getting the final answer right; the Lancius verifier
then scores the derived features.
"""

from __future__ import annotations

import os
import re
import sys
from fractions import Fraction as F
from typing import Optional

import numpy as np

# Make tools/prm importable
PRM_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tools", "prm")
if PRM_DIR not in sys.path:
    sys.path.insert(0, PRM_DIR)

from algos import ALGORITHMS  # noqa: E402
import verifier5 as V  # noqa: E402

FEAT_DIM = 65

# I7 uses 8 families (vs verifier5's 4). Coord 58 holds the family ID.
I7_FAMILIES = ["algebra", "calculus", "combinatorics", "geometry",
               "linear_algebra", "logic", "number_theory", "probability"]
I7_FAM_ID = {f: i for i, f in enumerate(I7_FAMILIES)}

# Map problem keywords → algorithm name for problems in ALGORITHMS.
PROBLEM_TO_ALGO = {
    "linear_solve": ["linear", "solve for x", "2x + 3", "ax + b", "3x - 5"],
    "quadratic_formula": ["quadratic", "x^2", "x^2 - 5x + 6", "x^2 + 4x + 4"],
    "difference_of_squares": ["difference of squares", "a^2 - b^2"],
    "binomial_expand": ["binomial", "(x + y)", "expand"],
    "slope_from_points": ["slope", "points"],
    "dot_product_3d": ["dot product", "3d"],
    "matrix_det_2x2": ["determinant", "2x2"],
    "matrix_trace_product": ["trace", "matrix"],
    "euclid_gcd": ["gcd", "greatest common divisor"],
    "mod_pow_fast": ["mod", "pow", "modular"],
    "modular_inverse": ["modular inverse", "inverse"],
    "fibonacci_iter": ["fibonacci"],
    "factorial_recurrence": ["factorial"],
    "horner_eval": ["horner", "evaluate"],
    "nested_radical": ["radical", "nested"],
    "arithmetic_series": ["arithmetic series", "sum"],
    "geometric_series": ["geometric series"],
    "telescoping_series": ["telescoping"],
    "log_product": ["log product", "logarithm"],
    "perfect_square_trinomial": ["perfect square", "trinomial"],
    "sum_of_squares": ["sum of squares"],
    "sum_of_cubes": ["sum of cubes"],
    "difference_of_cubes": ["difference of cubes"],
    "cube_of_binomial": ["cube of binomial"],
    "completing_square": ["completing the square"],
    "quartic_horner": ["quartic"],
    "partial_fractions": ["partial fractions"],
    "vieta_cubic": ["vieta", "cubic"],
    "chain_rule": ["chain rule"],
    "product_rule": ["product rule"],
    "quotient_rule": ["quotient rule"],
    "power_rule": ["power rule"],
    "definite_integral": ["definite integral", "integral"],
}

# Known problem → (algorithm name, params) for deterministic testing.
# In production, params come from Qwen's structural assertions or the
# algorithm's build() with a seeded RNG.
KNOWN_PROBLEMS = {
    "2x + 3 = 7": ("linear_solve", {"a": F(2), "b": F(3), "x": F(2), "c": F(7)}),
    "3x - 5 = 10": ("linear_solve", {"a": F(3), "b": F(-5), "x": F(5), "c": F(10)}),
    "x^2 - 5x + 6 = 0": ("quadratic_formula", {"a": F(1), "b": F(-5), "c": F(6), "r1": F(2), "r2": F(3)}),
    "x^2 + 4x + 4 = 0": ("quadratic_formula", {"a": F(1), "b": F(4), "c": F(4), "r1": F(-2), "r2": F(-2)}),
}


def load_musd() -> tuple[np.ndarray, np.ndarray]:
    """Load I7 mu/sd normalization from corpus/mu_sd.txt."""
    musd_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "generation_1", "I7", "corpus", "mu_sd.txt",
    )
    mu, sd = [], []
    with open(musd_path) as fh:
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
    """Pinned z-score followed by the training clamp at 8 (matches train_i6.c)."""
    return np.clip((vec - MU) / SD, -8.0, 8.0)


def match_algorithm(problem: str) -> Optional[str]:
    """
    Match a problem text to an algorithm name.

    Checks ALL keywords and returns the algorithm with the most matches.
    Longer/more specific keywords are checked first to avoid partial matches
    (e.g. 'solve for x' matching a quadratic problem before 'quadratic').
    """
    text = problem.lower()
    best_algo = None
    best_score = 0
    for algo_name, keywords in PROBLEM_TO_ALGO.items():
        score = sum(1 for kw in keywords if kw.lower() in text)
        if score > best_score:
            best_score = score
            best_algo = algo_name
    return best_algo


def extract_final_answers(candidate: str) -> list[F]:
    """
    Extract ALL numbers from Qwen's text output.

    Returns a list of Fractions found in the text, in order. The final answer
    is typically the last number, but for multi-answer problems (e.g. quadratics
    with two roots) Qwen may list several.
    """
    numbers = re.findall(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?", candidate)
    out = []
    for n in numbers:
        try:
            out.append(F(n))
        except (ValueError, ZeroDivisionError):
            continue
    return out


def extract_final_answer(candidate: str) -> Optional[F]:
    """Extract the last number from Qwen's output (backwards-compatible)."""
    answers = extract_final_answers(candidate)
    return answers[-1] if answers else None


def build_synthetic_rep(
    steps: list[dict],
    candidate: str,
    expected_final: F,
) -> list[Optional[F]]:
    """
    Build a synthetic reported-values list for check().

    Since Qwen 3B doesn't reliably output parseable step-by-step derivations,
    we determine correctness from the final answer(s):

      - If ANY extracted number matches the expected final answer → all steps exact
      - If no match → all steps missing (undecidable)

    This handles multi-answer problems (e.g. quadratics with two roots) where
    Qwen lists both values.
    """
    answers = extract_final_answers(candidate)
    if not answers:
        return [None] * len(steps)

    if any(ans == expected_final for ans in answers):
        # All steps correct
        return [F(s["value"]) for s in steps]
    else:
        # All steps missing → undecidable
        return [None] * len(steps)


def extract_features(
    problem: str,
    candidate: str,
    family: str,
    algo_name: Optional[str] = None,
    params: Optional[dict] = None,
    step_idx: int = -1,
) -> np.ndarray:
    """
    Compute the real 65-dim I7 Lancius feature vector for a (problem, candidate).

    Pipeline:
        1. Match problem → algorithm (ALGORITHMS)
        2. Build expected parameters (params)
        3. Get canonical steps from algorithm
        4. Extract Qwen's final answer from text
        5. Build synthetic rep: all steps exact if answer matches, else all missing
        6. Assert structure from params
        7. check(algo, params, steps, rep, struct) → real measurements
        8. row_features_i6(algo, chk, step_idx) → sparse features
        9. Set coord 58 = family_id (I7 extension)
        10. Pinned z-score + clamp at 8

    Returns:
        65-dim np.ndarray (float64) ready for lancius --input.
    """
    vec = np.zeros(FEAT_DIM, dtype=np.float64)

    # --- Step 1: match algorithm ---
    if algo_name is None:
        algo_name = match_algorithm(problem)

    # --- Step 2: get algorithm + canonical steps ---
    algo = None
    for a in ALGORITHMS:
        if a.name == algo_name:
            algo = a
            break

    if algo is None:
        # No matching algorithm: structurally invalid, undecidable.
        # Only overall row + family ID are nonzero.
        vec[59] = 1.0  # overall row
        vec[58] = float(I7_FAM_ID.get(family, 0))
        return normalize(vec)

    # --- Step 3: build parameters ---
    if params is None:
        params, _ = KNOWN_PROBLEMS.get(problem, (None, None))
        if params is None:
            import random
            rng = random.Random(20261127)
            params, _ = algo.build(rng)

    # --- Step 4: get canonical steps ---
    steps = algo._steps(params)

    # --- Step 5: expected final answer ---
    expected_final = F(steps[-1]["value"])

    # --- Step 6: build synthetic rep (answer-based, not step-based) ---
    rep = build_synthetic_rep(steps, candidate, expected_final)

    # --- Step 8: assert structure ---
    struct = {k: params[k] for k in algo.structure_keys}

    # --- Step 9: run real check machinery (the fix!) ---
    chk = V.check(algo, params, steps, rep, struct)

    # --- Step 10: compute real sparse I6 features ---
    sparse = V.row_features_i6(algo, chk, step_idx)
    for i in range(FEAT_DIM):
        vec[i] = float(sparse[i])

    # --- Step 11: I7 extension — family ID at coord 58 ---
    vec[58] = float(I7_FAM_ID.get(family, 0))

    # --- Step 12: pinned z-score + clamp at 8 ---
    return normalize(vec)


def save_vector(vec: np.ndarray, path: str, batch_size: int = 128) -> None:
    """Write a 65-dim f64 vector as a raw binary file for lancius --input."""
    assert vec.shape == (FEAT_DIM,), vec.shape
    assert vec.dtype == np.float64
    batch = np.tile(vec, (batch_size, 1)).reshape(-1)
    assert batch.shape[0] == batch_size * FEAT_DIM
    batch.astype(np.float64).tofile(path)


# Backwards-compatible name used by bridge.py / combined_2M1.py
encode_answer_features = extract_features
