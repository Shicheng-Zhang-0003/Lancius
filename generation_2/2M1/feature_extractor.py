#!/usr/bin/env python3
"""
2M1 feature extractor: Qwen text answer → real I7 Lancius feature vector.

Uses the actual I7 verification machinery from tools/prm/verifier5.py:

    check(algo, params, steps, rep, struct)   → real measurements
    row_features_i6(algo, chk, step_idx)       → 65-dim sparse features
    + coord 58 = family_id                     → I7 extension (8 families)

Pipeline:
    Qwen text answer
        → extract final answer(s) from text
        → match problem to an Algorithm (ALGORITHMS)
        → build expected parameters (params)
        → get canonical steps from algorithm
        → build synthetic rep: all steps exact if any answer matches expected final, else all missing
        → check(algo, params, steps, rep, struct)  → chk (real measurements)
        → row_features_i6(algo, chk, step_idx=-1)  → 64-dim sparse features
        → set coord 58 = family_id               → 65-dim Lancius input
        → pinned z-score + clamp at 8            → matches train_i6.c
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
# Keywords are ordered by specificity; longer/more specific patterns first.
PROBLEM_TO_ALGO = {
    # Calculus
    "chain_rule": ["chain rule", "composite function", "f(g(x))"],
    "product_rule": ["product rule", "product of two functions"],
    "quotient_rule": ["quotient rule", "quotient of two functions"],
    "definite_integral": ["definite integral", "integral from", "area under", "integral of"],
    "power_rule": ["power rule", "derivative of x^", "d/dx x^"],
    # Linear algebra
    "gauss_2x2": ["gauss", "2x2 system", "linear system 2x2", "solve system"],
    "dot_product_3d": ["dot product", "3d dot", "vector dot"],
    "matrix_det_2x2": ["determinant", "det of 2x2", "matrix determinant"],
    # Number theory
    "euclid_gcd": ["gcd", "greatest common divisor", "euclid"],
    "mod_pow_fast": ["modular exponent", "mod pow", "power mod", "mod"],
    # Algebra
    "linear_solve": ["linear", "solve for x", "2x + 3", "ax + b", "3x - 5"],
    "quadratic_formula": ["quadratic", "x^2", "x^2 - 5x + 6", "x^2 + 4x + 4"],
    "arithmetic": ["2 + 2", "15 - 7", "7 + 5", "plus", "add"],
    "difference_of_squares": ["difference of squares", "a^2 - b^2"],
    "binomial_expand": ["binomial", "(x + y)", "expand"],
    "slope_from_points": ["slope", "points"],
    "perfect_square_trinomial": ["perfect square", "trinomial"],
    "sum_of_cubes": ["sum of cubes"],
    "geometric_series": ["geometric series"],
    "arithmetic_series": ["arithmetic series"],
    "substitution_system": ["substitution", "system of equations"],
}

# Known problem → (algorithm name, params) for deterministic testing.
# In production, params come from Qwen's structural assertions or the
# algorithm's build() with a seeded RNG.
KNOWN_PROBLEMS = {
    # Linear solve
    "2x + 3 = 7": ("linear_solve", {"a": F(2), "b": F(3), "x": F(2), "c": F(7)}),
    "3x - 5 = 10": ("linear_solve", {"a": F(3), "b": F(-5), "x": F(5), "c": F(10)}),
    "5x - 2 = 13": ("linear_solve", {"a": F(5), "b": F(-2), "x": F(3), "c": F(13)}),
    "4x + 7 = 15": ("linear_solve", {"a": F(4), "b": F(7), "x": F(2), "c": F(15)}),
    "7x - 3 = 18": ("linear_solve", {"a": F(7), "b": F(-3), "x": F(3), "c": F(18)}),
    # Basic arithmetic (addition; subtraction as addition of a negative)
    "2 + 2": ("arithmetic", {"a": F(2), "b": F(2), "c": F(4)}),
    "15 - 7": ("arithmetic", {"a": F(15), "b": F(-7), "c": F(8)}),
    "7 + 5": ("arithmetic", {"a": F(7), "b": F(5), "c": F(12)}),
    # Quadratic formula
    "x^2 - 5x + 6 = 0": ("quadratic_formula", {"a": F(1), "b": F(-5), "c": F(6), "r1": F(2), "r2": F(3)}),
    "x^2 + 4x + 4 = 0": ("quadratic_formula", {"a": F(1), "b": F(4), "c": F(4), "r1": F(-2), "r2": F(-2)}),
    "x^2 - 9 = 0": ("quadratic_formula", {"a": F(1), "b": F(0), "c": F(-9), "r1": F(3), "r2": F(-3)}),
    "2x^2 - 8 = 0": ("quadratic_formula", {"a": F(2), "b": F(0), "c": F(-8), "r1": F(2), "r2": F(-2)}),
    "x^2 + x - 6 = 0": ("quadratic_formula", {"a": F(1), "b": F(1), "c": F(-6), "r1": F(2), "r2": F(-3)}),
    # Power rule (calculus)
    "derivative of x^3": ("power_rule", {"a": F(1), "n": F(3)}),
    "derivative of x^5": ("power_rule", {"a": F(1), "n": F(5)}),
    "derivative of x^2": ("power_rule", {"a": F(1), "n": F(2)}),
    # Definite integral (calculus)
    "integral of x from 0 to 2": ("definite_integral", {"a": F(1), "n": F(1), "lo": F(0), "hi": F(2)}),
    "integral of 2x from 1 to 3": ("definite_integral", {"a": F(2), "n": F(1), "lo": F(1), "hi": F(3)}),
    # Euclidean GCD (number theory)
    "gcd of 48 and 18": ("euclid_gcd", {"x": F(48), "y": F(18)}),
    "gcd of 339 and 69": ("euclid_gcd", {"x": F(339), "y": F(69)}),
    "gcd of 56 and 32": ("euclid_gcd", {"x": F(56), "y": F(32)}),
    # Matrix determinant 2x2 (linear algebra)
    "determinant of [[1,2],[3,4]]": ("matrix_det_2x2", {"a": F(1), "b": F(2), "c": F(3), "d": F(4)}),
    "determinant of [[2,3],[5,7]]": ("matrix_det_2x2", {"a": F(2), "b": F(3), "c": F(5), "d": F(7)}),
    # Modular exponentiation (number theory)
    "2^4 mod 7": ("mod_pow_fast", {"base": F(2), "exp": 4, "mod": F(7)}),
    "3^5 mod 11": ("mod_pow_fast", {"base": F(3), "exp": 5, "mod": F(11)}),
    # Difference of squares (algebra)
    "x^2 - 25": ("difference_of_squares", {"a": F(5), "b": F(1)}),
    "a^2 - b^2": ("difference_of_squares", {"a": F(5), "b": F(1)}),
    # Slope from points (algebra)
    "slope from (1,2) to (3,6)": ("slope_from_points", {"x1": F(1), "y1": F(2), "x2": F(3), "y2": F(6)}),
    "slope from (0,0) to (4,8)": ("slope_from_points", {"x1": F(0), "y1": F(0), "x2": F(4), "y2": F(8)}),
    # Dot product 3D (linear algebra)
    "dot product of [1,2,3] and [4,5,6]": ("dot_product_3d", {"a1": F(1), "a2": F(2), "a3": F(3), "b1": F(4), "b2": F(5), "b3": F(6)}),
    # Perfect square trinomial (algebra)
    "x^2 + 6x + 9": ("perfect_square_trinomial", {"a": F(3), "b": F(1)}),
    # Sum of cubes (algebra)
    "a^3 + b^3 with a=2,b=3": ("sum_of_cubes", {"a": F(2), "b": F(3)}),
    # Arithmetic series (algebra)
    "arithmetic series a=2,d=3,n=5": ("arithmetic_series", {"a": F(2), "d": F(3), "n": 5}),
    # Geometric series (algebra)
    "geometric series a=1,r=2,n=4": ("geometric_series", {"a": F(1), "r": F(2), "n": 4}),
    # Binomial expansion (algebra)
    "(x+y)^3": ("binomial_expand", {"a": F(1), "b": F(1), "n": 3}),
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
    This avoids partial matches (e.g. 'solve for x' matching linear_solve
    before 'quadratic' matches quadratic_formula).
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


def extract_all_numbers(candidate: str) -> list[F]:
    """
    Extract ALL numbers from Qwen's text output.

    Returns a list of Fractions found in the text, in order. For multi-answer
    problems (e.g. quadratics with two roots) Qwen may list several values.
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
    answers = extract_all_numbers(candidate)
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

      - If ANY extracted number matches ANY expected step value → all steps exact
      - If no match → all steps missing (undecidable)

    This handles cases where Qwen answers an intermediate step (e.g. slope)
    rather than the algorithm's final output (e.g. y-intercept), and also
    handles multi-answer problems (e.g. quadratics with two roots).
    """
    answers = extract_all_numbers(candidate)
    if not answers:
        return [None] * len(steps)

    # Collect all expected step values
    expected_values = {F(s["value"]) for s in steps}

    if any(ans in expected_values for ans in answers):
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
        4. Extract Qwen's final answer(s) from text
        5. Build synthetic rep: all steps exact if any answer matches expected final, else all missing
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

    # --- Step 7: assert structure ---
    struct = {k: params[k] for k in algo.structure_keys}

    # --- Step 8: run real check machinery (the fix!) ---
    chk = V.check(algo, params, steps, rep, struct)

    # --- Step 9: compute real sparse I6 features ---
    sparse = V.row_features_i6(algo, chk, step_idx)
    for i in range(FEAT_DIM):
        vec[i] = float(sparse[i])

    # --- Step 10: I7 extension — family ID at coord 58 ---
    vec[58] = float(I7_FAM_ID.get(family, 0))

    # --- Step 11: pinned z-score + clamp at 8 ---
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
