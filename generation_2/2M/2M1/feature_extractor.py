#!/usr/bin/env python3
"""
2M1 feature extractor: Qwen text answer → real I7 Lancius feature vector.

Uses the actual I7 verification machinery from tools/prm/verifier5.py:

    check(algo, params, steps, rep, struct)   → real measurements
    row_features_i6(algo, chk, step_idx)       → 65-dim sparse features
    + coord 58 = family_id                     → I7 extension (8 families)

Pipeline:
    Qwen text answer
        → extract the CLAIMED final answer from text (last number in the
          final-answer segment; intermediate/working numbers do not count)
        → match problem to an Algorithm (ALGORITHMS)
        → build expected parameters (params) for THIS problem: explicit
          params, a KNOWN_PROBLEMS entry, or the deterministic parser
          parse_params_from_problem().  There is deliberately NO random
          fallback instance: an unparseable problem fails closed below.
        → get canonical steps from algorithm
        → build synthetic rep (answer-only contract):
            claimed == an acceptable final value  → all steps exact (+1 row)
            claimed is a wrong number             → final step wrong (-0.5 row)
            no number / unverifiable algorithm /
            unparseable problem                   → all missing, structure
                                                    unverified (0.0 undecidable row)
          An intermediate step value (e.g. 48 mod 18 = 12) is NOT an
          acceptable final answer and is judged wrong.
        → check(algo, params, steps, rep, struct)  → chk (real measurements)
        → row_features_i6(algo, chk, step_idx=-1)  → 64-dim sparse features
        → set coord 58 = I7 family_id of the ALGORITHM's family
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
PRM_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "tools", "prm")
if PRM_DIR not in sys.path:
    sys.path.insert(0, PRM_DIR)

from algos import ALGORITHMS, Algorithm, _sqrtq  # noqa: E402
import verifier5 as V  # noqa: E402

FEAT_DIM = 65

# I7 uses 8 families (vs verifier5's 4). Coord 58 holds the family ID.
# ORDER MATTERS: this must match generation_1/I7/gen_data_i7.py, which wrote
# the corpus.  (It was previously alphabetical here, which silently mislabeled
# 6 of 8 families in coord 58; the models happen to ignore coord 58, which is
# why the bug was invisible in accuracy numbers.)
I7_FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
               "probability", "combinatorics", "geometry", "logic"]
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
    "matrix_det_2x2": ["determinant", "det of", "det of 2x2", "matrix determinant"],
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
    # Polynomial-vector zero problems (2M8 local pseudo-algorithm, below):
    # <p(t), q(t)> = 0 at a common rational root t.
    "poly_vector_create": ["create a", "create", "construct",
                         "new vector", "your own", "make a vector"],
    "poly_vector_zero": ["vector <", "vector<", "entire vector",
                         "zero vector", "zeroes at", "zero at"],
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
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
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

# --- C accelerator for the sparse predicate core (optional, exact) ---
# The Python verifier5.check()+row_features_i6() path computes relative
# errors/logs/signs for every step and keeps 7 bits.  feature_accel.so
# computes those bits directly in C with exact rational equality.
# Falls back to the Python path silently if absent/unusable; disable
# with LANCiUS_NO_ACCEL=1 (used by equivalence/benchmark tests).
import ctypes as _ctypes  # noqa: E402

_ACCEL = None
if not os.environ.get("LANCiUS_NO_ACCEL"):
    try:
        _lib = _ctypes.CDLL(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "feature_accel.so"))
        _lib.lancius_sparse_predicates.argtypes = [
            _ctypes.POINTER(_ctypes.c_longlong), _ctypes.POINTER(_ctypes.c_longlong),
            _ctypes.c_size_t,
            _ctypes.POINTER(_ctypes.c_longlong), _ctypes.POINTER(_ctypes.c_longlong),
            _ctypes.POINTER(_ctypes.c_ubyte),
            _ctypes.c_int, _ctypes.c_long, _ctypes.POINTER(_ctypes.c_double),
        ]
        _lib.lancius_sparse_predicates.restype = _ctypes.c_int
        _ACCEL = _lib
    except Exception:  # noqa: BLE001
        _ACCEL = None


_STEPS_CACHE: dict = {}
_PROBE_CACHE: dict = {}


def _steps_for(algo, params):
    """Canonical steps with memoization (steps are pure functions of
    params; callers never mutate the returned list)."""
    try:
        key = (algo.name, tuple(sorted((k, repr(v)) for k, v in params.items())))
    except Exception:  # noqa: BLE001
        return algo._steps(params)
    hit = _STEPS_CACHE.get(key)
    if hit is None:
        hit = algo._steps(params)
        if len(_STEPS_CACHE) > 512:
            _STEPS_CACHE.clear()
        _STEPS_CACHE[key] = hit
    return hit


# --- Full C extraction path (feature_full.c) ---
# lancius_extract_features mirrors this module's whole pipeline for
# step_idx=-1 (KNOWN table / parser / steps / acceptable finals /
# normalization) in C.  Used when params come from KNOWN_PROBLEMS or
# are absent; explicit custom params and step_idx != -1 keep the
# Python path below.  Disable with LANCiUS_NO_FULLC=1.
_FULLC = None
if not os.environ.get("LANCiUS_NO_FULLC"):
    try:
        _flib = _ctypes.CDLL(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "feature_full.so"))
        _flib.lancius_extract_features.argtypes = [
            _ctypes.c_char_p, _ctypes.c_char_p, _ctypes.c_int,
            _ctypes.POINTER(_ctypes.c_double),
            _ctypes.POINTER(_ctypes.c_double),
            _ctypes.POINTER(_ctypes.c_double),
        ]
        _flib.lancius_extract_features.restype = _ctypes.c_int
        _FULLC = _flib
    except Exception:  # noqa: BLE001
        _FULLC = None


def _params_are_known(problem, algo_name, params) -> bool:
    entry = KNOWN_PROBLEMS.get(problem) if problem else None
    if entry is None:
        return False
    if algo_name is not None and entry[0] != algo_name:
        return False
    return entry[1] == params


def _sparse_row(algo, params, steps, rep, struct, step_idx):
    """Sparse I6 row via C accel when available, else verifier5 (exact)."""
    if _ACCEL is not None:
        try:
            n = len(steps)
            sn = (_ctypes.c_longlong * n)()
            sdv = (_ctypes.c_longlong * n)()
            rn = (_ctypes.c_longlong * n)()
            rd = (_ctypes.c_longlong * n)()
            rp = (_ctypes.c_ubyte * n)()
            ok = True
            for i, s in enumerate(steps):
                v = F(s["value"])
                if abs(v.numerator) > 2**62 or v.denominator > 2**62:
                    ok = False
                    break
                sn[i] = v.numerator
                sdv[i] = v.denominator
            if ok:
                for i in range(n):
                    g = rep[i] if i < len(rep) else None
                    if g is None:
                        rp[i] = 0
                        rn[i] = 0
                        rd[i] = 1
                    else:
                        gv = F(g)
                        if abs(gv.numerator) > 2**62 or gv.denominator > 2**62:
                            ok = False
                            break
                        rp[i] = 1
                        rn[i] = gv.numerator
                        rd[i] = gv.denominator
            if ok:
                struct_ok = 1
                for k in algo.structure_keys:
                    if k not in struct or V._struct_val(struct[k]) != V._struct_val(params[k]):
                        struct_ok = 0
                        break
                out = ( _ctypes.c_double * FEAT_DIM)()
                rc = _ACCEL.lancius_sparse_predicates(
                    sn, sdv, n, rn, rd, rp, struct_ok,
                    _ctypes.c_long(step_idx), out)
                if rc == 0:
                    return [float(out[i]) for i in range(FEAT_DIM)]
        except Exception:  # noqa: BLE001 - accel is an optimization only
            pass
    chk = V.check(algo, params, steps, rep, struct)
    return V.row_features_i6(algo, chk, step_idx)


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


def _decimal_rat(tok: str) -> Optional[F]:
    """Exact Fraction for [+-]?(digits[.digits]|.digits), or None."""
    neg = tok.startswith("-")
    t = tok.lstrip("+-")
    if "." in t:
        ip, fp = t.split(".", 1)
        if not (ip.isdigit() or ip == "") or not (fp.isdigit() or fp == ""):
            return None
        if ip == "" and fp == "":
            return None
        num = int(ip or 0) * (10 ** len(fp)) + int(fp or 0)
        den = 10 ** len(fp)
    else:
        if not t.isdigit():
            return None
        num, den = int(t), 1
    return F(-num if neg else num, den)


_GRAMMAR_RE = re.compile(
    r"(?:[A-Za-z]{1,12}\s*=\s*)?"
    r"(?P<num>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:/\d+)?)"
    r"\s*(?P<suffix>%|[A-Za-z]{1,6}\.?)?")


def _grammar_claimed(seg: str) -> Optional[F]:
    """Formal answer grammar: an optionally labelled lone number
    (``x = 5``, ``5``, ``37.5%``, ``1/2 m``) consuming the whole
    segment. Returns the exact value, or None (caller falls back to
    the last-number heuristic). Digit cap keeps Python/C parity:
    both refuse grammar acceptance beyond 30 significant digits."""
    s = (seg or "").strip()
    if s.endswith("."):
        s = s[:-1].strip()
    m = _GRAMMAR_RE.fullmatch(s)
    if not m:
        return None
    tok = m.group("num")
    digits = sum(ch.isdigit() for ch in tok)
    if digits > 30:
        return None
    if "/" in tok:
        num_s, den_s = tok.split("/", 1)
        den = int(den_s)
        if den == 0:
            return None
        base = _decimal_rat(num_s)
        if base is None:
            return None
        val = base / den
    else:
        val = _decimal_rat(tok)
        if val is None:
            return None
    if m.group("suffix") == "%":
        val = val / 100
    return val


def claimed_final_number(candidate: str) -> Optional[F]:
    """Extract the number the candidate CLAIMS as its final answer.

    The candidate is the CU's final-answer text (callers pass the substring
    after "Final answer:"), but be liberal: if a "Final answer:" marker is
    present, only the segment after it (up to any "Confidence:" field) is
    considered.  Within that segment the LAST number is the claimed answer,
    so working/intermediate numbers earlier in the text never count.  This
    strictness is deliberate: "48 mod 18 = 12, answer 12" claims 12, and
    "18 mod 12 = 6; Final answer: 6" claims 6.
    """
    text = candidate or ""
    seg = text
    m = re.search(r"final\s+answer\s*:\s*", text, re.IGNORECASE)
    if m:
        seg = text[m.end():]
        seg = re.split(r"confidence\s*:", seg, flags=re.IGNORECASE)[0]
        seg = seg.splitlines()[0] if seg.splitlines() else seg
    g = _grammar_claimed(seg)
    if g is not None:
        return g
    numbers = extract_all_numbers(seg)
    return numbers[-1] if numbers else None


# Algorithms whose answer is a single number, mapped to the canonical step
# name(s) that hold the acceptable final value(s).  Anything not listed here
# (binomial_expand, chain_rule, difference_of_squares, gauss_2x2,
# perfect_square_trinomial, power_rule, product_rule, quotient_rule,
# substitution_system, sum_of_cubes) has an *expression* or *pair* answer:
# a lone number extracted from the candidate text cannot soundly verify it,
# so those algorithms are unverifiable in answer-only mode (undecidable row)
# rather than guessed at.
NUMERIC_FINAL_STEPS = {
    "arithmetic": ("sum",),
    "arithmetic_series": ("sum",),
    "definite_integral": ("value",),
    "dot_product_3d": ("dot",),
    "euclid_gcd": ("gcd",),
    "geometric_series": ("sum",),
    "linear_solve": ("solution",),
    "matrix_det_2x2": ("det",),
    "mod_pow_fast": ("result",),
    "quadratic_formula": ("x_plus", "x_minus"),
    "slope_from_points": ("slope", "intercept"),  # narrowed by problem text
    "poly_vector_zero": ("c1_plus", "c1_minus"),  # fallback; see intersection below
}


def acceptable_final_values(algo_name: Optional[str], steps: list[dict],
                            problem: str) -> Optional[set]:
    """Values that correctly answer THIS problem, or None if unverifiable.

    Only the named final step(s) count.  Intermediate step values are never
    acceptable: for gcd(48, 18) the steps are 12, 6, 0, 6 and only the
    "gcd" step (= 6) is acceptable -- 12 (first remainder) and 0 (last
    remainder) are wrong answers.
    """
    if algo_name == "poly_vector_zero":
        # Acceptable = rational roots COMMON to every component (the
        # vector is 0 only where all components vanish simultaneously).
        by_name = {s["name"]: F(s["value"]) for s in steps}
        sets = []
        for ci in (0, 1):
            s = {by_name.get(f"c{ci}_plus"), by_name.get(f"c{ci}_minus")}
            s.discard(None)
            if not s:
                return None
            sets.append(s)
        inter = sets[0] & sets[1]
        return inter or None
    if algo_name == "slope_from_points":
        want = "intercept" if "intercept" in (problem or "").lower() else "slope"
        names = (want,)
    else:
        names = NUMERIC_FINAL_STEPS.get(algo_name or "")
    if not names:
        return None
    by_name = {s["name"]: F(s["value"]) for s in steps}
    vals = {by_name[n] for n in names if n in by_name}
    return vals or None


def build_synthetic_rep(
    steps: list[dict],
    candidate: str,
    expected_final: F,
    acceptable: Optional[set] = None,
) -> list[Optional[F]]:
    """
    Build a synthetic reported-values list for check() (answer-only mode).

    Qwen 3B does not reliably output parseable step-by-step derivations, so
    correctness is decided from the CLAIMED final answer only:

      - claimed ∈ acceptable finals  → every step exact  (overall +1 row)
      - claimed is some other number → all steps exact except the final
        slot holds a wrong value     (overall -0.5 row: right structure,
        wrong result -- exactly the verifier5 "-0.5" defect class)
      - no claimed number, or acceptable is None (expression-answer
        algorithm)                   → every step missing (undecidable row)

    `expected_final` is retained for signature compatibility; acceptability
    is decided by `acceptable` (see acceptable_final_values).  When
    `acceptable` is not supplied by the caller it defaults to the single
    last-step value, i.e. {expected_final}.
    """
    if acceptable is None:
        acceptable = {F(expected_final)}
    claimed = claimed_final_number(candidate)
    if claimed is None or not acceptable:
        return [None] * len(steps)
    if claimed in acceptable:
        return [F(s["value"]) for s in steps]
    # Wrong final answer.  Force the final slot to a value that is NOT the
    # canonical final step value so check() records final_exact=0 even in
    # the corner case claimed == last step value but the last step is not
    # the acceptable answer (e.g. intercept offered as a slope).
    rep = [F(s["value"]) for s in steps]
    wrong = claimed
    if steps and wrong == F(steps[-1]["value"]):
        wrong = claimed + 1
    rep[-1] = wrong
    return rep


def _frac(token: str) -> F:
    token = re.sub(r"\s+", "", token).replace(",", "")
    if "/" in token:
        num, den = token.split("/", 1)
        return F(int(num), int(den))
    return F(token)


def parse_params_from_problem(problem: str, algo_name: Optional[str]) -> Optional[dict]:
    """Deterministically parse THIS problem's numbers into algorithm params.

    Returns None when the text does not match a supported pattern; callers
    must then fail closed (undecidable row), never substitute a random
    instance.  Only exact, unambiguous patterns are accepted.
    """
    text = (problem or "").strip()
    low = text.lower()
    try:
        if algo_name == "euclid_gcd":
            m = re.search(r"gcd.*?(-?\d+)\s*(?:and|,|/)\s*(-?\d+)", low)
            if not m:
                m = re.search(r"greatest common divisor.*?(-?\d+)\s*(?:and|,)\s*(-?\d+)", low)
            if m:
                return {"x": F(int(m.group(1))), "y": F(int(m.group(2)))}
        elif algo_name == "mod_pow_fast":
            m = re.search(r"(-?\d+)\s*(?:\^|\*\*)\s*(\d+)\s*(?:mod|%|\(mod)\s*\(?\s*(-?\d+)", low)
            if m:
                return {"base": F(int(m.group(1))), "exp": int(m.group(2)),
                        "mod": F(int(m.group(3)))}
        elif algo_name == "matrix_det_2x2":
            m = re.search(r"\[\[\s*(-?[\d/]+)\s*,\s*(-?[\d/]+)\s*\]\s*,\s*"
                          r"\[\s*(-?[\d/]+)\s*,\s*(-?[\d/]+)\s*\]\]", text)
            if m:
                a, b, c, d = (_frac(g) for g in m.groups())
                return {"a": a, "b": b, "c": c, "d": d}
        elif algo_name == "linear_solve":
            m = re.search(r"(-?\d+)\s*x\s*([+-])\s*(-?\d+)\s*=\s*(-?[\d/]+)", low)
            if m and int(m.group(1)) != 0:
                a = F(int(m.group(1)))
                b = F(int(m.group(3))) * (1 if m.group(2) == "+" else -1)
                c = _frac(m.group(4))
                return {"a": a, "b": b, "c": c, "x": (c - b) / a}
        elif algo_name == "quadratic_formula":
            m = re.search(r"=\s*0\s*$", low)
            lhs = low[:m.start()] if m else low
            ma = re.search(r"(-?\d*)\s*x\s*(?:\^2|\*\*2)", lhs)
            if ma:
                atok = ma.group(1)
                a = F(-1 if atok == "-" else (int(atok) if atok not in ("", "+") else 1))
                rest = lhs[ma.end():]
                mb = re.search(r"([+-]?)\s*(\d+)\s*x(?!\s*(?:\^|\*\*))", rest)
                mc = re.search(r"([+-])\s*(\d+)\s*$", rest)
                b = F(0)
                if mb:
                    b = F(int(mb.group(2))) * (-1 if mb.group(1) == "-" else 1)
                c = F(0)
                if mc:
                    c = F(int(mc.group(2))) * (-1 if mc.group(1) == "-" else 1)
                if a != 0:
                    return {"a": a, "b": b, "c": c}
        elif algo_name == "definite_integral":
            m = re.search(r"integral of\s+(?:(\d+)\s*)?x(?:\s*(?:\^|\*\*)\s*(\d+))?"
                          r"\s+from\s+(-?[\d/]+)\s+to\s+(-?[\d/]+)", low)
            if m:
                return {"a": F(int(m.group(1) or 1)),
                        "n": F(int(m.group(2) or 1)),
                        "lo": _frac(m.group(3)), "hi": _frac(m.group(4))}
        elif algo_name == "dot_product_3d":
            m = re.search(r"dot product of\s*\[([^\]]+)\]\s*and\s*\[([^\]]+)\]", low)
            if m:
                va = [_frac(t) for t in m.group(1).split(",")]
                vb = [_frac(t) for t in m.group(2).split(",")]
                if len(va) == 3 and len(vb) == 3:
                    return {"a1": va[0], "a2": va[1], "a3": va[2],
                            "b1": vb[0], "b2": vb[1], "b3": vb[2]}
        elif algo_name == "slope_from_points":
            m = re.search(r"slope from\s*\(([^)]+)\)\s*to\s*\(([^)]+)\)", low)
            if m:
                p1 = [_frac(t) for t in m.group(1).split(",")]
                p2 = [_frac(t) for t in m.group(2).split(",")]
                if len(p1) == 2 and len(p2) == 2 and p1[0] != p2[0]:
                    return {"x1": p1[0], "y1": p1[1], "x2": p2[0], "y2": p2[1]}
        elif algo_name == "poly_vector_create":
            m = re.search(
                r"\b[txu]\b\s*=\s*"
                r"([+-]?\s*\d+(?:\.\d+)?(?:\s*/\s*\d+)?)",
                text, re.IGNORECASE)
            if m:
                distinct = 1 if any(w in low for w in (
                    "not the same", "different", "distinct",
                    "not identical", "not be identical",
                    "not be the same", "unequal", "separate",
                    "not equal", "non-identical", "differ",
                    "scalar multiple", "proportional")) else 0
                return {"t0": _frac(m.group(1)), "distinct": distinct}
        elif algo_name == "poly_vector_zero":
            comps = _parse_poly_vector(text)
            if comps:
                return {"comps": comps}
        elif algo_name == "arithmetic":
            m = re.search(r"(-?[\d/]+)\s*([+-])\s*(-?[\d/]+)", text)
            if m:
                a = _frac(m.group(1))
                b = _frac(m.group(3)) * (1 if m.group(2) == "+" else -1)
                return {"a": a, "b": b, "c": a + b}
    except (ValueError, ZeroDivisionError):
        return None
    return None


def _parse_poly_vector(text: str):
    """Parse '<p(t), q(t)>' (exactly two expanded components, degree <= 2,
    integer/rational coefficients, variable t or x) into ((a,b,c),(a,b,c)).
    Anything else returns None (fail closed). Factored components such as
    '(t-5)(t+2)' are deliberately NOT parsed."""
    m = re.search(r"<([^<>]*)>", text)
    if not m:
        return None
    parts = [p.strip() for p in m.group(1).split(",")]
    if len(parts) != 2 or not all(parts):
        return None
    comps = []
    for part in parts:
        s = re.sub(r"\s+", "", part)
        terms = re.findall(r"[+-]?[^+-]+", s)
        if not terms or "".join(terms) != s:
            return None
        a = b = c = F(0)
        for term in terms:
            mm = re.fullmatch(r"([+-]?(?:\d+(?:/\d+)?)?)([tx])(?:\^2)?", term)
            if mm:
                coef_s = mm.group(1)
                power = 2 if term.endswith("^2") else 1
                coef = (F(1) if coef_s in ("", "+") else
                        F(-1) if coef_s == "-" else _frac(coef_s))
            elif re.fullmatch(r"[+-]?[\d/]+", term):
                coef, power = _frac(term), 0
            else:
                return None
            if power == 2:
                a += coef
            elif power == 1:
                b += coef
            else:
                c += coef
        comps.append((a, b, c))
    return tuple(comps)


def _steps_polyvec(p):
    out = []
    for i, (a, b, c) in enumerate(p["comps"]):
        if a == 0 and b == 0:
            raise ValueError("constant component has no root structure")
        disc = b * b - 4 * a * c
        sq = _sqrtq(disc)
        if a == 0:
            rp = rm = -c / b
        else:
            rp = (-b + sq) / (2 * a)
            rm = (-b - sq) / (2 * a)
        out += [{"name": f"c{i}_disc", "expr": "b^2-4ac", "value": disc},
                {"name": f"c{i}_plus", "expr": "root1", "value": rp},
                {"name": f"c{i}_minus", "expr": "root2", "value": rm}]
    return out


def _build_polyvec(rng):
    # Deterministic probe instance for the fail-closed step-count path;
    # params from this build are never used for verification.
    return {"comps": ((F(1), F(0), F(-4)), (F(1), F(-3), F(2)))}


# Local pseudo-algorithm (not part of the shared 20-algo library in
# tools/prm/algos.py): polynomial-vector zero problems from live chat.
ALGORITHMS.append(Algorithm(
    "poly_vector_zero", "algebra",
    "Vector <p(t), q(t)> of quadratics is 0 iff every component is 0; "
    "the acceptable t values are the rationals common to all components.",
    "1. Per component: discriminant, sqrt, both roots. "
    "2. Intersect the root sets across components.",
    _build_polyvec, _steps_polyvec, []))



class _PolyFail(Exception):
    pass


def _poly_mul(p, q):
    """Multiply (a,b,c) quadratics (coeffs of t^2, t, 1); fail above
    degree 2 with a nonzero high coefficient."""
    pd = [p[2], p[1], p[0]]  # ascending degree
    qd = [q[2], q[1], q[0]]
    r = [F(0)] * 5
    for i in range(3):
        for j in range(3):
            r[i + j] += pd[i] * qd[j]
    if r[3] != 0 or r[4] != 0:
        raise _PolyFail()
    return (r[2], r[1], r[0])


def _parse_poly_expr(s: str):
    """Parse a polynomial in t/x (factored or expanded, degree <= 2)
    into (a,b,c). Implicit multiplication allowed. Raises _PolyFail."""
    pos = [0]

    def peek():
        return s[pos[0]] if pos[0] < len(s) else ""

    def parse_expr():
        neg = False
        if peek() in ("+", "-"):
            neg = peek() == "-"
            pos[0] += 1
        acc = parse_term()
        if neg:
            acc = tuple(-a for a in acc)
        while peek() in ("+", "-"):
            sign = peek(); pos[0] += 1
            term = parse_term()
            acc = tuple(acc[i] + (term[i] if sign == "+" else -term[i]) for i in range(3))
        return acc

    def parse_term():
        acc = parse_factor()
        while True:
            c = peek()
            if c == "*":
                pos[0] += 1
                acc = _poly_mul(acc, parse_factor())
            elif c and (c.isdigit() or c in "tx("):
                acc = _poly_mul(acc, parse_factor())
            else:
                break
        return acc

    def parse_factor():
        c = peek()
        if c == "(":
            pos[0] += 1
            inner = parse_expr()
            if peek() != ")":
                raise _PolyFail()
            pos[0] += 1
            return parse_power(inner)
        if c in "tx":
            pos[0] += 1
            return parse_power((F(0), F(1), F(0)))
        m = re.match(r"\d+(?:\.\d*)?|\.\d+", s[pos[0]:])
        if not m:
            raise _PolyFail()
        tok = m.group(0)
        pos[0] += len(tok)
        val = _decimal_rat(tok)
        if val is None:
            raise _PolyFail()
        if peek() == "/":
            save = pos[0]
            pos[0] += 1
            m2 = re.match(r"\d+", s[pos[0]:])
            if not m2:
                pos[0] = save
            else:
                den = int(m2.group(0))
                if den == 0:
                    raise _PolyFail()
                val = val / den
                pos[0] += len(m2.group(0))
        return (F(0), F(0), val)

    def parse_power(base):
        if peek() == "^":
            pos[0] += 1
            if peek() not in "012":
                raise _PolyFail()
            e = int(peek()); pos[0] += 1
            if e == 0:
                return (F(0), F(0), F(1))
            if e == 1:
                return base
            return _poly_mul(base, base)
        return base

    out = parse_expr()
    if pos[0] != len(s):
        raise _PolyFail()
    return out


def _split_top_level(seg: str):
    parts, depth, cur = [], 0, []
    for ch in seg:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return None
        if ch == "," and depth == 0:
            parts.append("".join(cur)); cur = []
        else:
            cur.append(ch)
    if depth != 0:
        return None
    parts.append("".join(cur))
    return parts


def _parse_candidate_vector(candidate: str):
    """Parse a claimed 2-component polynomial vector from CU text.

    Searches bracketed <...> segments from last to first, then the
    unbracketed segment after the last 'Final answer:' marker.
    Returns ((a,b,c),(a,b,c)) or None (fail closed)."""
    text = candidate or ""
    segs = []
    for m in re.finditer(r"<([^<>]*)>", text):
        segs.append(m.group(1))
    seg_candidates = list(reversed(segs))
    fa = list(re.finditer(r"final\s+answer\s*:\s*", text, re.IGNORECASE))
    if fa:
        seg_candidates.append(text[fa[-1].end():])
    for seg in seg_candidates:
        parts = _split_top_level(re.sub(r"\s+", "", seg).lower())
        if not parts or len(parts) != 2:
            continue
        try:
            comps = tuple(_parse_poly_expr(part) for part in parts)
        except _PolyFail:
            continue
        return comps
    return None


def _poly_is_zero(c):
    return all(F(x) == 0 for x in c)


def _poly_proportional(c0, c1):
    """True iff c0 and c1 are nonzero scalar multiples (same projective
    class).  Zero components are proportional only to each other."""
    z0, z1 = _poly_is_zero(c0), _poly_is_zero(c1)
    if z0 or z1:
        return z0 and z1
    i = next(k for k, x in enumerate(c0) if F(x) != 0)
    k = F(c1[i]) / F(c0[i])
    return all(F(y) == k * F(x) for x, y in zip(c0, c1))


def _steps_polyvec_create(p):
    out = [{"name": "eval0", "expr": "p0(t0)", "value": F(0)},
           {"name": "eval1", "expr": "p1(t0)", "value": F(0)},
           {"name": "nonzero0", "expr": "p0 != 0", "value": F(0)},
           {"name": "nonzero1", "expr": "p1 != 0", "value": F(0)}]
    if p.get("distinct"):
        out.append({"name": "distinct",
                    "expr": "p0, p1 not scalar multiples", "value": F(0)})
    return out


def _build_polyvec_create(rng):
    return {"t0": F(5), "distinct": 0}


ALGORITHMS.append(Algorithm(
    "poly_vector_create", "algebra",
    "Created vector <p(t), q(t)> with nonzero components must vanish at "
    "the prescribed t0: every component evaluates to 0 at t0 and is a "
    "nonzero polynomial (and, when the prompt requires distinct "
    "components, the two are not scalar multiples of each other).",
    "1. Parse the created vector (factored or expanded). "
    "2. Evaluate each component at t0; all must be 0. "
    "3. Both components must be nonzero; when distinctness is required "
    "they must not be scalar multiples of each other.",
    _build_polyvec_create, _steps_polyvec_create, []))


class _FixedRng:
    """Deterministic stub RNG used ONLY to learn an algorithm's step count
    on the fail-closed path (params themselves are discarded and withheld
    from check()).  It never supplies verification parameters."""

    def randint(self, a, b):
        return a

    def choice(self, seq):
        return seq[0]

    def random(self):
        return 0.0

    def shuffle(self, seq):
        return None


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
        2. Build expected parameters for THIS problem (explicit params,
           KNOWN_PROBLEMS, or parse_params_from_problem; else fail closed)
        3. Get canonical steps from algorithm
        4. Extract the claimed final answer from candidate text
        5. Build synthetic rep under the answer-only contract (see
           build_synthetic_rep): correct final → exact, wrong final →
           final-wrong, no claim / unverifiable / unparseable → missing
        6. Assert structure from params ({} when unverifiable)
        7. check(algo, params, steps, rep, struct) → real measurements
        8. row_features_i6(algo, chk, step_idx) → sparse features
        9. Set coord 58 = I7 family_id of the ALGORITHM's family
        10. Pinned z-score + clamp at 8

    Returns:
        65-dim np.ndarray (float64) ready for lancius --input.
    """
    # Full C path (step_idx=-1 only; KNOWN/absent params only).
    if (_FULLC is not None and step_idx == -1
            and (params is None or _params_are_known(problem, algo_name, params))):
        try:
            out = (_ctypes.c_double * FEAT_DIM)()
            rc = _FULLC.lancius_extract_features(
                problem.encode("utf-8"), candidate.encode("utf-8"),
                _ctypes.c_int(I7_FAM_ID.get(family, 0)),
                MU.ctypes.data_as(_ctypes.POINTER(_ctypes.c_double)),
                SD.ctypes.data_as(_ctypes.POINTER(_ctypes.c_double)),
                out)
            if rc == 0:
                return np.array([out[i] for i in range(FEAT_DIM)],
                                dtype=np.float64)
        except Exception:  # noqa: BLE001 - fall through to Python path
            pass
    vec = np.zeros(FEAT_DIM, dtype=np.float64)

    # --- Step 1: match algorithm ---
    if algo_name is None:
        algo_name = match_algorithm(problem)

    # --- Step 2: get algorithm ---
    algo = None
    for a in ALGORITHMS:
        if a.name == algo_name:
            algo = a
            break

    # Coord 58 always carries the I7 corpus family id.  The algorithm's own
    # family is authoritative when known; the caller-supplied family is only
    # a fallback for the no-algorithm case.
    fam_for_vec = (algo.family if algo is not None else family) or family
    vec[58] = float(I7_FAM_ID.get(fam_for_vec, I7_FAM_ID.get(family, 0)))

    if algo is None:
        # No matching algorithm: fail closed as an undecidable overall row
        # (coord 55 set by hand below via sparse pattern).  The trained
        # verifier maps undecidable+struct-invalid rows to verdict 0.0,
        # which the AFDE gate (>= +0.8) rejects.  Never fabricate params.
        vec[59] = 1.0  # overall row
        vec[55] = 1.0  # undecidable
        vec[61] = 1.0  # local-step fallback, matches row_features_i6(-1)
        return normalize(vec)

    # --- Step 3: build parameters for this problem ---
    if params is None:
        known = KNOWN_PROBLEMS.get(problem)
        if known is not None and known[0] == algo_name:
            params = known[1]
        else:
            params = parse_params_from_problem(problem, algo_name)

    if params is None:
        # Unparseable problem: FAIL CLOSED.  (Previously this branch built a
        # fixed-seed RANDOM instance of the algorithm and verified the user
        # against somebody else's problem -- e.g. "gcd of 36 and 24" was
        # checked against gcd(30, 315).)  Encode via the real check()
        # machinery with every step missing and no asserted structure,
        # which row_features_i6 turns into the undecidable pattern.
        try:
            if algo.name in _PROBE_CACHE:
                probe_params, steps = _PROBE_CACHE[algo.name]
            else:
                probe_params, steps = algo.build(_FixedRng())
                _PROBE_CACHE[algo.name] = (probe_params, steps)
        except Exception:  # noqa: BLE001
            vec[59] = 1.0
            vec[55] = 1.0
            vec[61] = 1.0
            return normalize(vec)
        rep = [None] * len(steps)
        sparse = _sparse_row(algo, probe_params, steps, rep, {}, step_idx)
        for i in range(FEAT_DIM):
            vec[i] = float(sparse[i])
        vec[58] = float(I7_FAM_ID.get(fam_for_vec, 0))
        return normalize(vec)

    # --- Step 4: get canonical steps (cached; pure function of params) ---
    try:
        steps = _steps_for(algo, params)
    except Exception:  # noqa: BLE001  (e.g. non-perfect-square discriminant)
        vec[59] = 1.0
        vec[55] = 1.0
        vec[61] = 1.0
        return normalize(vec)

    # --- Step 5: acceptable final answer values for this problem ---
    expected_final = F(steps[-1]["value"])
    acceptable = acceptable_final_values(algo_name, steps, problem)

    # --- Step 6: build synthetic rep (answer-only contract) ---
    rep = build_synthetic_rep(steps, candidate, expected_final, acceptable)

    # --- Step 7: assert structure (withheld when unverifiable) ---
    if acceptable is None:
        rep = [None] * len(steps)
        struct = {}
    else:
        struct = {k: params[k] for k in algo.structure_keys if k in params}

    # --- Step 7b: construction-checker rep (poly_vector_create) ---
    # The candidate is a created object, not a number: rep entries are
    # the exact evaluations of its components at t0 (expected 0), a
    # nonzero flag per component (0 when the component is a nonzero
    # polynomial), and a distinctness slot when required (0 when the two
    # components are not scalar multiples of each other).  Unparseable
    # candidate vectors keep the all-missing rep from Step 7 (fail closed).
    if algo_name == "poly_vector_create" and params is not None:
        comps = _parse_candidate_vector(candidate)
        if comps is not None:
            t0 = F(params["t0"])
            rep = [a * t0 * t0 + b * t0 + c for (a, b, c) in comps]
            rep.append(F(0) if not _poly_is_zero(comps[0]) else F(1))
            rep.append(F(0) if not _poly_is_zero(comps[1]) else F(1))
            if params.get("distinct"):
                rep.append(F(0) if not _poly_proportional(comps[0], comps[1])
                           else F(1))
            struct = {}

    # --- Step 8/9: sparse predicates (C-accelerated when available) ---
    sparse = _sparse_row(algo, params, steps, rep, struct, step_idx)
    for i in range(FEAT_DIM):
        vec[i] = float(sparse[i])

    # --- Step 10: I7 extension — family ID at coord 58 (algorithm family) ---
    vec[58] = float(I7_FAM_ID.get(fam_for_vec, I7_FAM_ID.get(family, 0)))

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
