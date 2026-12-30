#!/usr/bin/env python3
"""Python vs C full-extraction parity for the poly_vector_create parser.

Runs the live 65-dim feature extractor twice on each instruction:
  - Python path (`FE._FULLC = None`), which calls the Python
    `parse_params_from_problem`;
  - C full path (`FE._FULLC` loaded from feature_full.so), which calls
    `parse_params` in feature_full.c.
Asserts the intended Python parse exactly matches (t0, distinct), the
two extracted feature vectors are bit-identical, and irrational / invalid
prompts fail closed on both paths.

Usage:
  python3 generation_2/2MC/2MC2/creation/scripts/check_parser_parity.py
Exit 0 on parity; 1 on mismatch or missing feature_full.so.
"""

from __future__ import annotations

import os
import sys
from fractions import Fraction as F

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import polyvec_common as C  # noqa: E402

FE = C.FE
FULL = FE._FULLC

CASES = [
    ("create a new vector which zeroes at t = 5/2", "5/2", 0),
    ("Create a new vector which zeroes at T = 5/2", "5/2", 0),
    ("create a vector zero at X = - 7/3", "-7/3", 0),
    ("create a vector zero at u = 5", "5", 0),
    ("create a vector zero at U = -1/4", "-1/4", 0),
    ("create a new vector which zeroes at t = 2.5", "5/2", 0),
    ("create a vector which zeroes at t = -1.5", "-3/2", 0),
    ("create a vector which zeroes at t = 0.25", "1/4", 0),
    ("create a new vector which zeroes at t = 5 / 2", "5/2", 0),
    ("create a new vector which zeroes at t = 100000/1000", "100", 0),
    ("create two distinct polynomials that zero at t = -3/2", "-3/2", 1),
    ("create two different polynomials zero at t = 1.5", "3/2", 1),
    ("create two unequal polynomials zero at t = 7/3", "7/3", 1),
    ("create two separate polynomials zero at t = -7/8", "-7/8", 1),
    ("create a vector zero at t = 7/8; the components must not be "
     "identical", "7/8", 1),
    ("create a vector zero at t = 7/8; the components must not be the "
     "same", "7/8", 1),
    ("create a new vector zero at t = 11/9; non-identical components",
     "11/9", 1),
    # corrected-contract wording: nonzero components, not scalar multiples
    ("create a new vector of two distinct nonzero polynomials which zeroes "
     "at t = 5/2; the components must not be scalar multiples of each "
     "other", "5/2", 1),
    ("create a new vector of two nonzero polynomials which zeroes at "
     "t = 5/2", "5/2", 0),
    ("create a new vector zero at t = 5/4; the components must be nonzero "
     "and not scalar multiples of each other", "5/4", 1),
    ("create two nonzero polynomials zero at t = 0.0, not scalar multiples "
     "of each other", "0", 1),
]

# Zero-component, scalar-multiple and zero-zero candidates: the C and Python
# extractors must agree on every raw feature, including final_exact (53) and
# any_wrong (57), for both d=1 and d=0 prompts.
CAND_CASES = [
    ("create two distinct polynomials that zero at t = 5/2", "5/2", 1,
     "Final answer: <2*t-5, 2*t^2-5*t>"),
    ("create two distinct polynomials that zero at t = 5/2", "5/2", 1,
     "Final answer: <0, 2*t-5>"),
    ("create two distinct polynomials that zero at t = 5/2", "5/2", 1,
     "Final answer: <2*t-5, 0>"),
    ("create two distinct polynomials that zero at t = 5/2", "5/2", 1,
     "Final answer: <0, 0>"),
    ("create two distinct polynomials that zero at t = 5/2", "5/2", 1,
     "Final answer: <2*t-5, 4*t-10>"),
    ("create a new vector of two nonzero polynomials which zeroes at "
     "t = 5/2", "5/2", 0, "Final answer: <0, 2*t-5>"),
    ("create a new vector of two nonzero polynomials which zeroes at "
     "t = 5/2", "5/2", 0, "Final answer: <2*t-5, 0>"),
    ("create a new vector of two nonzero polynomials which zeroes at "
     "t = 5/2", "5/2", 0, "Final answer: <0, 0>"),
    ("create a new vector of two nonzero polynomials which zeroes at "
     "t = 5/2", "5/2", 0, "Final answer: <2*t-5, 2*t^2-5*t>"),
]

REJECT = [
    "create a new vector zero at t = sqrt(2)",
    "create a vector zero at t = pi",
    "create a vector zero at t = 1/0",
]


def main() -> int:
    if FULL is None:
        print("FAIL: feature_full.so not loaded; build it with gcc first")
        return 1
    mismatches = 0
    for inst, want_s, want_d in CASES:
        want_t = F(want_s)
        FE._FULLC = None
        parsed = FE.parse_params_from_problem(inst, "poly_vector_create")
        py = FE.extract_features(inst, "Final answer: <2*t-5, 2*t^2-5*t>",
                                 "algebra", "poly_vector_create")
        FE._FULLC = FULL
        cc = FE.extract_features(inst, "Final answer: <2*t-5, 2*t^2-5*t>",
                                 "algebra", "poly_vector_create")
        parse_ok = (parsed is not None and parsed["t0"] == want_t
                    and int(parsed["distinct"]) == int(want_d))
        diff = float(np.max(np.abs(py - cc)))
        ok = parse_ok and diff == 0.0
        print(f"{'OK  ' if ok else 'DIFF'} parse={parsed} "
              f"want=({want_t},{want_d}) maxdiff={diff:.3e}  {inst}")
        if not ok:
            mismatches += 1

    for inst, want_s, want_d, cand in CAND_CASES:
        want_t = F(want_s)
        FE._FULLC = None
        parsed = FE.parse_params_from_problem(inst, "poly_vector_create")
        py = FE.extract_features(inst, cand, "algebra", "poly_vector_create")
        FE._FULLC = FULL
        cc = FE.extract_features(inst, cand, "algebra", "poly_vector_create")
        parse_ok = (parsed is not None and parsed["t0"] == want_t
                    and int(parsed["distinct"]) == int(want_d))
        diff = float(np.max(np.abs(py - cc)))
        ok = parse_ok and diff == 0.0
        print(f"{'OK  ' if ok else 'DIFF'} parse={parsed} "
              f"want=({want_t},{want_d}) maxdiff={diff:.3e}  {cand} :: {inst}")
        if not ok:
            mismatches += 1

    for inst in REJECT:
        FE._FULLC = None
        parsed = FE.parse_params_from_problem(inst, "poly_vector_create")
        py = FE.extract_features(inst, "Final answer: <2*t-5, 2*t^2-5*t>",
                                 "algebra", "poly_vector_create")
        FE._FULLC = FULL
        cc = FE.extract_features(inst, "Final answer: <2*t-5, 2*t^2-5*t>",
                                 "algebra", "poly_vector_create")
        diff = float(np.max(np.abs(py - cc)))
        ok = parsed is None and diff == 0.0
        print(f"{'OK  ' if ok else 'DIFF'} reject parse={parsed} "
              f"maxdiff={diff:.3e}  {inst}")
        if not ok:
            mismatches += 1

    total = len(CASES) + len(CAND_CASES) + len(REJECT)
    print(f"\nparity: {total - mismatches}/{total} passed, "
          f"mismatches={mismatches}")
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
