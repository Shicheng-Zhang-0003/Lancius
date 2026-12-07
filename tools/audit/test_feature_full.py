#!/usr/bin/env python3
"""
Equivalence + benchmark tests for the full C feature extraction path
(generation_2/2M/2M1/feature_full.c -> lancius_extract_features).

Asserts bit-exact equality with the Python path
(feature_extractor.extract_features with _FULLC disabled) over:
  - every KNOWN_PROBLEMS entry with correct / wrong / empty candidates
  - free-form parsed problems (gcd, quadratic, determinant, integral, ...)
and benchmarks the live extract_features path (best-of-3).

Run:  python3 tools/audit/test_feature_full.py
Exit 0 iff all checks pass (SKIP if feature_full.so missing).
"""

from __future__ import annotations

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M1"))

import numpy as np  # noqa: E402
import feature_extractor as FE  # noqa: E402

FAILURES: list[str] = []
CHECKS = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
          + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


FAM_OF_ALGO = {
    "linear_solve": "algebra", "arithmetic": "algebra",
    "quadratic_formula": "algebra", "power_rule": "calculus",
    "definite_integral": "calculus", "euclid_gcd": "number_theory",
    "matrix_det_2x2": "linear_algebra", "mod_pow_fast": "number_theory",
    "difference_of_squares": "algebra", "slope_from_points": "algebra",
    "dot_product_3d": "linear_algebra",
    "perfect_square_trinomial": "algebra", "sum_of_cubes": "algebra",
    "arithmetic_series": "algebra", "geometric_series": "algebra",
    "binomial_expand": "algebra",
}


def main() -> int:
    if FE._FULLC is None:
        print("SKIP: feature_full.so not loaded")
        return 0
    check("full C path loaded", FE._FULLC is not None)

    cases: list[tuple[str, str, str]] = []
    for prob, (algo, params) in FE.KNOWN_PROBLEMS.items():
        fam = FAM_OF_ALGO.get(algo, "algebra")
        a = next(x for x in FE.__dict__.get("ALGORITHMS", [])
                 if x.name == algo) if False else None
        cases.append((prob, "6", fam))
        cases.append((prob, "0", fam))
        cases.append((prob, "", fam))
    cases += [
        ("gcd of 48 and 18", "6", "number_theory"),
        ("gcd of 36 and 24", "12", "number_theory"),
        ("gcd of 36 and 24", "15", "number_theory"),
        ("x^2 + 7x + 12 = 0", "-3", "algebra"),
        ("x^2 + 7x + 12 = 0", "-4", "algebra"),
        ("x^2 + 7x + 12 = 0", "1", "algebra"),
        ("determinant of [[5,2],[1,3]]", "13", "linear_algebra"),
        ("det of [[5,2],[1,3]]", "15", "linear_algebra"),
        ("integral of x^2 from 0 to 3", "9", "calculus"),
        ("integral of 2x from 1 to 3", "8", "calculus"),
        ("slope from (1,2) to (3,6)", "0", "algebra"),
        ("What is the gcd of 48 and 18?", "6", "number_theory"),
        ("Solve for x: 4x - 7 = 13", "5", "algebra"),
        ("Solve for x: 4x - 7 = 13", "4", "algebra"),
        ("Solve for x: x + 3 = 7", "4", "algebra"),
        # CU prose shapes found by the 2M6 raw-creation stress: "final
        # answer to the equation ... is:" is NOT a Python marker (no
        # colon after "answer") so the whole text is scanned; the
        # confidence cut applies only inside a real marker branch.
        ("Solve for x: 4x - 7 = 13",
         "Based on the ALU results, x = 5 is confirmed. Therefore, the "
         "final answer to the equation 4x - 7 = 13 is:\n\n\\[ \\boxed{5} \\]",
         "algebra"),
        ("Solve for x: 4x - 7 = 13", "x = 5, confidence: 0.9", "algebra"),
        ("Solve for x: 4x - 7 = 13",
         "Updated: 4x = 20. Final answer: x = 5\nConfidence: 0.9 (was 4)",
         "algebra"),
        # poly_vector_zero (2M8 coverage): common-root acceptance,
        # wrong roots, non-square discriminant fail-closed, probe row
        # for unparseable creation prompts, 3-component rejection.
        ("for the vector <t^2 - 4, t^2 - 3t + 2>, for what integer t "
         "is the entire vector 0?", "2", "algebra"),
        ("for the vector <t^2 - 4, t^2 - 3t + 2>, for what integer t "
         "is the entire vector 0?", "-2", "algebra"),
        ("for a vector <t^2 - 4, t^2 - t - 2>. for which integer t is "
         "the vector 0?", "2", "algebra"),
        ("vector <t - 5, t^2 - 25> zero at t = 5", "5", "algebra"),
        ("vector <t^2 + 1, t - 1> zero vector at which integer t?",
         "3", "algebra"),
        ("vector <x^2 - 9, x^2 - 4> zero vector at which integer x?",
         "3", "algebra"),
        ("create a new vector which zeroes at t = 5", "5", "algebra"),
        ("vector <t^2 - 4, t^2 - 3t + 2, t - 2> zero at which t?",
         "2", "algebra"),
        # grammar-first claimed parsing (labelled / percent / unit forms
        # consume the whole segment; trailing prose falls back)
        ("Solve for x: 4x - 7 = 13", "Final answer: 50%", "algebra"),
        ("Solve for x: 4x - 7 = 13", "x = 5 m", "algebra"),
        ("Solve for x: 4x - 7 = 13", "Final answer: 5 approximately", "algebra"),
        # poly_vector_create construction checking (factored/expanded,
        # distinctness, unparseable candidate fail-closed)
        ("now, CREATE a new vector which zeroes at t = 5",
         "Final answer: <t - 5, 1>", "algebra"),
        ("now, CREATE a new vector which zeroes at t = 5",
         "Final answer: <t - 5, t^2 - 25>", "algebra"),
        ("now, create with two that are NOT the same equations, zeroes at t = 5",
         "<(t-5)(t-2), (t-5)(t-1)>", "algebra"),
        ("now, create with two that are NOT the same equations, zeroes at t = 5",
         "<t^2 - 25, t^2 - 25>", "algebra"),
        ("create a new vector which zeroes at t = 5",
         "I think (t-5) works", "algebra"),
        ("What is the prime factorization of 97?", "97", "number_theory"),
        ("gcd of 48 and 18", "48 mod 18 = 12; 18 mod 12 = 6. Final answer: 6",
         "number_theory"),
    ]

    bad = 0
    saved = FE._FULLC
    for prob, cand, fam in cases:
        FE._FULLC = saved
        v_on = FE.extract_features(prob, cand, fam)
        FE._FULLC = None
        v_off = FE.extract_features(prob, cand, fam)
        if not np.array_equal(v_on, v_off):
            bad += 1
            if bad <= 5:
                d = np.abs(v_on - v_off)
                i = int(np.argmax(d))
                print(f"    MISMATCH {prob!r} cand={cand!r} idx={i} "
                      f"C={v_on[i]:.6g} Py={v_off[i]:.6g}")
    FE._FULLC = saved
    check(f"bit-exact vs Python path ({len(cases)} cases)", bad == 0,
          f"{bad} mismatches")

    bench_cases = cases[:6] + cases[-6:]

    def bench() -> float:
        t0 = time.perf_counter()
        for _ in range(200):
            for p, c, f in bench_cases:
                FE.extract_features(p, c, f)
        return time.perf_counter() - t0

    t_on = min(bench() for _ in range(3))
    FE._FULLC = None
    t_off = min(bench() for _ in range(3))
    FE._FULLC = saved
    print(f"  bench: C {t_on*1000:.0f} ms vs python {t_off*1000:.0f} ms "
          f"= {t_off/t_on:.2f}x")
    check("full C path faster", t_off / t_on > 2.0, f"{t_off/t_on:.2f}x")

    print(f"\n{CHECKS - len(FAILURES)}/{CHECKS} checks passed")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
