#!/usr/bin/env python3
"""
2M4 regression tests for the mathematical verification contract.

These tests pin the bugs found in the 2026-12 audit:

  * build_synthetic_rep used to accept ANY number matching ANY canonical
    step value, so gcd(48,18)="12" (first remainder) and "0" (last
    remainder) verified at +1.000.  Only the claimed FINAL answer counts.
  * Free-form problems used to be checked against a fixed-seed RANDOM
    instance of the matched algorithm (e.g. "gcd of 36 and 24" against
    gcd(30,315)=15), so correct answers failed and wrong ones passed.
    Now: deterministic parse of THIS problem, or fail closed (undecidable).
  * Coord 58 used alphabetical family ids instead of the I7 corpus order.

The tests assert the I6 label-oracle class of the produced feature row
(denormalized), which is exactly the class the trained verifiers were
fit to predict: 4=+1, 3=+0.5, 2=0, 1=-0.5, 0=-1.

Run:  python3 generation_2/2M/2M4/scripts/test_math_contract.py
Exit code 0 iff all checks pass.  No models are loaded.
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M1"))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M4"))
sys.path.insert(0, os.path.join(REPO, "tools", "prm"))

import feature_extractor as FE  # noqa: E402
import verifier5 as V  # noqa: E402

FAILURES: list[str] = []
CHECKS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    mark = "PASS" if cond else "FAIL"
    print(f"  [{mark}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def oracle_label(problem: str, candidate: str, family: str) -> int:
    vec = FE.extract_features(problem, candidate, family)
    raw = vec * FE.SD + FE.MU
    return V.i6_label_from_features([float(x) for x in raw])


def expect(problem: str, candidate: str, family: str, want: int) -> None:
    got = oracle_label(problem, candidate, family)
    check(f"{problem[:34]!r} cand={candidate[:30]!r} -> class {want}",
          got == want, f"got {got}")


def main() -> int:
    print("== final-answer contract: gcd(48,18) ==")
    expect("gcd of 48 and 18", "6", "number_theory", 4)
    expect("gcd of 48 and 18", "12", "number_theory", 1)   # 1st remainder
    expect("gcd of 48 and 18", "0", "number_theory", 1)    # last remainder
    expect("gcd of 48 and 18", "7", "number_theory", 1)
    expect("gcd of 48 and 18", "48", "number_theory", 1)   # an input
    expect("gcd of 48 and 18", "", "number_theory", 2)     # no claim

    print("== workings text: only the claimed final answer counts ==")
    expect("gcd of 48 and 18", "48 mod 18 = 12, so answer 12",
           "number_theory", 1)
    expect("gcd of 48 and 18",
           "48 mod 18 = 12; 18 mod 12 = 6. Final answer: 6",
           "number_theory", 4)
    expect("gcd of 48 and 18",
           "Reasoning...\nFinal answer: 6\nConfidence: 0.9",
           "number_theory", 4)

    print("== free-form problems parsed from THEIR OWN numbers ==")
    expect("gcd of 36 and 24", "12", "number_theory", 4)
    expect("gcd of 36 and 24", "15", "number_theory", 1)  # old random-instance answer
    expect("gcd of 36 and 24", "6", "number_theory", 1)
    expect("What is the gcd of 48 and 18?", "6", "number_theory", 4)
    expect("x^2 + 7x + 12 = 0", "-3", "algebra", 4)
    expect("x^2 + 7x + 12 = 0", "-4", "algebra", 4)
    expect("x^2 + 7x + 12 = 0", "1", "algebra", 1)   # discriminant of WRONG instance too
    expect("x^2 + 7x + 12 = 0", "12", "algebra", 1)  # constant term
    expect("determinant of [[5,2],[1,3]]", "13", "linear_algebra", 4)
    expect("det of [[5,2],[1,3]]", "15", "linear_algebra", 1)  # a*d intermediate
    expect("det of [[5,2],[1,3]]", "2", "linear_algebra", 1)   # b*c intermediate
    expect("integral of x^2 from 0 to 3", "9", "calculus", 4)
    expect("integral of x^2 from 0 to 3", "27", "calculus", 1)  # hi^(n+1) intermediate

    print("== calibrated KNOWN_PROBLEMS ==")
    expect("x^2 - 5x + 6 = 0", "2", "algebra", 4)
    expect("x^2 - 5x + 6 = 0", "3", "algebra", 4)
    expect("x^2 - 5x + 6 = 0", "1", "algebra", 1)   # discriminant
    expect("x^2 - 5x + 6 = 0", "-5", "algebra", 1)  # coefficient b
    expect("2x + 3 = 7", "2", "algebra", 4)
    expect("2x + 3 = 7", "4", "algebra", 1)         # isolate step
    expect("2x + 3 = 7", "7", "algebra", 1)         # constant c
    expect("2^4 mod 7", "2", "number_theory", 4)
    expect("2^4 mod 7", "4", "number_theory", 1)    # square_0 intermediate
    expect("slope from (1,2) to (3,6)", "2", "algebra", 4)
    expect("slope from (1,2) to (3,6)", "0", "algebra", 1)  # intercept != slope

    print("== unverifiable / unknown fail closed (undecidable, never +1) ==")
    expect("derivative of x^3", "3", "calculus", 2)        # expression answer
    expect("What is the prime factorization of 97?", "97",
           "number_theory", 2)

    print("== family ids: I7 corpus order at coord 58 ==")
    check("I7_FAMILIES order",
          FE.I7_FAMILIES == ["algebra", "calculus", "linear_algebra",
                             "number_theory", "probability", "combinatorics",
                             "geometry", "logic"],
          str(FE.I7_FAMILIES))
    check("number_theory id == 3", FE.I7_FAM_ID["number_theory"] == 3)
    check("linear_algebra id == 2", FE.I7_FAM_ID["linear_algebra"] == 2)
    vec = FE.extract_features("gcd of 48 and 18", "6", "number_theory")
    raw58 = float(vec[58] * FE.SD[58] + FE.MU[58])
    check("coord58 raw == 3 for number_theory", abs(raw58 - 3.0) < 1e-9,
          f"{raw58}")

    print("== claimed-final extraction ==")
    from fractions import Fraction as F
    check("last number wins",
          FE.claimed_final_number("12 then 6") == F(6))
    check("Final answer segment respected",
          FE.claimed_final_number("99\nFinal answer: 6\nConfidence: 0.5") == F(6))
    check("no number -> None",
          FE.claimed_final_number("no numbers here") is None)

    print(f"\n{CHECKS - len(FAILURES)}/{CHECKS} checks passed")
    if FAILURES:
        print("FAILED:")
        for name in FAILURES:
            print(f"  - {name}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
