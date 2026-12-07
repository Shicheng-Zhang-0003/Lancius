#!/usr/bin/env python3
"""
Equivalence + benchmark tests for the C feature accelerator
(generation_2/2M/2M1/feature_accel.c).

The accelerator computes the exact sparse-predicate bits that
verifier5.check()+row_features_i6() produce, in C with exact rational
equality.  This test asserts bit-exact equivalence with the Python
path across the math-contract case battery (plus per-step rows), and
measures the speedup on the live extract_features path.

Run:  python3 tools/audit/test_feature_accel.py
Exit 0 iff all checks pass (SKIP if .so missing -- build it with:
  gcc -O3 -fPIC -shared -o generation_2/2M/2M1/feature_accel.so \
      generation_2/2M/2M1/feature_accel.c)
"""

from __future__ import annotations

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M1"))
sys.path.insert(0, os.path.join(REPO, "tools", "prm"))

import numpy as np  # noqa: E402
import feature_extractor as FE  # noqa: E402

FAILURES: list[str] = []
CHECKS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
          + (f" — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


CASES = [
    ("gcd of 48 and 18", "6", "number_theory"),
    ("gcd of 48 and 18", "12", "number_theory"),
    ("gcd of 48 and 18", "0", "number_theory"),
    ("gcd of 48 and 18", "", "number_theory"),
    ("gcd of 36 and 24", "12", "number_theory"),
    ("gcd of 36 and 24", "15", "number_theory"),
    ("x^2 + 7x + 12 = 0", "-3", "algebra"),
    ("x^2 + 7x + 12 = 0", "-4", "algebra"),
    ("x^2 + 7x + 12 = 0", "1", "algebra"),
    ("x^2 - 5x + 6 = 0", "2", "algebra"),
    ("2x + 3 = 7", "4", "algebra"),
    ("2^4 mod 7", "2", "number_theory"),
    ("2^4 mod 7", "4", "number_theory"),
    ("determinant of [[5,2],[1,3]]", "13", "linear_algebra"),
    ("integral of x^2 from 0 to 3", "9", "calculus"),
    ("integral of x^2 from 0 to 3", "27", "calculus"),
    ("derivative of x^3", "3", "calculus"),
    ("slope from (1,2) to (3,6)", "2", "algebra"),
    ("slope from (1,2) to (3,6)", "0", "algebra"),
    ("What is the prime factorization of 97?", "97", "number_theory"),
    ("gcd of 339 and 69", "3", "number_theory"),
    ("gcd of 339 and 69", "12", "number_theory"),
    ("3^5 mod 11", "1", "number_theory"),
    ("3^5 mod 11", "3", "number_theory"),
]


def main() -> int:
    if FE._ACCEL is None:
        print("SKIP: feature_accel.so not loaded (build it per header docs)")
        return 0
    check("accel library loaded", FE._ACCEL is not None)

    # equivalence: accel on vs off, overall + a couple of per-step rows
    bad = 0
    for problem, cand, fam in CASES:
        for sidx in (-1, 0, 1, 2):
            FE._ACCEL_ACTIVE = FE._ACCEL
            saved = FE._ACCEL
            v_on = FE.extract_features(problem, cand, fam, step_idx=sidx)
            FE._ACCEL = None
            v_off = FE.extract_features(problem, cand, fam, step_idx=sidx)
            FE._ACCEL = saved
            if not np.array_equal(v_on, v_off):
                bad += 1
                print(f"    MISMATCH {problem!r} cand={cand!r} step={sidx}")
    check(f"bit-exact vs Python path ({len(CASES)} cases x 4 step_idx)",
          bad == 0, f"{bad} mismatches")

    # benchmark: per-step rows (step_idx=0), accel on vs off.  The
    # step_idx=-1 live path is handled by feature_full.c (see
    # test_feature_full.py); the sparse accel's remaining role is the
    # per-step predicate path exercised here.
    bench_cases = [
        ("gcd of 48 and 18", "12", "number_theory"),
        ("x^2 - 5x + 6 = 0", "1", "algebra"),
        ("determinant of [[5,2],[1,3]]", "15", "linear_algebra"),
        ("integral of x^2 from 0 to 3", "27", "calculus"),
    ]
    reps = 300

    def bench() -> float:
        t0 = time.perf_counter()
        for _ in range(reps):
            for p, c, f in bench_cases:
                FE.extract_features(p, c, f, step_idx=0)
        return time.perf_counter() - t0

    saved = FE._ACCEL
    t_on = min(bench() for _ in range(3))
    FE._ACCEL = None
    t_off = min(bench() for _ in range(3))
    FE._ACCEL = saved
    speedup = t_off / t_on if t_on > 0 else 0.0
    print(f"  bench (best of 3, step_idx=0): accel {t_on*1000:.0f} ms vs python {t_off*1000:.0f} ms "
          f"({reps*len(bench_cases)} calls) = {speedup:.2f}x")
    check("accel is faster on the per-step path", speedup > 1.15,
          f"{speedup:.2f}x")

    print(f"\n{CHECKS - len(FAILURES)}/{CHECKS} checks passed")
    if FAILURES:
        print("FAILED:")
        for name in FAILURES:
            print(f"  - {name}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
