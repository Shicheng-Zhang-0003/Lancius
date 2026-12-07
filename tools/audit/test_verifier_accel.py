#!/usr/bin/env python3
"""
Equivalence + benchmark tests for the C-accelerated verifier5.check
(lancius_check_full in generation_2/2M/2M1/feature_accel.c).

Python path is the reference: _check_python must match the C path on
integer fields exactly and float fields to ~1ulp across all base
algorithms x defect levels.  Also times check() accel vs python.

Run:  python3 tools/audit/test_verifier_accel.py
Exit 0 iff all checks pass (SKIP if feature_accel.so missing).
"""

from __future__ import annotations

import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "tools", "prm"))

import verifier5 as V  # noqa: E402
from algos import ALGORITHMS  # noqa: E402

FAILURES: list[str] = []
CHECKS = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
          + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def main() -> int:
    if V._ACCEL is None:
        print("SKIP: feature_accel.so not loaded")
        return 0
    check("accel loaded", V._ACCEL is not None)

    rng = random.Random(123)
    cases = []
    bad = 0
    maxdiff = 0.0
    for algo in ALGORITHMS:
        for _trial in range(12):
            params, steps = algo.build(random.Random(rng.randrange(10 ** 9)))
            for level in (-1.0, -0.5, 0.0, 0.5, 1.0):
                rep, struct, _kind = V.make_candidate(
                    algo, params, steps,
                    random.Random(rng.randrange(10 ** 9)), level)
                cases.append((algo, params, steps, rep, struct))
    for algo, params, steps, rep, struct in cases:
        a = V._check_accel(algo, params, steps, rep, struct)
        b = V._check_python(algo, params, steps, rep, struct)
        if a is None:
            bad += 1
            continue
        for k in ("struct_ok", "final_exact", "undecidable",
                  "n_wrong", "n_missing", "n_steps"):
            if a[k] != b[k]:
                bad += 1
        for k in ("struct_rel", "coef_err", "final_rel",
                  "frac_exact", "max_rel", "mean_rel"):
            d = abs(float(a[k]) - float(b[k])) / (1.0 + abs(float(b[k])))
            maxdiff = max(maxdiff, d)
        for pa, pb in zip(a["per_step"], b["per_step"]):
            if pa["missing"] != pb["missing"] or pa["exact"] != pb["exact"]:
                bad += 1
            for k in ("rel", "logrel", "sign"):
                d = abs(pa[k] - pb[k]) / (1.0 + abs(pb[k]))
                maxdiff = max(maxdiff, d)
    check(f"equivalence over {len(cases)} cases (ints exact, floats <=1e-12 rel)",
          bad == 0 and maxdiff <= 1e-12,
          f"bad={bad} max_rel_diff={maxdiff:.2e}")

    def bench(fn) -> float:
        best = float("inf")
        for _ in range(3):
            t0 = time.perf_counter()
            for c in cases:
                fn(*c)
            best = min(best, time.perf_counter() - t0)
        return best

    tp = bench(V._check_python)
    ta = bench(V.check)
    print(f"  bench: python {tp:.3f}s accel {ta:.3f}s = {tp/ta:.2f}x "
          f"({len(cases)} checks)")
    check("accel faster than python check()", tp / ta > 1.15,
          f"{tp/ta:.2f}x")

    print(f"\n{CHECKS - len(FAILURES)}/{CHECKS} checks passed")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
