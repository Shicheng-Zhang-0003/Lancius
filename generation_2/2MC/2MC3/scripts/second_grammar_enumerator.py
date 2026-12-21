#!/usr/bin/env python3
"""2MC3 M5c: bounded enumerator for the second grammar (poly_vector_zero).

Enumerate answer expressions over the component coefficients and a few
constants, evaluate them exactly with Fractions, and count tasks whose
acceptable common-root set contains an enumerated value, up to a node
budget.  With the library, the quadratic-formula numerator learned by
`program_library.py --grammar polyzero` is available as one node:

  A0(a,b,c,s) = -a + s*sqrt(b^2 - 4ac)        (cost 1 + 4 leaves = 5)
  A1(a,b,c)   = A0(a,b,c,-1)                  (cost 4)
  A3(a,b,c)   = A0(a,b,c, 1)                  (cost 4)

Without the library there is no sqrt primitive, so irrational-discriminant
roots are unreachable and only simple rational coincidences can be hit.
The exact checker decides whether an enumerated value is acceptable.

Usage:
  python3 generation_2/2MC/2MC3/scripts/second_grammar_enumerator.py
"""

from __future__ import annotations

import os
import sys
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wild_polyzero as PZ  # noqa: E402

MAXB = 9
CAP = 20000
LIM = 10 ** 15


def _ok(x):
    return abs(x.numerator) < LIM and x.denominator < LIM


def values_by_size(comps, library):
    a0, b0, c0 = comps[0]
    a1, b1, c1 = comps[1]
    by = {1: {F(a0), F(b0), F(c0), F(a1), F(b1), F(c1),
              F(0), F(1), F(-1), F(2)}}
    if library:
        for (a, b, c) in (comps[0], comps[1]):
            disc = b * b - 4 * a * c
            sq = PZ.FE._sqrtq(disc) if disc >= 0 else None
            if sq is None:
                continue
            for s in (1, -1):
                v = -b + s * sq
                by.setdefault(5, set()).add(v)
                by.setdefault(4, set()).add(v)  # sign-specialized node
    for sz in range(2, MAXB + 1):
        cur = by.setdefault(sz, set())
        for i in range(1, sz - 1):
            j = sz - 1 - i
            for x in by.get(i, ()):
                for y in by.get(j, ()):
                    for v in (x + y, x - y, x * y):
                        if _ok(v):
                            cur.add(v)
                    if y != 0:
                        v = x / y
                        if _ok(v):
                            cur.add(v)
            if len(cur) > CAP:
                break
        if len(cur) > CAP:
            cur = set(sorted(cur, key=lambda z: (abs(z.numerator)
                                                + z.denominator))[:CAP])
    return by


def main() -> int:
    tasks = [t for t in PZ.build_tasks()
             if t["split"] in ("test_interp", "test_wild")]
    out = {}
    for library in (False, True):
        rows = {}
        per_task = []
        for t in tasks:
            params, acc = PZ.acceptable(t["prompt"])
            if not params or not acc:
                per_task.append((None, None))
                continue
            per_task.append((values_by_size(params["comps"], library), acc))
        for k in range(1, MAXB + 1):
            solved = 0
            for by, acc in per_task:
                if by is None:
                    continue
                vals = set().union(*(by.get(i, set())
                                     for i in range(1, k + 1)))
                if vals & acc:
                    solved += 1
            rows[k] = round(solved / len(tasks), 4)
        out["with_library" if library else "no_library"] = rows
        print(("with" if library else "without") + " library: "
              + " ".join(f"K={k}:{v:.3f}" for k, v in rows.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
