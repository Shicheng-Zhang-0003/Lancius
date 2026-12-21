#!/usr/bin/env python3
"""2MC3 M5b: does a learned library help a bounded enumerator?

Enumerate first-component programs p0 as coefficient triples (a,b,c) up to a
node budget, with and without the abstractions learned by
`program_library.py`.  A task is solved when some enumerated p0 vanishes
exactly at t0 (the second component is p1 = p0*(1 + d*t), which is accepted
by the exact checker whenever p0 vanishes and p0 != 0).

Primitives (no library): t, 0, 1, -1, add, mul.
With library A0(a, b) = a*t + b, applied to constant arguments (cost 3
nodes), which replaces the 5-node add(mul(c,t),c).

Reports solved rate per budget for held-out tasks.  This is a pure
enumeration measurement; the checker decides acceptance.

Usage:
  python3 generation_2/2MC/2MC3/scripts/bounded_enumerator.py
"""

from __future__ import annotations

import os
import sys
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wild_common as W  # noqa: E402

MAXB = 7


def _add(x, y):
    return (x[0] + y[0], x[1] + y[1], x[2] + y[2])


def _mul(x, y):
    a = x[0] * y[0]
    b = x[0] * y[1] + x[1] * y[0]
    c = x[0] * y[2] + x[1] * y[1] + x[2] * y[0]
    return (a, b, c)


def enumerate_polys(maxb, library):
    by = {1: {(F(1), F(0), F(0)), (F(0), F(0), F(0)),
              (F(0), F(0), F(1)), (F(0), F(0), F(-1))}}
    if library:
        # A0(a,b) with constant arguments at cost 3
        consts = {F(0), F(1), F(-1), F(2), F(-2)}
        by.setdefault(3, set()).update((a, b, F(0)) for a in consts
                                      for b in consts)
    for s in range(2, maxb + 1):
        cur = by.setdefault(s, set())
        for i in range(1, s - 1):
            j = s - 1 - i
            for x in by.get(i, ()):
                for y in by.get(j, ()):
                    cur.add(_add(x, y))
                    cur.add(_mul(x, y))
    return by


def main() -> int:
    tasks = [t for t in W.build_tasks()
             if t["split"] in ("test_interp", "test_wild") and t.get("t0")]
    out = {}
    for library in (False, True):
        by = enumerate_polys(MAXB, library)
        rows = {}
        for k in range(1, MAXB + 1):
            polys = set().union(*(by.get(i, set()) for i in range(1, k + 1)))
            solved = 0
            for t in tasks:
                t0 = F(t["t0"])
                if any(a * t0 * t0 + b * t0 + c == 0
                       for (a, b, c) in polys if (a, b, c) != (0, 0, 0)):
                    solved += 1
            rows[k] = round(solved / len(tasks), 4)
        out["with_library" if library else "no_library"] = rows
        print(("with" if library else "without") +
              f" library: " + " ".join(f"K={k}:{v:.3f}"
                                       for k, v in rows.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
