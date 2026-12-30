#!/usr/bin/env python3
"""2MC4 P0: checker-gated propose -> verify -> revise round trip.

Solver-free harness for the integration contract on the audited 2MC3 wild
tasks.  No model is trained or updated; the proposer is frozen enumeration
and the revision operator is declared symbolic (it uses exact checker
residuals).

Checker contract (for t0 = p/q, distinct flag d):
  * each component is a nonzero polynomial;
  * each component evaluates to 0 at t0;
  * when d = 1 the two components are not scalar multiples of each other.

Rounds:
  0    PROPOSE  first N pure grid candidates -> exact checker
  1+   REVISE   take the draft with the smallest exact residual, subtract
                the residual from the constant terms (exact rationals,
                no clamping), restore nonzero components and, when d = 1,
                non-proportional components with a declared symbolic
                move that keeps the root at t0, then re-check

Acceptance is only ever the exact checker.  False accepts and false rejects
are measured against an independent direct oracle `_oracle_ok` that never
calls the checker, and both must be 0.  Reports per split: round-0 and
final acceptance, mean rounds used, checker calls, distinct witnesses and
the oracle disagreement counts.

Usage:
  python3 generation_2/2MC/2MC4/scripts/creation_roundtrip.py \
      [--n0 16] [--rounds 3] [--out-json PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from fractions import Fraction as F

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2MC", "2MC3",
                                "scripts"))
import wild_common as W  # noqa: E402


def _norm(c):
    nz = next((x for x in c if x != 0), F(0))
    if nz == 0:
        return (F(0),)
    return tuple(x / nz for x in c)


def _zero_poly(c):
    return _norm(c) == (F(0),)


def _oracle_ok(coef, t0, d):
    """Independent exact oracle for the contract; never calls the checker."""
    p0 = tuple(F(x) for x in coef[0:3])
    p1 = tuple(F(x) for x in coef[3:6])
    if _zero_poly(p0) or _zero_poly(p1):
        return False
    if p0[0] * t0 * t0 + p0[1] * t0 + p0[2] != 0:
        return False
    if p1[0] * t0 * t0 + p1[1] * t0 + p1[2] != 0:
        return False
    if d and _norm(p0) == _norm(p1):
        return False
    return True


def _check(coef, t0, d):
    """Checker verdict + dense residual penalty + independent oracle verdict."""
    text = W.C.format_candidate(coef)
    res = W.check_candidate(text, t0, d)
    ok = bool(res["accepted"])
    rep = res["rep"] or [F(10) ** 9, F(10) ** 9]
    pen = sum(abs(float(x)) for x in rep[:2])
    comps = res["comps"]
    if comps is not None:
        if _zero_poly(comps[0]) or _zero_poly(comps[1]):
            pen += 1.0
        if d and _norm(comps[0]) == _norm(comps[1]):
            pen += 1.0
    return ok, pen, _oracle_ok(coef, t0, d)


def _repair(coef, t0, d):
    """Symbolic rescue for degeneracies created by residual subtraction.

    The residual step sets c <- c - r, which makes both components vanish
    at t0.  It can leave a zero component, or (when distinct is required)
    two proportional components.  Both are repaired with exact basis
    polynomials that still vanish at t0: (t - t0) and (t^2 - t0^2).
    """
    p0 = [F(coef[0]), F(coef[1]), F(coef[2])]
    p1 = [F(coef[3]), F(coef[4]), F(coef[5])]
    for p in (p0, p1):
        if _zero_poly(p):
            p[0], p[1], p[2] = F(0), F(1), -t0
    if d and _norm(p0) == _norm(p1):
        for basis in ((F(0), F(1), -t0), (F(1), F(0), -t0 * t0)):
            cand = [p1[i] + basis[i] for i in range(3)]
            if not _zero_poly(cand) and _norm(cand) != _norm(p0):
                p1 = cand
                break
    return (p0[0], p0[1], p0[2], p1[0], p1[1], p1[2])


def run_task(task, cands, n0, rounds):
    t0 = F(task["t0"])
    d = task["distinct"]
    calls = 0
    accepted = set()
    round0 = False
    best = None
    false_accept = 0
    false_reject = 0
    for (c0, c1) in cands[:n0]:
        coef = (F(c0[0]), F(c0[1]), F(c0[2]), F(c1[0]), F(c1[1]), F(c1[2]))
        ok, pen, oracle = _check(coef, t0, d)
        calls += 1
        if ok and not oracle:
            false_accept += 1
        if oracle and not ok:
            false_reject += 1
        if ok:
            round0 = True
            accepted.add((_norm(coef[0:3]), _norm(coef[3:6])))
        if best is None or pen < best[0]:
            best = (pen, coef)
    used = 0
    if not round0 and best is not None:
        _pen, coef = best
        for r in range(1, rounds + 1):
            used = r
            res = W.check_candidate(W.C.format_candidate(coef), t0, d)
            ok = bool(res["accepted"])
            oracle = _oracle_ok(coef, t0, d)
            calls += 1
            if ok and not oracle:
                false_accept += 1
            if oracle and not ok:
                false_reject += 1
            if ok:
                accepted.add((_norm(coef[0:3]), _norm(coef[3:6])))
                break
            rep = res["rep"] or [F(0), F(0)]
            r0, r1 = F(rep[0]), F(rep[1])
            c0 = coef[2] - r0
            c1 = coef[5] - r1
            coef = (coef[0], coef[1], c0, coef[3], coef[4], c1)
            coef = _repair(coef, t0, d)
    return {"round0": round0, "final": bool(accepted), "rounds": used,
            "calls": calls, "unique": len(accepted),
            "false_accept": false_accept, "false_reject": false_reject}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n0", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--coef-range", type=int, default=2)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()
    cands = W.grid_candidates(args.coef_range)
    tasks = W.build_tasks()
    out = {"n0": args.n0, "rounds": args.rounds, "splits": {}}
    for split in ("train", "val", "test_interp", "test_wild"):
        rows = []
        t0 = time.time()
        for task in tasks:
            if task["split"] != split or not task.get("t0"):
                continue
            rows.append(run_task(task, cands, args.n0, args.rounds))
        dt = time.time() - t0
        fa = sum(r["false_accept"] for r in rows)
        fr = sum(r["false_reject"] for r in rows)
        assert fa == 0, f"false accepts on {split}: {fa}"
        assert fr == 0, f"false rejects on {split}: {fr}"
        s = {
            "n": len(rows),
            "round0_accept": round(float(np.mean([r["round0"] for r in rows])), 4),
            "final_accept": round(float(np.mean([r["final"] for r in rows])), 4),
            "mean_rounds_when_revised": round(float(np.mean(
                [r["rounds"] for r in rows if not r["round0"]])), 3)
            if any(not r["round0"] for r in rows) else 0.0,
            "mean_calls": round(float(np.mean([r["calls"] for r in rows])), 2),
            "mean_unique": round(float(np.mean([r["unique"] for r in rows])), 3),
            "false_accepts": fa,
            "false_rejects": fr,
            "wall_s": round(dt, 2),
        }
        out["splits"][split] = s
        print(f"{split:12s} n={s['n']:4d} round0={s['round0_accept']:.3f} "
              f"final={s['final_accept']:.3f} "
              f"rounds(revised)={s['mean_rounds_when_revised']} "
              f"calls={s['mean_calls']} unique={s['mean_unique']} "
              f"false_accepts={fa} false_rejects={fr} wall={s['wall_s']}s")
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)),
                    exist_ok=True)
        with open(args.out_json, "w") as fh:
            json.dump(out, fh, indent=1)
            fh.write("\n")
        print(f"wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
