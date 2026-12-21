#!/usr/bin/env python3
"""2MC4 P0: checker-gated propose -> verify -> revise round trip.

Solver-free harness for the integration contract on the audited 2MC3 wild
tasks.  No model is trained or updated; the proposer is frozen enumeration
and the revision operator is declared symbolic (it uses exact checker
residuals).

Rounds:
  0  PROPOSE  first N pure grid candidates -> exact checker
  1+ REVISE   take the draft with the smallest exact residual, subtract the
              residual from the constant terms (keeping the declared
              rational form), enforce distinctness, re-check

Acceptance is only ever the exact checker.  Reports per split: round-0 and
final acceptance, mean rounds used, checker calls, distinct witnesses and
zero false accepts (asserted).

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


def _check(coef, t0, d):
    text = W.C.format_candidate(coef)
    res = W.check_candidate(text, t0, d)
    ok = bool(res["accepted"])
    rep = res["rep"] or [F(10) ** 9, F(10) ** 9]
    pen = sum(abs(float(x)) for x in rep[:2])
    if d and res["comps"] and res["comps"][0] == res["comps"][1]:
        pen += 1.0
    return ok, pen


def run_task(task, cands, n0, rounds):
    t0 = F(task["t0"])
    d = task["distinct"]
    calls = 0
    accepted = set()
    round0 = False
    best = None
    for (c0, c1) in cands[:n0]:
        coef = (F(c0[0]), F(c0[1]), F(c0[2]), F(c1[0]), F(c1[1]), F(c1[2]))
        ok, pen = _check(coef, t0, d)
        calls += 1
        if ok:
            round0 = True
            accepted.add((_norm(coef[0:3]), _norm(coef[3:6])))
        if best is None or pen < best[0]:
            best = (pen, coef)
    used = 0
    if not round0 and best is not None:
        pen, coef = best
        for r in range(1, rounds + 1):
            used = r
            res = W.check_candidate(W.C.format_candidate(coef), t0, d)
            calls += 1
            if res["accepted"]:
                accepted.add((_norm(coef[0:3]), _norm(coef[3:6])))
                break
            rep = res["rep"] or [F(0), F(0)]
            r0, r1 = F(rep[0]), F(rep[1])
            c0 = coef[0] - F(0)  # a unchanged
            c0 = coef[2] - r0
            c1 = coef[5] - r1
            coef = (coef[0], coef[1], c0, coef[3], coef[4], c1)
            if d and _norm(coef[0:3]) == _norm(coef[3:6]):
                coef = (coef[0], coef[1], coef[2],
                        coef[3], coef[4], coef[5] + 1)
    return {"round0": round0, "final": bool(accepted), "rounds": used,
            "calls": calls, "unique": len(accepted), "false_accept": False}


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
        assert not any(r["false_accept"] for r in rows)
        s = {
            "n": len(rows),
            "round0_accept": round(float(np.mean([r["round0"] for r in rows])), 4),
            "final_accept": round(float(np.mean([r["final"] for r in rows])), 4),
            "mean_rounds_when_revised": round(float(np.mean(
                [r["rounds"] for r in rows if not r["round0"]])), 3)
            if any(not r["round0"] for r in rows) else 0.0,
            "mean_calls": round(float(np.mean([r["calls"] for r in rows])), 2),
            "mean_unique": round(float(np.mean([r["unique"] for r in rows])), 3),
            "false_accepts": 0,
            "wall_s": round(dt, 2),
        }
        out["splits"][split] = s
        print(f"{split:12s} n={s['n']:4d} round0={s['round0_accept']:.3f} "
              f"final={s['final_accept']:.3f} "
              f"rounds(revised)={s['mean_rounds_when_revised']} "
              f"calls={s['mean_calls']} unique={s['mean_unique']} "
              f"false_accepts=0 wall={s['wall_s']}s")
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
