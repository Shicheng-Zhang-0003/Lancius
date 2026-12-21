#!/usr/bin/env python3
"""2MC3 M1: wild-task generator floor + exact-checker evaluation.

Two generator modes are reported separately, never merged:

  root  tool-assisted factor proposal  p(t) = (q*t - p)*(m*t + n)
        (uses the prompt parameters; acceptance is guaranteed by
        construction, so this is a floor/coverage probe, not a
        pure-creation score)

  grid  pure proposal of expanded integer coefficients (a,b,c) from a
        bounded grid; the prompt is never read by the generator.  This
        is the honest pure-creation floor.

Every proposal is rendered to text and checked by the real exact
contract.  Metrics: parse-audit rate, solved prompts, distinct accepted
witnesses (normalized), checker calls to first accept, canonical-form
fraction and form coverage, at a fixed checker budget.

Usage:
  python3 generation_2/2MC/2MC3/scripts/eval_wild_generator.py \
      [--mode root|grid|both] [--budget 64] [--out-json PATH] \
      [--dump-tasks PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from fractions import Fraction as F

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wild_common as W  # noqa: E402


def _root_candidates(p, q, distinct, mult_range):
    for m0 in range(-mult_range, mult_range + 1):
        for n0 in range(-mult_range, mult_range + 1):
            if m0 == 0 and n0 == 0:
                continue
            for m1 in range(-mult_range, mult_range + 1):
                for n1 in range(-mult_range, mult_range + 1):
                    if m1 == 0 and n1 == 0:
                        continue
                    if distinct and (m0, n0) == (m1, n1):
                        continue
                    yield (m0, n0, m1, n1)


def _grid_candidates(coef_range):
    vals = [(a, b, c) for a in range(-coef_range, coef_range + 1)
            for b in range(-coef_range, coef_range + 1)
            for c in range(-coef_range, coef_range + 1)]
    # Simple polynomials first: low total degree-of-freedom before high.
    vals.sort(key=lambda v: (sum(abs(x) for x in v),
                             sum(x != 0 for x in v), v))
    pairs = [(c0, c1) for c0 in vals for c1 in vals]
    pairs.sort(key=lambda pr: (sum(abs(x) for x in pr[0])
                               + sum(abs(x) for x in pr[1]), pr))
    yield from pairs


def _normalized_pair(c0, c1):
    return (W.normalize_poly(c0), W.normalize_poly(c1))


def run_task(task, mode, budget, mult_range=4, coef_range=2,
              grid_budget=2048):
    t0 = F(task["t0"])
    d = task["distinct"]
    p, q = t0.numerator, t0.denominator
    if mode == "root":
        cands = _root_candidates(p, q, d, mult_range)
        budget = min(budget, 64)
    else:
        cands = _grid_candidates(coef_range)
        budget = grid_budget
    rng = np.random.default_rng(task["id"])
    calls = 0
    first_at = None
    accepted = set()
    forms = {}
    canonical = None
    canon = W.canonical_coeffs(p, q, d)
    canon_norm = _normalized_pair(canon[0:3], canon[3:6])
    for cand in cands:
        if calls >= budget:
            break
        if mode == "root":
            m0, n0, m1, n1 = cand
            coef = W.C.expand_factor(p, q, (m0, n0, m1, n1))
        else:
            coef = tuple(F(x) for x in cand[0]) + tuple(F(x) for x in cand[1])
        text = W.C.format_candidate(coef)
        calls += 1
        res = W.check_candidate(text, t0, d)
        if not res["parse_ok"]:
            continue
        if res["accepted"]:
            key = _normalized_pair(coef[0:3], coef[3:6])
            if first_at is None:
                first_at = calls
                canonical = bool(key == canon_norm)
            accepted.add(key)
            d0 = max(i for i, x in enumerate(coef[0:3]) if x != 0) \
                if any(coef[0:3]) else 0
            d1 = max(i for i, x in enumerate(coef[3:6]) if x != 0) \
                if any(coef[3:6]) else 0
            forms[(d0, d1)] = forms.get((d0, d1), 0) + 1
    return {"solved": bool(accepted), "unique": len(accepted),
            "first_at": first_at, "calls": calls,
            "canonical_first": canonical, "forms": forms}


def summarize(tasks, results, split):
    rr = [r for t, r in zip(tasks, results) if t["split"] == split]
    audited = [t for t in tasks if t["split"] == split and t.get("t0")]
    solved = [r for r in rr if r["solved"]]
    first = [r["first_at"] for r in solved if r["first_at"]]
    uniq = [r["unique"] for r in rr]
    forms = {}
    for r in rr:
        for k, v in r["forms"].items():
            forms[str(k)] = forms.get(str(k), 0) + v
    return {
        "split": split, "n": len(rr),
        "parse_audit": (round(sum(t["parse_audit"] for t in audited)
                             / max(1, len(audited)), 4) if audited else None),
        "fail_closed": (
            round(sum(t["parse_audit"] for t in tasks
                      if t["split"] == split and t.get("expect_reject"))
                  / max(1, sum(1 for t in tasks
                               if t["split"] == split
                               and t.get("expect_reject"))), 4)
            if any(t["split"] == split and t.get("expect_reject")
                   for t in tasks) else None),
        "solved": len(solved),
        "solved_rate": round(len(solved) / max(1, len(rr)), 4),
        "mean_unique": round(float(np.mean(uniq)), 3) if uniq else 0.0,
        "median_unique": (float(np.median(uniq)) if uniq else 0.0),
        "multi_witness_rate": (round(float(np.mean([u >= 2 for u in uniq])), 4)
                               if uniq else 0.0),
        "mean_calls_first": (round(float(np.mean(first)), 2) if first
                             else None),
        "canonical_first_rate": (round(float(np.mean([r["canonical_first"]
                                                      for r in solved])), 4)
                                 if solved else None),
        "forms": forms,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", default="both",
                    choices=("root", "grid", "both"))
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--mult-range", type=int, default=4)
    ap.add_argument("--coef-range", type=int, default=2)
    ap.add_argument("--grid-budget", type=int, default=2048)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--dump-tasks", default=None)
    args = ap.parse_args()

    tasks = W.build_tasks()
    if args.dump_tasks:
        os.makedirs(os.path.dirname(os.path.abspath(args.dump_tasks)),
                    exist_ok=True)
        with open(args.dump_tasks, "w") as fh:
            json.dump(tasks, fh, indent=1)
            fh.write("\n")
    modes = ("root", "grid") if args.mode == "both" else (args.mode,)
    out = {"budget": args.budget, "grid_budget": args.grid_budget,
           "mult_range": args.mult_range,
           "coef_range": args.coef_range, "modes": {}}
    for mode in modes:
        results = []
        for task in tasks:
            if not task.get("t0"):
                results.append({"solved": False, "unique": 0,
                                "first_at": None, "calls": 0,
                                "canonical_first": None, "forms": {}})
                continue
            results.append(run_task(task, mode, args.budget,
                                    args.mult_range, args.coef_range,
                                    args.grid_budget))
        print(f"\n=== mode={mode} budget={args.budget} "
              f"(mult_range={args.mult_range} coef_range={args.coef_range})")
        rows = []
        for split in ("train", "val", "test_interp", "test_wild",
                      "test_adversarial"):
            s = summarize(tasks, results, split)
            rows.append(s)
            print(f"{split:16s} n={s['n']:4d} audit={s['parse_audit']} "
                  f"solved={s['solved_rate']:.3f} unique={s['mean_unique']:.2f} "
                  f"multi={s['multi_witness_rate']:.3f} "
                  f"calls_first={s['mean_calls_first']} "
                  f"canon={s['canonical_first_rate']}")
        out["modes"][mode] = rows
    if args.out_json:
        with open(args.out_json, "w") as fh:
            json.dump(out, fh, indent=1)
            fh.write("\n")
        print(f"\nwrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
