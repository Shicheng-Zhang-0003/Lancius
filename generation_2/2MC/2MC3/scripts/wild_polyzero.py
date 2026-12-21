#!/usr/bin/env python3
"""2MC3 M4: second wild grammar -- common root of a polynomial vector.

Task `poly_vector_zero`: given a vector of two quadratics, create a value t
that makes the whole vector zero, i.e. a rational root COMMON to both
components.  The exact checker is the 2M1 feature extractor's own step
builder + acceptable-value intersection (discriminants, exact roots,
intersection), never a model.

This script builds audited wild tasks and measures two generator floors:

  exact   solve both quadratics exactly and intersect (tool-assisted)
  grid    enumerate small rationals p/q and test exact membership
          (pure value proposal; never reads the roots)

Splits are by phrasing template and parameter group (denominator /
magnitude), never row-random.  Every prompt is re-parsed and its acceptable
set re-computed before it is used.

Usage:
  python3 generation_2/2MC/2MC3/scripts/wild_polyzero.py \
      [--grid-q 12] [--grid-p 24] [--budget 64] [--out-json PATH]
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

FE = W.C.FE

TEMPLATES = {
    "zero_at": lambda v: f"find t such that vector <{v}> is zero",
    "common_root": lambda v: f"what is a common root of vector <{v}>",
    "intersection": lambda v: (
        f"at which t does the entire vector <{v}> vanish"),
    "evaluate": lambda v: (
        f"give t with vector <{v}> evaluating to the zero vector"),
}


def poly_text(coef):
    """Render a quadratic without '*' -- poly_vector_zero's parser does
    not accept the star form used by poly_vector_create."""
    a, b, c = (F(x) for x in coef)
    terms = []
    for q, var in ((a, "t^2"), (b, "t"), (c, "")):
        if q == 0:
            continue
        sign = "-" if q < 0 else "+"
        mag = abs(q)
        body = (str(mag.numerator) if mag.denominator == 1
                else f"{mag.numerator}/{mag.denominator}")
        if var:
            body = (var if mag == 1 else f"{body}{var}")
        terms.append((sign, body))
    if not terms:
        return "0"
    out = ""
    for i, (sign, body) in enumerate(terms):
        out += (("-" if sign == "-" else "") + body) if i == 0 \
            else (sign + body)
    return out


def make_vector(t0, r1, r2):
    c0 = (F(1), -(t0 + r1), t0 * r1)
    c1 = (F(1), -(t0 + r2), t0 * r2)
    return c0, c1


def prompt_for(tmpl, c0, c1):
    v = f"{poly_text(c0)}, {poly_text(c1)}"
    return TEMPLATES[tmpl](v)


def acceptable(prompt):
    params = FE.parse_params_from_problem(prompt, "poly_vector_zero")
    if not params:
        return None, None
    steps = FE._steps_polyvec(params)
    acc = FE.acceptable_final_values("poly_vector_zero", steps, prompt)
    return params, acc


def roots_of(coef):
    a, b, c = (F(x) for x in coef)
    disc = b * b - 4 * a * c
    sq = FE._sqrtq(disc) if disc >= 0 else None
    if sq is None:
        return set()
    return {(-b + sq) / (2 * a), (-b - sq) / (2 * a)}


def exact_solve(c0, c1):
    inter = roots_of(c0) & roots_of(c1)
    return min(inter) if inter else None


def grid_values(qmax, pmax):
    vals = [F(p, q) for q in range(1, qmax + 1) for p in range(-pmax, pmax + 1)
            if np.gcd(abs(p), q) == 1]
    vals = sorted(set(vals), key=lambda x: (abs(x.numerator) + x.denominator,
                                           x))
    return vals


def build_tasks():
    groups = {
        "seen": ([(1, 3), (2, 3), (1, 2), (5, 2)], [1, 2], [3, 5]),
        "interp": ([(7, 3), (9, 4), (11, 6), (13, 5)], [1, 4], [2, 7]),
        "extrap": ([(25, 3), (41, 4), (-31, 6), (-60, 7)], [2, 9], [11, 13]),
    }
    split_map = {
        "train": (("zero_at", "common_root"), ("seen",)),
        "val": (("intersection",), ("seen",)),
        "test_interp": (("evaluate",), ("interp",)),
        "test_wild": (("intersection", "evaluate"), ("extrap",)),
    }
    tasks, tid = [], 0
    for split, (tmpls, grps) in split_map.items():
        for tmpl in tmpls:
            for group in grps:
                t0s, r1s, r2s = groups[group]
                for t0 in t0s:
                    for r1 in r1s:
                        for r2 in r2s:
                            t0 = F(*t0) if isinstance(t0, tuple) else F(t0)
                            if len({t0, F(r1), F(r2)}) < 3:
                                continue
                            c0, c1 = make_vector(t0, F(r1), F(r2))
                            prompt = prompt_for(tmpl, c0, c1)
                            params, acc = acceptable(prompt)
                            tid += 1
                            tasks.append({
                                "id": tid, "split": split, "template": tmpl,
                                "group": group, "t0": str(t0),
                                "r1": r1, "r2": r2, "prompt": prompt,
                                "parsed": params is not None,
                                "acceptable": (sorted(str(x) for x in acc)
                                               if acc else None),
                                "parse_audit": (params is not None
                                                and acc == {t0}),
                            })
    return tasks


def evaluate(tasks, grid, budget):
    rows = []
    for t in tasks:
        params, acc = acceptable(t["prompt"])
        c0, c1 = params["comps"] if params else (None, None)
        ex = exact_solve(c0, c1) if params else None
        first = None
        for i, v in enumerate(grid[:budget]):
            if acc and v in acc:
                first = i + 1
                break
        rows.append({"task": t["id"], "split": t["split"],
                     "exact": ex is not None,
                     "grid": first is not None,
                     "grid_first": first})
    out = {}
    for split in ("train", "val", "test_interp", "test_wild"):
        rr = [r for r in rows if r["split"] == split]
        first = [r["grid_first"] for r in rr if r["grid_first"]]
        out[split] = {
            "n": len(rr),
            "exact_solved": round(float(np.mean([r["exact"] for r in rr])), 4),
            "grid_solved": round(float(np.mean([r["grid"] for r in rr])), 4),
            "grid_mean_first": (round(float(np.mean(first)), 2)
                                if first else None),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grid-q", type=int, default=12)
    ap.add_argument("--grid-p", type=int, default=24)
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--dump-tasks", default=None)
    args = ap.parse_args()
    tasks = build_tasks()
    bad = [t for t in tasks if not t["parse_audit"]]
    print(f"tasks={len(tasks)} parse_audit_failures={len(bad)}")
    for t in bad[:5]:
        print("  FAIL", t["split"], t["template"], repr(t["prompt"]),
              t["acceptable"])
    grid = grid_values(args.grid_q, args.grid_p)
    res = evaluate(tasks, grid, args.budget)
    for split, s in res.items():
        print(f"{split:12s} n={s['n']:3d} exact={s['exact_solved']:.3f} "
              f"grid={s['grid_solved']:.3f} "
              f"grid_first={s['grid_mean_first']}")
    out = {"grid_q": args.grid_q, "grid_p": args.grid_p,
           "budget": args.budget, "tasks": len(tasks),
           "parse_audit_failures": len(bad), "splits": res}
    if args.dump_tasks:
        with open(args.dump_tasks, "w") as fh:
            json.dump(tasks, fh, indent=1)
    if args.out_json:
        with open(args.out_json, "w") as fh:
            json.dump(out, fh, indent=1)
            fh.write("\n")
        print(f"wrote {args.out_json}")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
