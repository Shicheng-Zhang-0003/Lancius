#!/usr/bin/env python3
"""2MC3 M2: evaluate a learned value head as a search ranker.

For each wild prompt, score a pool of pure expanded-coefficient candidates
with the trained value head, exact-check the top-k by predicted value, and
compare with exact-checking the first k in complexity order (the M1 grid
floor) at the same checker budget.

Reports per split: solved rate, distinct accepted witnesses, checker calls
to first accept, canonical-first rate, and the value-minus-baseline delta.
No acceptance ever comes from the value head: every counted witness was
accepted by the exact checker.

Usage:
  python3 generation_2/2MC/2MC3/scripts/eval_value_search.py \
      --ckpt generation_2/2MC/2MC3/training_value_wild/best.bin \
      [--budget 64] [--pool 2048] [--bce] [--out-json PATH]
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
sys.path.insert(0, os.path.join(HERE, "..", "..", "2MC1", "scripts"))
import wild_common as W  # noqa: E402
from eval_creation_2mc1 import load_ckpt  # noqa: E402


def _sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def value_forward(model, X, bce):
    muX, sdX, muY, sdY, W1, b1, W2, b2, W3, b3 = model
    Xn = (X - muX) / sdX
    h1 = np.tanh(Xn @ W1 + b1)
    h2 = np.tanh(h1 @ W2 + b2)
    raw = h2 @ W3 + b3
    if getattr(model, "skip_W", None) is not None:
        raw = raw + Xn @ model.skip_W + model.skip_b
    raw = raw * sdY + muY
    return (_sigmoid(raw[:, 0]) if bce else raw[:, 0])


def _norm_pair(c0, c1):
    return (W.normalize_poly(c0), W.normalize_poly(c1))


def evaluate_task(model, task, cands, budget, bce):
    t0 = F(task["t0"])
    d = task["distinct"]
    pf = W.C.features(t0.numerator, t0.denominator, d)
    coefs = [tuple(F(x) for x in c0) + tuple(F(x) for x in c1)
             for c0, c1 in cands]
    feats = np.asarray([pf + [float(x) for x in c] for c in coefs],
                       dtype=np.float64)
    score = value_forward(model, feats, bce)
    order_value = np.argsort(-score)
    order_base = np.arange(len(cands))
    canon = _norm_pair(W.canonical_coeffs(t0.numerator, t0.denominator, d)[0:3],
                       W.canonical_coeffs(t0.numerator, t0.denominator, d)[3:6])

    def run(order):
        calls, first_at, accepted, canonical_first = 0, None, set(), None
        for i in order:
            if calls >= budget:
                break
            calls += 1
            res = W.check_candidate(W.C.format_candidate(coefs[i]), t0, d)
            if res["accepted"]:
                key = _norm_pair(coefs[i][0:3], coefs[i][3:6])
                if first_at is None:
                    first_at = calls
                    canonical_first = bool(key == canon)
                accepted.add(key)
        return {"solved": bool(accepted), "unique": len(accepted),
                "first_at": first_at, "canonical_first": canonical_first}

    return {"value": run(order_value), "baseline": run(order_base)}


def summarize(rows):
    n = len(rows)
    out = {"n": n}
    for k in ("value", "baseline"):
        solved = [r[k] for r in rows if r[k]["solved"]]
        out[k] = {
            "solved_rate": round(len(solved) / max(1, n), 4),
            "mean_unique": round(float(np.mean([r[k]["unique"]
                                               for r in rows])), 3),
            "multi_rate": round(float(np.mean([r[k]["unique"] >= 2
                                               for r in rows])), 4),
            "mean_first_at": (round(float(np.mean([r["first_at"]
                                                  for r in solved])), 2)
                              if solved else None),
            "canonical_first_rate": (round(float(np.mean(
                [r["canonical_first"] for r in solved])), 4)
                if solved else None),
        }
    out["delta_solved"] = round(out["value"]["solved_rate"]
                               - out["baseline"]["solved_rate"], 4)
    out["delta_unique"] = round(out["value"]["mean_unique"]
                               - out["baseline"]["mean_unique"], 3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--pool", type=int, default=2048)
    ap.add_argument("--coef-range", type=int, default=2)
    ap.add_argument("--bce", action="store_true")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--dump-rows", default=None)
    args = ap.parse_args()
    model = load_ckpt(args.ckpt)
    tasks = W.build_tasks()
    cands = W.grid_candidates(args.coef_range)[:args.pool]
    out = {"budget": args.budget, "pool": args.pool, "bce": bool(args.bce),
           "checkpoint": os.path.abspath(args.ckpt), "splits": {}}
    dump = []
    for split in ("train", "val", "test_interp", "test_wild"):
        rows = []
        for task in tasks:
            if task["split"] != split or not task.get("t0"):
                continue
            r = evaluate_task(model, task, cands, args.budget, args.bce)
            r["task"] = task["id"]
            rows.append(r)
            dump.append({"task": task["id"], "split": split, **r})
        s = summarize(rows)
        out["splits"][split] = s
        print(f"{split:12s} n={s['n']:3d} "
              f"value solved={s['value']['solved_rate']:.3f} "
              f"unique={s['value']['mean_unique']:.2f} "
              f"first={s['value']['mean_first_at']} | "
              f"base solved={s['baseline']['solved_rate']:.3f} "
              f"unique={s['baseline']['mean_unique']:.2f} "
              f"first={s['baseline']['mean_first_at']} | "
              f"d_solved={s['delta_solved']:+.3f} "
              f"d_unique={s['delta_unique']:+.2f}")
    if args.dump_rows:
        with open(args.dump_rows, "w") as fh:
            json.dump(dump, fh, indent=1)
    if args.out_json:
        with open(args.out_json, "w") as fh:
            json.dump(out, fh, indent=1)
            fh.write("\n")
        print(f"wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
