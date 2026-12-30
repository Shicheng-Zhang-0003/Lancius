#!/usr/bin/env python3
"""2MC3 M3: use the checker world model to repair candidates.

Proposal: pick (a0, b0, a1, b1) from a bounded integer grid.  The world
model predicts the residuals (r0, r1); repair sets

  c0 = -r0_hat,  c1 = -r1_hat

so the repaired polynomial should vanish at t0 if the world model is
accurate.  The exact checker decides acceptance.  Two references:

  exact repair  c0 = -(a0*t0^2 + b0*t0) exactly (symbolic ceiling)
  raw candidate no repair (the M1/M2 floor)

Reports acceptance and distinct witnesses per split for the world-model
repair vs the exact-repair ceiling.  No acceptance comes from the model.

Usage:
  python3 generation_2/2MC/2MC3/scripts/eval_world_repair.py \
      --ckpt generation_2/2MC/2MC3/training_world_wild/best.bin \
      [--budget 64] [--out-json PATH]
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
from gen_world_corpus import world_features  # noqa: E402


def world_forward(model, X):
    muX, sdX, muY, sdY, W1, b1, W2, b2, W3, b3 = model
    Xn = (X - muX) / sdX
    h1 = np.tanh(Xn @ W1 + b1)
    h2 = np.tanh(h1 @ W2 + b2)
    z = h2 @ W3 + b3
    if getattr(model, "skip_W", None) is not None:
        z = z + Xn @ model.skip_W + model.skip_b
    return z * sdY + muY


def _norm_pair(c0, c1):
    return (W.normalize_poly(c0), W.normalize_poly(c1))


def proposal_pairs(grid=2):
    # (0, 0) is excluded: a zero component violates the contract.
    vals = [(a, b) for a in range(-grid, grid + 1)
            for b in range(-grid, grid + 1) if (a, b) != (0, 0)]
    vals.sort(key=lambda v: (abs(v[0]) + abs(v[1]), v))
    pairs = [(v0, v1) for v0 in vals for v1 in vals]
    pairs.sort(key=lambda pr: (abs(pr[0][0]) + abs(pr[0][1])
                               + abs(pr[1][0]) + abs(pr[1][1]), pr))
    return pairs


def newton_scale(t0: F):
    t = float(t0)
    return (1.0 + t * t + t ** 4) ** 0.5


def run_task(predict, task, pairs, budget, grid, newton=False):
    t0 = F(task["t0"])
    d = task["distinct"]
    pf = W.C.features(t0.numerator, t0.denominator, d)
    coefs = [(a0, b0, 0, a1, b1, 0) for (a0, b0), (a1, b1) in pairs]
    feats = np.asarray([world_features(task, c) for c in coefs],
                       dtype=np.float64)
    rhat = predict(feats)
    if newton:
        rhat = rhat * newton_scale(t0)
    order = np.argsort(np.abs(rhat).sum(axis=1))
    out = {}
    for tag in ("world", "exact"):
        calls, accepted, first = 0, set(), None
        for i in order:
            if calls >= budget:
                break
            a0, b0, _c0, a1, b1, _c1 = coefs[i]
            if tag == "world":
                c0 = F(-rhat[i, 0]).limit_denominator(10 ** 6)
                c1 = F(-rhat[i, 1]).limit_denominator(10 ** 6)
            else:
                c0 = -(a0 * t0 * t0 + b0 * t0)
                c1 = -(a1 * t0 * t0 + b1 * t0)
            coef = (F(a0), F(b0), c0, F(a1), F(b1), c1)
            # Invalid-by-construction candidates (zero or proportional
            # components) are not sent to the checker and do not consume
            # the checker-call budget.
            if W.C.poly_is_zero(coef[0:3]) or W.C.poly_is_zero(coef[3:6]):
                continue
            if d and W.C.poly_proportional(coef[0:3], coef[3:6]):
                continue
            calls += 1
            res = W.check_candidate(W.C.format_candidate(coef), t0, d)
            if res["accepted"]:
                if first is None:
                    first = calls
                accepted.add(_norm_pair(coef[0:3], coef[3:6]))
        out[tag] = {"solved": bool(accepted), "unique": len(accepted),
                    "first_at": first}
    return out


def summarize(rows):
    n = len(rows)
    out = {"n": n}
    for k in ("world", "exact"):
        solved = [r[k] for r in rows if r[k]["solved"]]
        out[k] = {"solved_rate": round(len(solved) / max(1, n), 4),
                  "mean_unique": round(float(np.mean(
                      [r[k]["unique"] for r in rows])), 3),
                  "mean_first_at": (round(float(np.mean(
                      [r["first_at"] for r in solved])), 2)
                      if solved else None)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--ols", action="store_true",
                    help="fit a least-squares world model on the corpus train "
                         "split instead of loading the MLP checkpoint")
    ap.add_argument("--corpus-world", default=os.path.join(
        os.path.dirname(HERE), "corpus_world_wild"))
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--grid", type=int, default=2)
    ap.add_argument("--newton", action="store_true",
                    help="checkpoint predicts r/||J||; rescale for repair")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()
    if args.ols:
        cw = args.corpus_world
        Xtr = np.fromfile(os.path.join(cw, "train.X.bin"),
                          dtype=np.float64).reshape(-1, 14)
        Ytr = np.fromfile(os.path.join(cw, "train.Y.bin"),
                          dtype=np.float64).reshape(-1, 2)
        w, _res, _rank, _sv = np.linalg.lstsq(Xtr, Ytr, rcond=None)

        def predict(feats):
            return feats @ w
    else:
        if not args.ckpt:
            ap.error("--ckpt is required unless --ols is set")
        model = load_ckpt(args.ckpt)

        def predict(feats):
            return world_forward(model, feats)
    tasks = W.build_tasks()
    pairs = proposal_pairs(args.grid)
    out = {"checkpoint": (os.path.abspath(args.ckpt) if args.ckpt else None),
           "ols": bool(args.ols),
           "budget": args.budget, "splits": {}}
    for split in ("train", "val", "test_interp", "test_wild"):
        rows = [run_task(predict, t, pairs, args.budget, args.grid,
                         args.newton)
                for t in tasks
                if t["split"] == split and t.get("t0")]
        s = summarize(rows)
        out["splits"][split] = s
        print(f"{split:12s} n={s['n']:3d} "
              f"world solved={s['world']['solved_rate']:.3f} "
              f"unique={s['world']['mean_unique']:.2f} "
              f"first={s['world']['mean_first_at']} | "
              f"exact solved={s['exact']['solved_rate']:.3f} "
              f"unique={s['exact']['mean_unique']:.2f} "
              f"first={s['exact']['mean_first_at']}")
    if args.out_json:
        with open(args.out_json, "w") as fh:
            json.dump(out, fh, indent=1)
            fh.write("\n")
        print(f"wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
