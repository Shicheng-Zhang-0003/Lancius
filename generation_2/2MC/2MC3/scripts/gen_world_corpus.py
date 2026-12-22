#!/usr/bin/env python3
"""2MC3 M3: corpus for a checker world model (predict residuals).

For each wild prompt and pure grid candidate, the exact residual of each
component at t0 is computed in exact rational arithmetic:

  r0 = a0*t0^2 + b0*t0 + c0,   r1 = a1*t0^2 + b1*t0 + c1

The world model learns (prompt, coefficients) -> (r0, r1) with scale-aware
interaction features a*t0^2 and b*t0 (computed in float), which is exactly
the arithmetic the M2 value head failed to learn.

  FEAT 14 = 4 prompt + 6 coefficients + [a0*t0^2, b0*t0, a1*t0^2, b1*t0]
  OUT   2 = exact residuals (r0, r1)

Usage:
  python3 generation_2/2MC/2MC3/scripts/gen_world_corpus.py \
      [--n-candidates 256] [--coef-range 2] [--out .../corpus_world_wild]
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

SPLIT_MAP = {"train": "train", "val": "val", "test_wild": "test"}


def world_features(task, coef):
    t0 = F(task["t0"])
    tf = float(t0)
    pf = W.C.features(t0.numerator, t0.denominator, task["distinct"])
    a0, b0, _c0, a1, b1, _c1 = coef
    inter = [float(a0) * tf * tf, float(b0) * tf,
             float(a1) * tf * tf, float(b1) * tf]
    return pf + [float(x) for x in coef] + inter


def exact_residuals(coef, t0: F):
    a0, b0, c0, a1, b1, c1 = coef
    return (a0 * t0 * t0 + b0 * t0 + c0, a1 * t0 * t0 + b1 * t0 + c1)


def newton_scale(t0: F):
    """||d r / d(a,b,c)|| for r = a*t0^2 + b*t0 + c (scale-invariant loss)."""
    t = float(t0)
    return (1.0 + t * t + t ** 4) ** 0.5


def build_split(tasks, split, n_candidates, coef_range, newton=False):
    cands = W.grid_candidates(coef_range)[:n_candidates]
    X, Y = [], []
    for task in tasks:
        if task["split"] != split or not task.get("t0"):
            continue
        t0 = F(task["t0"])
        for c0, c1 in cands:
            coef = tuple(F(x) for x in c0) + tuple(F(x) for x in c1)
            r0, r1 = exact_residuals(coef, t0)
            X.append(world_features(task, coef))
            if newton:
                g = newton_scale(t0)
                Y.append([float(r0) / g, float(r1) / g])
            else:
                Y.append([float(r0), float(r1)])
    X = np.asarray(X, dtype=np.float64).reshape(-1, 14)
    Y = np.asarray(Y, dtype=np.float64).reshape(-1, 2)
    # Clip absurd residual magnitudes for stable float targets; the sign and
    # relative magnitude are kept and the exact checker is unaffected.
    Y = np.clip(Y, -1e6, 1e6)
    return X, Y


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-candidates", type=int, default=256)
    ap.add_argument("--coef-range", type=int, default=2)
    ap.add_argument("--newton", action="store_true",
                    help="target r / ||dr/dcoef|| (scale-invariant distance)")
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(HERE), "corpus_world_wild"))
    args = ap.parse_args()
    tasks = W.build_tasks()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "corpus.hdr"), "w") as fh:
        fh.write("FEAT 14\nOUT 2\n")
        for src, dst in SPLIT_MAP.items():
            X, Y = build_split(tasks, src, args.n_candidates, args.coef_range,
                               args.newton)
            X.tofile(os.path.join(args.out, f"{dst}.X.bin"))
            Y.tofile(os.path.join(args.out, f"{dst}.Y.bin"))
            fh.write(f"N{dst.upper()} {len(X)}\n")
            print(f"{dst:5s} rows={len(X):6d} residual abs mean="
                  f"{float(np.mean(np.abs(Y))):.4g} "
                  f"exact-zero pairs={int(np.sum(np.all(Y == 0, axis=1)))}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
