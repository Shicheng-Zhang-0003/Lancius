#!/usr/bin/env python3
"""Evaluate the 2MC1 content-augmented creation model.

Checkpoint forward (masked 53/57/61) on the content corpus test
split (algorithm-held-out).  Per-family (via A-bin algo index ->
family) masked MSE / oracle agreement / balanced-acc / false-valid /
label-1 recall, pooled label histogram, plus controls:
  - content permutation  (coords 0-49,62-64 shuffled across rows)
  - content zeroed       (sparse-context-only ablation)
  - context permutation  (coords 50,55,58,59,60 shuffled)
Balanced-acc must collapse under content permutation/zeroing if the
model genuinely reads content.

Usage: python3 generation_2/2MC/2MC1/scripts/eval_creation_2mc1_content.py
       [--ckpt .../training_create_content/best.bin]
Exit 0 always (measurement); FAIL only on load errors.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_creation_2mc1 import MASK, create, load_ckpt, metrics, oracle_labels  # noqa: E402

BASE = os.path.join(HERE, "..")
SRC_X = os.path.join(BASE, "corpus_create_content")
SRC_L = os.path.join(BASE, "corpus_content")
META = os.path.join(SRC_L, "meta.json")
CONTENT = list(range(0, 50)) + [51, 52, 54, 56, 62, 63, 64]
CONTEXT = [50, 55, 58, 59, 60]
FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
            "probability", "combinatorics", "geometry", "logic"]


def load_split():
    X = np.fromfile(os.path.join(SRC_X, "test.X.bin"),
                    dtype=np.float64).reshape(-1, 65)
    L = np.fromfile(os.path.join(SRC_L, "test.L.bin"), dtype=np.int32)
    A = np.fromfile(os.path.join(SRC_L, "test.A.bin"), dtype=np.int32)
    meta = json.load(open(META))
    fam = np.array([meta["algo_families"][a] for a in A])
    return X, L, fam


def bacc_of(L, F):
    return metrics(L, F)[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default=os.path.join(
        BASE, "training_create_content", "best.bin"))
    args = ap.parse_args()
    if not os.path.exists(args.ckpt):
        print(f"FAIL: checkpoint not found: {args.ckpt}")
        return 1
    model = load_ckpt(args.ckpt)
    X, L, fam = load_split()
    F = create(model, X)
    P = oracle_labels(F)
    rng = np.random.default_rng(2026)

    print(f"{'family':16s} {'n':>6s} {'maskMSE':>8s} {'agree':>6s} "
          f"{'bacc':>6s} {'fvalid':>7s} {'lab1rec':>8s}")
    for f in FAMILIES:
        m = fam == f
        if not m.any():
            continue
        _ag, ba, fv = metrics(L[m], F[m])
        mm = float(np.mean((F[m][:, list(MASK)] - X[m][:, list(MASK)]) ** 2))
        l1 = L[m] == 1
        rec1 = float(np.mean(P[m][l1] == 1)) if l1.any() else float("nan")
        print(f"{f:16s} {int(m.sum()):6d} {mm:8.4f} {_ag:6.3f} "
              f"{ba:6.3f} {fv:7.3f} {rec1:8.3f}")
    mm = float(np.mean((F[:, list(MASK)] - X[:, list(MASK)]) ** 2))
    _ag, ba, fv = metrics(L, F)
    print(f"{'POOLED':16s} {len(L):6d} {mm:8.4f} {_ag:6.3f} "
          f"{ba:6.3f} {fv:7.3f} "
          f"{float(np.mean(P[L == 1] == 1)):8.3f}")
    print("true hist   ", np.bincount(L, minlength=5))
    print("created hist", np.bincount(P, minlength=5))
    print("per-label recall:",
          [round(float(np.mean(P[L == c] == c)), 3) for c in range(5)])

    Xp = X.copy()
    Xp[:, CONTENT] = X[rng.permutation(len(X))][:, CONTENT]
    print(f"bacc content-permuted: {bacc_of(L, create(model, Xp)):.3f}")
    Xz = X.copy(); Xz[:, CONTENT] = 0.0
    print(f"bacc content-zeroed:   {bacc_of(L, create(model, Xz)):.3f}")
    Xc = X.copy()
    Xc[:, CONTEXT] = X[rng.permutation(len(X))][:, CONTEXT]
    print(f"bacc context-permuted: {bacc_of(L, create(model, Xc)):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
