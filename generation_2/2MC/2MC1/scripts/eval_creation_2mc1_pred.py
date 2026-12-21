#!/usr/bin/env python3
"""Evaluate a predicate-only 2MC1 creation model (FEAT 65 -> OUT 3).

The model creates [final_exact(53), any_wrong(57), local_exact(61)]
from the augmented content row (with 53/57/61 masked).  The verifier
label is then derived by the exact oracle rule applied to the
created predicates, so this reports per-family masked-coordinate MSE,
predicate accuracies, oracle agreement / balanced-acc / false-valid /
label-1 recall, plus content-permutation, content-zeroing and
context-permutation controls.

Usage: python3 generation_2/2MC/2MC1/scripts/eval_creation_2mc1_pred.py
       [--ckpt .../training_create_pred/best.bin]
       [--corpus corpus_create_pred|corpus_create_pred_sparse]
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
from eval_creation_2mc1 import MASK, load_ckpt, metrics, oracle_labels  # noqa: E402

BASE = os.path.join(HERE, "..")
SRC_L = os.path.join(BASE, "corpus_content")
META = os.path.join(SRC_L, "meta.json")
CONTENT = list(range(0, 50)) + [51, 52, 54, 56, 62, 63, 64]
CONTEXT = [50, 55, 58, 59, 60]
PRED = list(MASK)  # 53, 57, 61
FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
            "probability", "combinatorics", "geometry", "logic"]


def create_pred(model, Xraw):
    """Forward for OUT=3: masked normalized input -> raw predicate."""
    muX, sdX, muY, sdY, W1, b1, W2, b2, W3, b3 = model
    Xn = (Xraw - muX) / sdX
    Xn[:, PRED] = 0.0
    h1 = np.tanh(Xn @ W1 + b1)
    h2 = np.tanh(h1 @ W2 + b2)
    z = h2 @ W3 + b3
    if getattr(model, "skip_W", None) is not None:
        z = z + Xn @ model.skip_W + model.skip_b
    return z * sdY + muY


def created_rows(X, pred):
    rows = X.copy()
    rows[:, PRED] = pred
    return rows


def _sigmoid(z):
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def load_split(corpus):
    X = np.fromfile(os.path.join(BASE, corpus, "test.X.bin"),
                    dtype=np.float64).reshape(-1, 65)
    Y = np.fromfile(os.path.join(BASE, corpus, "test.Y.bin"),
                    dtype=np.float64).reshape(-1, 3)
    L = np.fromfile(os.path.join(SRC_L, "test.L.bin"), dtype=np.int32)
    A = np.fromfile(os.path.join(SRC_L, "test.A.bin"), dtype=np.int32)
    meta = json.load(open(META))
    fam = np.array([meta["algo_families"][a] for a in A])
    return X, Y, L, fam


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default=os.path.join(
        BASE, "training_create_pred", "best.bin"))
    ap.add_argument("--corpus", default="corpus_create_pred")
    ap.add_argument("--bce", action="store_true",
                    help="checkpoint stores logits; apply sigmoid")
    args = ap.parse_args()
    if not os.path.exists(args.ckpt):
        print(f"FAIL: checkpoint not found: {args.ckpt}")
        return 1
    model = load_ckpt(args.ckpt)
    X, Y, L, fam = load_split(args.corpus)
    pred = create_pred(model, X)
    if args.bce:
        pred = _sigmoid(pred)
    rows = created_rows(X, pred)
    P = oracle_labels(rows)
    rng = np.random.default_rng(2026)

    def pred_mse(p, m=slice(None)):
        return float(np.mean((p[m] - Y[m]) ** 2))

    def pred_acc(p):
        return np.mean((p >= 0.5) == (Y >= 0.5), axis=0)

    print(f"predicate MSE {pred_mse(pred):.5f}  "
          f"acc(53,57,61) {pred_acc(pred)}")
    print(f"{'family':16s} {'n':>6s} {'predMSE':>8s} {'agree':>6s} "
          f"{'bacc':>6s} {'fvalid':>7s} {'lab1rec':>8s}")
    for f in FAMILIES:
        m = fam == f
        if not m.any():
            continue
        _ag, ba, fv = metrics(L[m], rows[m])
        mm = pred_mse(pred, m)
        l1 = L[m] == 1
        rec1 = float(np.mean(P[m][l1] == 1)) if l1.any() else float("nan")
        print(f"{f:16s} {int(m.sum()):6d} {mm:8.5f} {_ag:6.3f} "
              f"{ba:6.3f} {fv:7.3f} {rec1:8.3f}")
    mm = pred_mse(pred)
    _ag, ba, fv = metrics(L, rows)
    print(f"{'POOLED':16s} {len(L):6d} {mm:8.5f} {_ag:6.3f} "
          f"{ba:6.3f} {fv:7.3f} "
          f"{float(np.mean(P[L == 1] == 1)):8.3f}")
    print("true hist   ", np.bincount(L, minlength=5))
    print("created hist", np.bincount(P, minlength=5))
    print("per-label recall:",
          [round(float(np.mean(P[L == c] == c)), 3) for c in range(5)])

    Xp = X.copy()
    Xp[:, CONTENT] = X[rng.permutation(len(X))][:, CONTENT]
    Xz = X.copy(); Xz[:, CONTENT] = 0.0
    Xc = X.copy()
    Xc[:, CONTEXT] = X[rng.permutation(len(X))][:, CONTEXT]
    for name, Xi in (("content-permuted", Xp), ("content-zeroed", Xz),
                     ("context-permuted", Xc)):
        pi = create_pred(model, Xi)
        if args.bce:
            pi = _sigmoid(pi)
        ri = created_rows(Xi, pi)
        print(f"bacc {name:18s} {metrics(L, ri)[1]:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
