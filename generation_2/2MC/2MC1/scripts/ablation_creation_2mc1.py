#!/usr/bin/env python3
"""
2MC1 bottleneck ablation: how much of the creation models'
discrimination survives when the sparse context is destroyed?

Design (per family, I7 test split):
  baseline      rows as-is
  shuffle-all   context coords {50,55,58,59,60} permuted across rows
  shuffle-55    only coord 55 (undecidable) permuted
  shuffle-50    only coord 50 (struct-ok) permuted
  family-mode   context replaced by the family's modal row context
                (every row gets the same context: the prior-only limit)

Metric per condition: balanced accuracy of created-label==4 as a
classifier of true==4, plus masked MSE. If accuracy collapses under
shuffle-all but survives shuffle-50/55 individually, the signal is
proven to live in the predicate context bits — the augmented
content representation (2MC2+) is then justified by measurement.

Usage: python3 generation_2/2MC/2MC1/scripts/ablation_creation_2mc1.py [--n 300]
Exit 0 always (measurement); FAIL lines only on bridge/load errors.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M8"))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M1"))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M4", "scripts"))

import solve as S  # noqa: E402
from eval_2m4_all import load_musd, load_split  # noqa: E402

MODELS = os.path.join(REPO, "generation_2", "2M", "2M8", "models")
CORPUS = os.path.join(REPO, "generation_1", "I7", "corpus")
MASK = (53, 57, 61)
CONTEXT = (50, 55, 58, 59, 60)


def balanced_acc(tp, fn, fp, tn):
    return 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp))


def run_condition(creates, fam, raw, labels, name):
    mses = []
    tp = fn = fp = tn = 0
    for i in range(len(raw)):
        c = creates.create(fam, raw[i])
        if c is None:
            continue
        mses.append([float((c[k] - raw[i][k]) ** 2) for k in MASK])
        lab = S._oracle_label_raw(c)
        if labels[i] == 4 and lab == 4:
            tp += 1
        elif labels[i] == 4:
            fn += 1
        elif lab == 4:
            fp += 1
        else:
            tn += 1
    mmse = float(np.mean(mses)) if mses else float("nan")
    return balanced_acc(tp, fn, fp, tn), mmse


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    creates = S.CreateBridge(models_dir=MODELS)
    if not creates.available:
        print("FAIL: creation bridge unavailable")
        return 1
    mu, sd = load_musd(CORPUS)
    rng = np.random.default_rng(2026)
    print(f"{'family':16s} {'base':>7s} {'shuf-all':>9s} {'shuf-55':>8s} "
          f"{'shuf-50':>8s} {'fam-mode':>9s}   (balanced acc; MSE base->shuf-all)")
    for fam in S.FAMILIES:
        X, L, _S = load_split(CORPUS, fam, "test", args.n, mu, sd)
        raw = X * sd + mu
        labels = [int(x) for x in L]
        n = len(raw)
        perm_all = rng.permutation(n)
        perm_55 = rng.permutation(n)
        perm_50 = rng.permutation(n)
        mode_row = np.median(raw, axis=0)

        def variant(coords, perm):
            out = raw.copy()
            out[:, list(coords)] = raw[perm][:, list(coords)]
            return out

        v_all = variant(CONTEXT, perm_all)
        v_55 = variant((55,), perm_55)
        v_50 = variant((50,), perm_50)
        v_mode = raw.copy()
        v_mode[:, list(CONTEXT)] = mode_row[list(CONTEXT)]

        b0, m0 = run_condition(creates, fam, raw, labels, "base")
        b1, m1 = run_condition(creates, fam, v_all, labels, "shuf-all")
        b2, _ = run_condition(creates, fam, v_55, labels, "shuf-55")
        b3, _ = run_condition(creates, fam, v_50, labels, "shuf-50")
        b4, _ = run_condition(creates, fam, v_mode, labels, "fam-mode")
        print(f"{fam:16s} {b0:7.3f} {b1:9.3f} {b2:8.3f} {b3:8.3f} {b4:9.3f}   "
              f"MSE {m0:.4f} -> {m1:.4f}")
    creates.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
