#!/usr/bin/env python3
"""2MC3 M10: semantic loss / t-norm decoder over the I6 label rule.

The exact I6 label rule is a Boolean circuit over seven bits
(struct_ok, final_exact, undecidable, any_wrong, overall, local_exact,
is_final).  This script:

  1. enumerates the 2^7 bit assignments and derives the class formula for
     each label (DNF over assignments),
  2. relaxes the model's three predicate outputs with a t-norm
     (product or Łukasiewicz) while context bits stay exact,
  3. compares the t-norm decoder (argmax class probability) and the
     semantic log-loss against the current pipeline (threshold at 0.5 ->
     exact oracle rule).

No training: this measures whether the circuit decoder is better than
thresholding the same network outputs.

Usage:
  python3 generation_2/2MC/2MC3/scripts/semantic_loss_2mc2_pred.py \
      [--family algebra] [--corpus DIR] [--ckpt PATH] [--tnorm product]
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2MC", "2MC1",
                                "scripts"))
sys.path.insert(0, HERE)
from eval_creation_2mc1 import load_ckpt, metrics, oracle_labels  # noqa: E402
from eval_creation_2mc1_pred import PRED, create_pred  # noqa: E402
import wild_common as W  # noqa: E402

FAMILY_IDS = {"algebra": 0, "calculus": 1, "linear_algebra": 2,
              "number_theory": 3, "probability": 4, "combinatorics": 5,
              "geometry": 6, "logic": 7}
BITS = ("struct", "final", "undec", "nwrong", "overall", "local", "isfinal")


def oracle_bool(bits):
    struct, final, undec, nwrong, overall, local, isfinal = bits
    lab = 4
    if nwrong and not local and final:
        lab = 3
    nf = not final
    if nf and isfinal and not local:
        lab = 1
    if nf and not (isfinal and not local):
        lab = 4
    if overall and not final:
        lab = 1
    if overall and final and nwrong:
        lab = 3
    if overall and final and not nwrong:
        lab = 4
    if not struct:
        lab = 0
    if undec:
        lab = 2
    return lab


def class_assignments():
    out = {k: [] for k in range(5)}
    for bits in itertools.product((False, True), repeat=7):
        out[oracle_bool(bits)].append(bits)
    return out


def lit_prob(bit_value, prob, exact):
    if exact is not None:
        return 1.0 if bit_value == exact else 0.0
    return prob if bit_value else 1.0 - prob


def conj_prob(assign, probs, exacts, tnorm):
    lits = [lit_prob(a, probs[i], exacts[i]) for i, a in enumerate(assign)]
    if tnorm == "product":
        return float(np.prod(lits))
    return max(0.0, sum(lits) - (len(lits) - 1))


def disj_probs(conjs, tnorm):
    if tnorm == "product":
        return 1.0 - np.prod([1.0 - c for c in conjs])
    return min(1.0, float(np.sum(conjs)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", default="algebra")
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--ckpt", default=os.path.join(
        REPO, "generation_2", "2MC", "2MC2",
        "training_v2_pooled_small", "best.bin"))
    ap.add_argument("--tnorm", default="product",
                    choices=("product", "lukasiewicz"))
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()
    if args.corpus is None:
        args.corpus = os.path.join(REPO, "generation_2", "2MC", "2MC2",
                                  f"corpus_v2_family_"
                                  f"{FAMILY_IDS[args.family]}_{args.family}")
    model = load_ckpt(args.ckpt)
    X = np.fromfile(os.path.join(args.corpus, "test.X.bin"),
                    dtype=np.float64).reshape(-1, 65)
    Y = np.fromfile(os.path.join(args.corpus, "test.Y.bin"),
                    dtype=np.float64).reshape(-1, 3)
    L = np.fromfile(os.path.join(args.corpus, "test.L.bin"), dtype=np.int32)
    raw = create_pred(model, X)
    prob = np.clip(raw, 0.0, 1.0)
    formulas = class_assignments()

    # exact context bits (inputs) and relaxed predicate bits
    exacts = [X[:, 50] >= 0.5, None, X[:, 55] >= 0.5, None,
              X[:, 59] >= 0.5, None, X[:, 60] >= 0.5]
    # predicate order in the model output: 53 final, 57 nwrong, 61 local
    pred_idx = {1: 0, 3: 1, 5: 2}
    phi = np.zeros((len(X), 5))
    for k, assigns in formulas.items():
        for r in range(len(X)):
            probs = [prob[r, pred_idx[i]] if i in pred_idx else 0.0
                     for i in range(7)]
            ex_r = [e[r] if e is not None else None for e in exacts]
            conjs = [conj_prob(a, probs, ex_r, args.tnorm)
                     for a in assigns]
            phi[r, k] = disj_probs(conjs, args.tnorm)
    phi /= np.maximum(phi.sum(axis=1, keepdims=True), 1e-12)
    dec = phi.argmax(axis=1)

    rows = X.copy(); rows[:, PRED] = raw
    agree_thr, bacc_thr, fv_thr = metrics(L, rows)
    agree_dec, bacc_dec, fv_dec, l1_dec = label_metrics(L, dec)
    l1 = L == 1
    l1_thr = float(np.mean(oracle_labels(rows)[l1] == 1)) if l1.any() else None
    true_phi = phi[np.arange(len(L)), L]
    sem = float(-np.mean(np.log(true_phi + 1e-12)))
    bce = float(-np.mean(Y * np.log(prob + 1e-12)
                         + (1 - Y) * np.log(1 - prob + 1e-12)))
    out = {"family": args.family, "tnorm": args.tnorm, "n": len(L),
           "threshold_oracle": {"agreement": agree_thr, "bacc": bacc_thr,
                                "false_valid": fv_thr, "l1rec": l1_thr},
           "tnorm_decoder": {"agreement": agree_dec, "bacc": bacc_dec,
                             "false_valid": fv_dec, "l1rec": l1_dec},
           "semantic_logloss": sem, "predicate_bce": bce}
    print(f"family={args.family} tnorm={args.tnorm} n={len(L)}")
    print(f"threshold+oracle  agree={agree_thr:.4f} bacc={bacc_thr:.4f} "
          f"fvalid={fv_thr:.4f} l1rec={l1_thr}")
    print(f"tnorm decoder     agree={agree_dec:.4f} bacc={bacc_dec:.4f} "
          f"fvalid={fv_dec:.4f} l1rec={l1_dec}")
    print(f"semantic logloss={sem:.4f}  predicate BCE={bce:.4f}")
    if args.out_json:
        with open(args.out_json, "w") as fh:
            json.dump(out, fh, indent=1)
            fh.write("\n")
    return 0


def label_metrics(true, pred):
    """Same shape as eval_creation_2mc1.metrics but on label vectors."""
    agree = float(np.mean(pred == true))
    tp = int(np.sum((true == 4) & (pred == 4)))
    fn = int(np.sum((true == 4) & (pred != 4)))
    fp = int(np.sum((true != 4) & (pred == 4)))
    tn = int(np.sum((true != 4) & (pred != 4)))
    bacc = 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp))
    fv = fp / max(1, fp + tn)
    l1 = true == 1
    l1rec = float(np.mean(pred[l1] == 1)) if l1.any() else None
    return agree, bacc, fv, l1rec


if __name__ == "__main__":
    raise SystemExit(main())
