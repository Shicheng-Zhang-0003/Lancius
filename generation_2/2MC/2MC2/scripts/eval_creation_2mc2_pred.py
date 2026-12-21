#!/usr/bin/env python3
"""Evaluate a 2MC2 per-family predicate-creation model (FEAT 65 -> OUT 3).

Reads a family corpus produced by prepare_family_pred_corpus_2mc2.py and a
train_create checkpoint, recreates the three masked derivation predicates
(53 final_exact, 57 any_wrong, 61 local_exact), derives the I6 five-class
label through the exact oracle rule, and reports the P0 contract metrics:
predicate MSE/accuracy, oracle agreement, balanced accuracy, false-valid,
label-1 recall, per-label recall/hist, controls, and per-algorithm worst
cases (n >= 100).

Usage:
  python3 generation_2/2MC/2MC2/scripts/eval_creation_2mc2_pred.py \
      --family algebra \
      --ckpt generation_2/2MC/2MC2/training_create_2mc2_algebra_small/best.bin
Exit 0 on successful evaluation; FAIL only on load errors.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2MC", "2MC1",
                                "scripts"))
from eval_creation_2mc1 import load_ckpt, metrics, oracle_labels  # noqa: E402
from eval_creation_2mc1_pred import (CONTENT, CONTEXT, PRED,  # noqa: E402
                                     create_pred)

BASE = os.path.abspath(os.path.join(HERE, ".."))
FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
            "probability", "combinatorics", "geometry", "logic"]
FAMILY_IDS = {name: i for i, name in enumerate(FAMILIES)}
CONTENT_META = os.path.join(REPO, "generation_2", "2MC", "2MC1",
                            "corpus_content", "meta.json")


def _sigmoid(z):
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _finish_pred(pred, bce):
    return _sigmoid(pred) if bce else pred


def _rows_with_pred(X, pred, bce, thresholds):
    rows = X.copy()
    if bce:
        pred = _sigmoid(pred)
    if thresholds is None:
        rows[:, PRED] = pred
    else:
        rows[:, PRED] = (pred >= np.asarray(thresholds,
                                            dtype=np.float64)).astype(float)
    return rows


def find_corpus(family: str, explicit: str | None):
    if explicit:
        return explicit
    fid = FAMILY_IDS[family]
    return os.path.join(BASE, f"corpus_family_{fid}_{family}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", required=True, choices=FAMILIES)
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--bce", action="store_true",
                    help="checkpoint stores logits; apply sigmoid to predictions")
    ap.add_argument("--thresholds", default=None,
                    help="comma-separated t53,t57,t61 decision thresholds "
                         "(default: raw continuity, oracle threshold 0.5)")
    args = ap.parse_args()
    thresholds = None
    if args.thresholds:
        thresholds = [float(x) for x in args.thresholds.split(",")]
        if len(thresholds) != 3:
            print("FAIL: --thresholds expects 3 comma-separated values")
            return 2
    corpus = find_corpus(args.family, args.corpus)
    if args.ckpt is None:
        args.ckpt = os.path.join(BASE, f"training_create_2mc2_"
                                 f"{args.family}_small", "best.bin")
    if not os.path.exists(args.ckpt):
        print(f"FAIL: checkpoint not found: {args.ckpt}")
        return 1
    if not os.path.exists(os.path.join(corpus, "test.X.bin")):
        print(f"FAIL: family corpus not found: {corpus}")
        return 1
    model = load_ckpt(args.ckpt)
    X = np.fromfile(os.path.join(corpus, "test.X.bin"),
                    dtype=np.float64).reshape(-1, 65)
    Y = np.fromfile(os.path.join(corpus, "test.Y.bin"),
                    dtype=np.float64).reshape(-1, 3)
    L = np.fromfile(os.path.join(corpus, "test.L.bin"), dtype=np.int32)
    A = np.fromfile(os.path.join(corpus, "test.A.bin"), dtype=np.int32)
    S = np.fromfile(os.path.join(corpus, "test.S.bin"), dtype=np.int32)
    meta_path = os.path.join(corpus, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    rng = np.random.default_rng(2026)
    raw_pred = create_pred(model, X)
    pred = _finish_pred(raw_pred, args.bce)
    rows = _rows_with_pred(X, raw_pred, args.bce, thresholds)
    P = oracle_labels(rows)
    agree, bacc, fv = metrics(L, rows)
    pmse = float(np.mean((pred - Y) ** 2))
    mae = float(np.mean(np.abs(pred - Y)))
    th = ([0.5, 0.5, 0.5] if thresholds is None else thresholds)
    pacc = [float(np.mean((pred[:, i] >= th[i]) == (Y[:, i] >= 0.5)))
            for i in range(3)]
    l1 = L == 1
    l1rec = float(np.mean(P[l1] == 1)) if l1.any() else float("nan")
    l1n = int(l1.sum())
    l1created = int(np.sum(P == 1))
    print(f"family={args.family} n={len(L)} ckpt={os.path.abspath(args.ckpt)}")
    print(f"predMSE={pmse:.6f} predMAE={mae:.6f} "
          f"predAcc(53,57,61)={pacc}")
    print(f"oracleAgreement={agree:.4f} balancedAcc={bacc:.4f} "
          f"falseValid={fv:.4f} label1Recall={l1rec:.4f} "
          f"(label1 n={l1n}, created={l1created})")
    print("true hist   ", np.bincount(L, minlength=5).tolist())
    print("created hist", np.bincount(P, minlength=5).tolist())
    print("per-label recall:",
          [round(float(np.mean(P[L == c] == c)), 4) if np.any(L == c)
           else None for c in range(5)])

    # Controls: content permuted, content zeroed, context permuted.
    Xp = X.copy()
    Xp[:, CONTENT] = X[rng.permutation(len(X))][:, CONTENT]
    Xz = X.copy(); Xz[:, CONTENT] = 0.0
    Xc = X.copy()
    Xc[:, CONTEXT] = X[rng.permutation(len(X))][:, CONTEXT]
    controls = {}
    for name, Xi in (("content_permuted", Xp), ("content_zeroed", Xz),
                     ("context_permuted", Xc)):
        ri = _rows_with_pred(Xi, create_pred(model, Xi), args.bce, thresholds)
        _ag, ba, fvi = metrics(L, ri)
        controls[name] = {"balanced_acc": ba, "false_valid": fvi,
                          "agreement": _ag}
        print(f"control {name:16s} agree={_ag:.4f} bacc={ba:.4f} "
              f"falseValid={fvi:.4f}")
    content_drop = bacc - controls["content_permuted"]["balanced_acc"]
    print(f"relative content-permuted bacc drop = {content_drop:.4f} "
          f"(clean {bacc:.4f} -> {controls['content_permuted']['balanced_acc']:.4f})")

    # Per-algorithm worst cases (n >= 100).  A indices are source corpus
    # algorithm indices; names come from the content corpus meta.
    algo_names = None
    if os.path.exists(CONTENT_META):
        cm = json.load(open(CONTENT_META))
        algo_names = cm.get("algo_names")
    per_algo = []
    for a in sorted(set(int(x) for x in A)):
        m = A == a
        if int(m.sum()) < 100:
            continue
        ag, ba, fvi = metrics(L[m], rows[m])
        rec1 = (float(np.mean(P[m][L[m] == 1] == 1))
                if np.any(L[m] == 1) else None)
        name = (algo_names[a] if algo_names and a < len(algo_names)
                else f"algo_{a}")
        per_algo.append({"algo": name, "idx": a, "n": int(m.sum()),
                         "agree": ag, "balanced_acc": ba,
                         "false_valid": fvi, "label1_recall": rec1})
    per_algo.sort(key=lambda r: (r["balanced_acc"], r["agree"]))
    print(f"per-algo worst cases (n>=100, {len(per_algo)} algos):")
    for r in per_algo[:5]:
        print(f"  {r['algo']:28s} n={r['n']:5d} agree={r['agree']:.4f} "
              f"bacc={r['balanced_acc']:.4f} "
              f"fvalid={r['false_valid']:.4f} "
              f"l1rec={r['label1_recall']}")

    out = {
        "family": args.family,
        "corpus": os.path.abspath(corpus),
        "checkpoint": os.path.abspath(args.ckpt),
        "n": int(len(L)),
        "pred_mse": pmse, "pred_mae": mae,
        "pred_acc": pacc,
        "oracle_agreement": agree, "balanced_acc": bacc,
        "false_valid": fv, "label1_recall": l1rec,
        "bce": bool(args.bce),
        "thresholds": thresholds,
        "label1_n": l1n, "label1_created": l1created,
        "true_hist": np.bincount(L, minlength=5).tolist(),
        "created_hist": np.bincount(P, minlength=5).tolist(),
        "controls": controls,
        "content_drop": content_drop,
        "per_algo_worst": per_algo[:10],
    }
    if args.out_json:
        with open(args.out_json, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
