#!/usr/bin/env python3
"""2MC3 M10b: train with semantic loss vs predicate BCE (isolated A/B).

Same data (2MC2 family corpus), same MLP shape, same seed and optimizer;
only the objective differs:

  bce       -mean[ y log p + (1-y) log(1-p) ] over the three predicates
  semantic  -log phi_true(p) under the product t-norm DNF of the exact I6
            label rule, with context bits (50/55/59/60) held exact

Reports the exact-oracle metrics from thresholded predicates and from the
t-norm class decoder on the held-out test split.

This is research glue (a numpy trainer) to settle the objective question
before wiring a C loss op into the main trainer.

Usage:
  python3 generation_2/2MC/2MC3/scripts/train_semantic_ab.py \
      [--family algebra] [--epochs 30] [--hidden 128]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "generation_2", "2MC", "2MC1",
                                "scripts"))
from eval_creation_2mc1 import metrics, oracle_labels  # noqa: E402
from eval_creation_2mc1_pred import PRED  # noqa: E402
from semantic_loss_2mc2_pred import (class_assignments, label_metrics,  # noqa: E402
                                     oracle_bool)
import wild_common as W  # noqa: E402

FAMILY_IDS = {"algebra": 0, "calculus": 1, "linear_algebra": 2,
              "number_theory": 3}
PRED_IDX = {1: 0, 3: 1, 5: 2}  # bit index -> model output


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def load_split(corpus, name):
    X = np.fromfile(os.path.join(corpus, f"{name}.X.bin"),
                    dtype=np.float64).reshape(-1, 65)
    Y = np.fromfile(os.path.join(corpus, f"{name}.Y.bin"),
                    dtype=np.float64).reshape(-1, 3)
    L = np.fromfile(os.path.join(corpus, f"{name}.L.bin"), dtype=np.int32)
    return X, Y, L


def context_bits(X):
    return np.stack([X[:, 50] >= 0.5, X[:, 55] >= 0.5, X[:, 59] >= 0.5,
                     X[:, 60] >= 0.5], axis=1)


class MLP:
    def __init__(self, nin, nh, nout, rng):
        self.P = {
            "W1": rng.normal(0, np.sqrt(2 / nin), (nin, nh)), "b1": np.zeros(nh),
            "W2": rng.normal(0, np.sqrt(2 / nh), (nh, nh)), "b2": np.zeros(nh),
            "W3": rng.normal(0, np.sqrt(2 / nh), (nh, nout)), "b3": np.zeros(nout),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.t = 0

    def forward(self, x):
        P = self.P
        z1 = x @ P["W1"] + P["b1"]; h1 = np.tanh(z1)
        z2 = h1 @ P["W2"] + P["b2"]; h2 = np.tanh(z2)
        return z1, h1, z2, h2, h2 @ P["W3"] + P["b3"]

    def backward(self, x, dz, cache):
        z1, h1, z2, h2, _z3 = cache
        P = self.P
        G = {"W3": h2.T @ dz, "b3": dz.sum(0)}
        dh2 = (dz @ P["W3"].T) * (1 - h2 * h2)
        G["W2"] = h1.T @ dh2; G["b2"] = dh2.sum(0)
        dh1 = (dh2 @ P["W2"].T) * (1 - h1 * h1)
        G["W1"] = x.T @ dh1; G["b1"] = dh1.sum(0)
        return G

    def step(self, G, lr):
        self.t += 1
        for k, g in G.items():
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            self.P[k] -= lr * (self.m[k] / (1 - 0.9 ** self.t)) / (
                np.sqrt(self.v[k] / (1 - 0.999 ** self.t)) + 1e-8)


FORMULAS = class_assignments()


CTX_COL = {0: 0, 2: 1, 4: 2, 6: 3}


def class_probs(prob, ctx):
    """phi[B,5] under the product t-norm DNF, plus d phi / d prob[B,5,3]."""
    B = len(prob)
    phi = np.zeros((B, 5))
    dphi = np.zeros((B, 5, 3))
    for k, assigns in FORMULAS.items():
        conjs = np.ones((B, len(assigns)))
        for j, asg in enumerate(assigns):
            for i, bit in enumerate(asg):
                if i in PRED_IDX:
                    pi = PRED_IDX[i]
                    conjs[:, j] *= (prob[:, pi] if bit else 1.0 - prob[:, pi])
                else:
                    conjs[:, j] *= (ctx[:, CTX_COL[i]] ==
                                    (1.0 if bit else 0.0)).astype(float)
        phi[:, k] = 1 - np.prod(1 - conjs, axis=1)
        for j, asg in enumerate(assigns):
            pref = np.prod([1 - conjs[:, j2] for j2 in range(len(assigns))
                            if j2 != j], axis=0)
            if not np.any(pref):
                continue
            for i, bit in enumerate(asg):
                if i not in PRED_IDX:
                    continue
                pi = PRED_IDX[i]
                d = np.ones(B)
                for i2, bit2 in enumerate(asg):
                    if i2 == i:
                        continue
                    if i2 in PRED_IDX:
                        p2 = PRED_IDX[i2]
                        d *= prob[:, p2] if bit2 else 1.0 - prob[:, p2]
                    else:
                        d *= (ctx[:, CTX_COL[i2]] ==
                              (1.0 if bit2 else 0.0)).astype(float)
                sign = 1.0 if bit else -1.0
                dphi[:, k, pi] += pref * d * sign
    return phi, dphi


def semantic_loss(prob, ctx, L):
    phi, dphi = class_probs(prob, ctx)
    phi_true = np.clip(phi[np.arange(len(L)), L], 1e-12, None)
    loss = -np.mean(np.log(phi_true))
    dphi_true = dphi[np.arange(len(L)), L, :]
    dprob = -dphi_true / phi_true[:, None]
    return loss / 1.0, dprob / len(L)


def bce_loss(prob, Y):
    p = np.clip(prob, 1e-12, 1 - 1e-12)
    loss = -np.mean(Y * np.log(p) + (1 - Y) * np.log(1 - p))
    dprob = (p - Y) / (p * (1 - p)) / p.size
    return loss, dprob


def evaluate(model, Xraw, Xn, L, ctx):
    _z1, _h1, _z2, _h2, z3 = model.forward(Xn)
    prob = sigmoid(z3)
    rows = Xraw.copy(); rows[:, PRED] = prob
    agree, bacc, fv = metrics(L, rows)
    phi, _d = class_probs(prob, ctx)
    dec = phi.argmax(1)
    ad, bd, fd, l1d = label_metrics(L, dec)
    return {"bacc": float(bacc), "false_valid": float(fv),
            "agree": float(agree), "dec_bacc": float(bd),
            "dec_false_valid": float(fd), "dec_l1": l1d}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", default="algebra", choices=list(FAMILY_IDS))
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()
    corpus = args.corpus or os.path.join(
        REPO, "generation_2", "2MC", "2MC2",
        f"corpus_v2_family_{FAMILY_IDS[args.family]}_{args.family}")
    Xtr, Ytr, Ltr = load_split(corpus, "train")
    Xva, Yva, Lva = load_split(corpus, "val")
    Xte, Yte, Lte = load_split(corpus, "test")
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-12] = 1.0
    N = lambda X: (X - mu) / sd  # noqa: E731
    ctx_tr, ctx_va, ctx_te = (context_bits(X) for X in (Xtr, Xva, Xte))
    Xtr_raw, Xva_raw, Xte_raw = Xtr, Xva, Xte
    Xtr, Xva, Xte = N(Xtr), N(Xva), N(Xte)
    out = {"family": args.family, "epochs": args.epochs,
           "hidden": args.hidden, "objectives": {}}
    for obj in ("bce", "semantic"):
        rng = np.random.default_rng(args.seed)
        model = MLP(65, args.hidden, 3, rng)
        order_rng = np.random.default_rng(args.seed + 1)
        for ep in range(args.epochs):
            idx = order_rng.permutation(len(Xtr))
            for s in range(0, len(Xtr), args.batch):
                b = idx[s:s + args.batch]
                cache = model.forward(Xtr[b])
                z3 = cache[4]
                prob = sigmoid(z3)
                if obj == "bce":
                    _loss, dprob = bce_loss(prob, Ytr[b])
                else:
                    _loss, dprob = semantic_loss(prob, ctx_tr[b], Ltr[b])
                dz = dprob * prob * (1 - prob)
                G = model.backward(Xtr[b], dz, cache)
                model.step(G, args.lr)
        r = evaluate(model, Xte_raw, Xte, Lte, ctx_te)
        r["val"] = evaluate(model, Xva_raw, Xva, Lva, ctx_va)
        out["objectives"][obj] = r
        print(f"{obj:9s} test bacc={r['bacc']:.4f} fv={r['false_valid']:.4f} "
              f"decoder bacc={r['dec_bacc']:.4f} fv={r['dec_false_valid']:.4f} "
              f"l1={r['dec_l1']} | val bacc={r['val']['bacc']:.4f}")
    if args.out_json:
        with open(args.out_json, "w") as fh:
            json.dump(out, fh, indent=1)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
