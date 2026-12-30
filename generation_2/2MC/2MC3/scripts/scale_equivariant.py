#!/usr/bin/env python3
"""2MC3 M7: scale-equivariant (log-polar) representation for residual repair.

The root condition r = a*t0^2 + b*t0 + c = 0 is invariant under the joint
action

    t0 -> lambda*t0,   (a, b, c) -> (a, lambda*b, lambda^2*c)

so the quantities a*t0^2, b*t0 and c are the invariant monomials.  Raw-scale
MLPs fail to extrapolate them to huge t0 (M3: repair 0.000 while OLS is
exact).  This script tests a canonical, scale-invariant representation:

    x_k = signed_log(invariant monomial)     signed_log(u)=sign(u)*log1p(|u|)
    y_k = signed_log(exact residual r_k)

and repairs c'_k = c_k - r_hat_k with r_hat reconstructed from y_hat.  The
signed log is a group-equivariant coordinate: multiplicative changes of
scale become additive shifts, so the target is learned uniformly across
magnitudes.

Compares the raw-scale MLP (the M3 baseline) and the log-polar MLP with the
same shape/optimizer/budget.  The exact checker decides acceptance.

Usage:
  python3 generation_2/2MC/2MC3/scripts/scale_equivariant.py
"""

from __future__ import annotations

import os
import sys
from fractions import Fraction as F

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wild_common as W  # noqa: E402
from eval_world_repair import proposal_pairs  # noqa: E402

NTRAIN_CAND = 256
BUDGET = 64


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def expm1_signed(y):
    return np.sign(y) * np.expm1(np.abs(y))


def invariant(task, coef):
    t0 = float(F(task["t0"]))
    a0, b0, c0, a1, b1, c1 = (float(x) for x in coef)
    return ([a0 * t0 * t0, b0 * t0, c0, a1 * t0 * t0, b1 * t0, c1],
            [a0 * t0 * t0 + b0 * t0 + c0, a1 * t0 * t0 + b1 * t0 + c1])


def prompt_feats(task):
    t0 = F(task["t0"])
    return [np.sign(float(t0)) * np.log1p(abs(float(t0))),
            np.sign(float(t0)), np.log1p(t0.denominator),
            float(task["distinct"])]


def features(task, coef, mode):
    inv, res = invariant(task, coef)
    if mode == "raw":
        return prompt_feats(task) + inv, res
    return prompt_feats(task) + list(slog(np.asarray(inv))), \
        list(slog(np.asarray(res)))


class MLP:
    def __init__(self, nin, nh, nout, seed):
        rng = np.random.default_rng(seed)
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
        h1 = np.tanh(x @ P["W1"] + P["b1"])
        h2 = np.tanh(h1 @ P["W2"] + P["b2"])
        return h1, h2, h2 @ P["W3"] + P["b3"]

    def step(self, x, y, lr):
        P = self.P
        h1, h2, out = self.forward(x)
        d = (out - y) * (2.0 / y.size)
        G = {"W3": h2.T @ d, "b3": d.sum(0)}
        dh2 = (d @ P["W3"].T) * (1 - h2 * h2)
        G["W2"] = h1.T @ dh2; G["b2"] = dh2.sum(0)
        dh1 = (dh2 @ P["W2"].T) * (1 - h1 * h1)
        G["W1"] = x.T @ dh1; G["b1"] = dh1.sum(0)
        self.t += 1
        for k, g in G.items():
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            self.P[k] -= lr * (self.m[k] / (1 - 0.9 ** self.t)) / (
                np.sqrt(self.v[k] / (1 - 0.999 ** self.t)) + 1e-8)


def build_data(tasks, mode, pairs):
    X, Y = [], []
    for task in tasks:
        t0 = F(task["t0"])
        for (v0, v1) in pairs[:NTRAIN_CAND]:
            coef = (F(v0[0]), F(v0[1]), F(0), F(v1[0]), F(v1[1]), F(0))
            tf, tt = features(task, coef, mode)
            X.append(tf); Y.append(tt)
    return np.asarray(X), np.asarray(Y)


def repair_eval(model, tasks, mode, pairs):
    solved = 0
    uniq = []
    for task in tasks:
        t0 = F(task["t0"])
        d = task["distinct"]
        coefs = [(v0[0], v0[1], 0, v1[0], v1[1], 0) for v0, v1 in pairs]
        feats = np.asarray([features(task, tuple(F(x) for x in c), mode)[0]
                            for c in coefs])
        pred = model.forward(feats)[2]
        if mode == "log":
            rhat = expm1_signed(pred)
        else:
            rhat = pred
        order = np.argsort(np.abs(rhat).sum(axis=1))
        acc = set()
        calls = 0
        for i in order:
            if calls >= BUDGET:
                break
            a0, b0, _c0, a1, b1, _c1 = coefs[i]
            c0 = F(-float(rhat[i, 0])).limit_denominator(10 ** 6)
            c1 = F(-float(rhat[i, 1])).limit_denominator(10 ** 6)
            coef = (F(a0), F(b0), c0, F(a1), F(b1), c1)
            # Zero or proportional components fail the contract before the
            # checker is called, so they do not consume the call budget.
            if W.C.poly_is_zero(coef[0:3]) or W.C.poly_is_zero(coef[3:6]):
                continue
            if d and W.C.poly_proportional(coef[0:3], coef[3:6]):
                continue
            calls += 1
            res = W.check_candidate(W.C.format_candidate(coef), t0, d)
            if res["accepted"]:
                acc.add((W.normalize_poly(coef[0:3]),
                         W.normalize_poly(coef[3:6])))
        solved += bool(acc)
        uniq.append(len(acc))
    return solved / len(tasks), float(np.mean(uniq))


def main() -> int:
    tasks = [t for t in W.build_tasks() if t.get("t0")]
    train = [t for t in tasks if t["split"] == "train"]
    wild = [t for t in tasks if t["split"] == "test_wild"]
    pairs = proposal_pairs(2)
    for mode in ("raw", "log"):
        X, Y = build_data(train, mode, pairs)
        nin, nout = X.shape[1], Y.shape[1]
        model = MLP(nin, 64, nout, 1)
        for ep in range(300):
            idx = np.random.default_rng(ep).permutation(len(X))
            for s in range(0, len(X), 128):
                b = idx[s:s + 128]
                model.step(X[b], Y[b], 0.003)
        mse = float(np.mean((model.forward(X)[2] - Y) ** 2))
        acc, uniq = repair_eval(model, wild, mode, pairs)
        print(f"mode={mode:3s} feat={nin:2d} out={nout} train_mse={mse:.5f} "
              f"wild_repair_acc={acc:.3f} unique={uniq:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
