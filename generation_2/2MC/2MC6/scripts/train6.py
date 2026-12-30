#!/usr/bin/env python3
"""2MC6 trainer: train and evaluate the seven exact-structure models.

Runs, on deterministic procedural task families with strict group splits:

  1 generator-first     exact generator library + learned form selector +
                        generator-parameter policy on 2MC5 G3/G4 tasks
  2 exact projection    learned proposal MLP stack + exact projection after
                        every layer (quad-from-roots; matrix-spectrum check)
  3 basis/support       learned exact gate selector + exact 2x2 solve
  4 exact gates         integer-Gini tree over exact predicates vs float MLP
                        on quad root cases (huge-value wild + all 4 cases
                        held out one at a time)
  5 orbit space         learned exact orbit-type tree + exact canonical /
                        conjugator certificate + orbit section diversity
  6 residual reward     move-policy MLP trained on exact residual drops,
                        greedy vs random rollouts on wild G3/G4 games
  7 unique normal form  exact rank/unrank bijection + uniform canonical
                        sampling vs naive coefficient sampling

Every acceptance test uses exact rational arithmetic (`exact6.py`).  The
float MLP baselines are included so the gain of exact predicates/structure
is measured, not assumed.  `--no-write` skips writing the results JSON.

Usage:
  python3 generation_2/2MC/2MC6/scripts/train6.py [--seed 1 | --seeds N]
      [--out-json PATH] [--no-write]

`--seeds N` runs seeds 1..N; seed 1 writes `--out-json` and seed k > 1 writes
`<out>_seed<k>.json` next to it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from fractions import Fraction as F

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, HERE)
import exact6 as E  # noqa: E402
import lang5 as L  # noqa: E402

DEFAULT_OUT = os.path.join(HERE, "..", "corpus_6", "results.json")


# ------------------------------------------------------------ small MLP
class Adam:
    def __init__(self, params, lr=0.01, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        self.t += 1
        for k in params:
            g = grads[k]
            self.m[k] = self.b1 * self.m[k] + (1.0 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1.0 - self.b2) * (g * g)
            mh = self.m[k] / (1.0 - self.b1 ** self.t)
            vh = self.v[k] / (1.0 - self.b2 ** self.t)
            params[k] = params[k] - self.lr * mh / (np.sqrt(vh) + self.eps)


class MLP:
    def __init__(self, nin, hidden, nout, seed, softmax=False):
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(0.0, math.sqrt(1.0 / nin), (nin, hidden)),
            "b1": np.zeros(hidden),
            "W2": rng.normal(0.0, math.sqrt(1.0 / hidden), (hidden, nout)),
            "b2": np.zeros(nout),
        }
        self.softmax = softmax
        self.nin, self.hidden, self.nout = nin, hidden, nout

    @property
    def nparams(self):
        return int(sum(v.size for v in self.params.values()))

    def forward(self, X):
        z1 = X @ self.params["W1"] + self.params["b1"]
        h = np.tanh(z1)
        z2 = h @ self.params["W2"] + self.params["b2"]
        if not self.softmax:
            return z2, h
        z = z2 - z2.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True), h

    def grads(self, X, Y, out, h):
        N = X.shape[0]
        if self.softmax:
            dz2 = (out - Y) / N
        else:
            dz2 = 2.0 * (out - Y) / (N * out.shape[1])
        dW2 = h.T @ dz2
        db2 = dz2.sum(axis=0)
        dh = dz2 @ self.params["W2"].T
        dz1 = dh * (1.0 - h * h)
        dW1 = X.T @ dz1
        db1 = dz1.sum(axis=0)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def loss(self, Y, out):
        if self.softmax:
            return float(-np.mean(np.sum(
                Y * np.log(np.clip(out, 1e-12, 1.0)), axis=1)))
        return float(np.mean((out - Y) ** 2))


def train_mlp(X, Y, nin, hidden, nout, steps, lr, seed, softmax=False):
    model = MLP(nin, hidden, nout, seed, softmax=softmax)
    opt = Adam(model.params, lr=lr)
    first = last = 0.0
    for it in range(steps):
        out, h = model.forward(X)
        loss = model.loss(Y, out)
        if it == 0:
            first = loss
        last = loss
        opt.step(model.params, model.grads(X, Y, out, h))
    return model, first, last


def slog(x: F) -> float:
    v = float(x)
    if v == 0.0:
        return 0.0
    return math.copysign(math.log1p(abs(v)), v)


def onehot(labels, n):
    Y = np.zeros((len(labels), n), dtype=np.float64)
    for i, lab in enumerate(labels):
        Y[i, lab] = 1.0
    return Y


def argmax_rows(out):
    return np.argmax(out, axis=1).tolist()


def quant(v: float, scale: int = 64) -> F:
    z = v * scale
    if not math.isfinite(z) or abs(z) > 1e15:
        raise ValueError("quantize out of range")
    n = int(z + 0.5) if z >= 0 else -int(-z + 0.5)
    return F(n, scale)


def _split(tasks):
    out = {s: [] for s in E.SPLIT_NAMES}
    for t in tasks:
        out[t["split"]].append(t)
    return out


# --------------------------------------------------------- 2. projection
def run_projection(seed=1, steps=800):
    """Learned proposal MLP stack with an exact projection after each layer."""
    rng = np.random.default_rng(seed + 7100)
    n_train, n_test = 160, 128
    tr = []
    for _ in range(n_train):
        n1 = int(rng.integers(0, 9)) - 4
        n2 = int(rng.integers(0, 9)) - 4
        d1 = 1 + int(rng.integers(0, 2))
        d2 = 1 + int(rng.integers(0, 2))
        if n1 == 0:
            n1 = 1
        if n2 == 0:
            n2 = -1
        tr.append((F(n1, d1), F(n2, d2)))
    te = []
    for i in range(n_test):
        if i < 32:
            te.append((F(int(rng.integers(0, 7)) - 3, 1),
                       F(int(rng.integers(0, 7)) + 1, 2)))
        else:
            base = 100000000 + 7919 * (i - 32)
            te.append((F(-base if i % 2 else base, 1 + i % 3),
                       F(base - 1000003 * (i % 5),
                         1 + ((i + 1) % 2))))
    y_tr = np.asarray([[1.0, -float(r1 + r2), float(r1 * r2)]
                       for r1, r2 in tr], dtype=np.float64)
    prev_tr = np.zeros((n_train, 3), dtype=np.float64)
    prev_te = np.zeros((n_test, 3), dtype=np.float64)
    layers = []

    def eval_split(pairs, raw, prev, target=None):
        valid = raw_valid = 0
        bad_sum = 0.0
        mse = 0.0
        for i, (r1, r2) in enumerate(pairs):
            draft = tuple(quant(float(raw[i, j])) for j in range(3))
            if target is not None:
                mse += float(np.sum((raw[i] - target[i]) ** 2))
            bad = E.quad_scaled_badness(r1, r2, draft)
            bad_sum += bad
            if bad == 0:
                raw_valid += 1
            proj = E.quad_project(r1, r2, draft)
            if (E.quad_scaled_badness(r1, r2, proj) == 0 and
                    E.quad_project(r1, r2, proj) == proj):
                valid += 1
            for j in range(3):
                prev[i, j] = float(proj[j])
        return valid, raw_valid, bad_sum / max(1, len(pairs)), \
            mse / max(1, len(pairs) * 3)

    for layer in range(4):
        use_prev = layer > 0
        Xtr = np.zeros((n_train, 5 if use_prev else 2), dtype=np.float64)
        Xte = np.zeros((n_test, 5 if use_prev else 2), dtype=np.float64)
        for i, (r1, r2) in enumerate(tr):
            Xtr[i, 0], Xtr[i, 1] = float(r1), float(r2)
            if use_prev:
                Xtr[i, 2:] = prev_tr[i]
        for i, (r1, r2) in enumerate(te):
            Xte[i, 0], Xte[i, 1] = float(r1), float(r2)
            if use_prev:
                Xte[i, 2:] = prev_te[i]
        model, l0, l1 = train_mlp(Xtr, y_tr, Xtr.shape[1], 24, 3, steps, 0.02,
                                  7100 + layer, softmax=False)
        raw_tr, _ = model.forward(Xtr)
        raw_te, _ = model.forward(Xte)
        vt, rt, bt, mt = eval_split(tr, raw_tr, prev_tr, target=y_tr)
        vq, rq, bq, _mq = eval_split(te, raw_te, prev_te)
        layers.append({
            "layer": layer + 1, "features": int(Xtr.shape[1]),
            "mse_first": round(l0, 5), "mse_last": round(l1, 5),
            "train_mse_final": round(mt, 5),
            "pre_badness_train": round(bt, 3),
            "pre_badness_test": round(bq, 3),
            "raw_valid_train": rt, "raw_valid_test": rq,
            "post_valid_train": vt, "post_valid_test": vq,
        })
    # exact idempotence on 400 random bad drafts
    irng = random.Random(seed + 88)

    def draft(t):
        return tuple(F(irng.randrange(-9, 10), 1 + irng.randrange(0, 3))
                     for _ in range(3))
    checked, ok = E.projection_check_idempotent(
        lambda x: E.quad_project(F(1, 2), F(-3), x), draft, 400,
        residual=lambda x: E.quad_scaled_badness(F(1, 2), F(-3), x))

    # matrix-spectrum projection: residual 0 and idempotent on 256 drafts
    mrng = random.Random(seed + 89)
    mat_ok = mat_idem = 256
    T, D = F(5), F(6)
    for _ in range(256):
        m = tuple(F(mrng.randrange(-9, 10), 1 + mrng.randrange(0, 3))
                  for _ in range(4))
        p = E.mat_project(T, D, m)
        if E.mat_spectrum_badness(T, D, p) != 0:
            mat_ok -= 1
        if E.mat_project(T, D, p) != p:
            mat_idem -= 1
    # huge-invariant matrix projection on 64 drafts
    hrng = random.Random(seed + 90)
    Th, Dh = F(10000019, 7), F(-1000000007, 13)
    huge_ok = huge_idem = 64
    for _ in range(64):
        m = tuple(F(hrng.randrange(-10 ** 9, 10 ** 9),
                   1 + hrng.randrange(0, 97)) for _ in range(4))
        p = E.mat_project(Th, Dh, m)
        if E.mat_spectrum_badness(Th, Dh, p) != 0:
            huge_ok -= 1
        if E.mat_project(Th, Dh, p) != p:
            huge_idem -= 1
    return {
        "n_train": n_train, "n_test": n_test, "layers": layers,
        "idempotent_checked": checked, "idempotent_ok": bool(ok),
        "matrix_valid": mat_ok, "matrix_idempotent": mat_idem,
        "matrix_huge_valid": huge_ok, "matrix_huge_idempotent": huge_idem,
    }


# ------------------------------------------------ 4. quad exact gates
def _quad_feats(t):
    sp = t["spec"]
    return E.quad_predicates(sp["a"], sp["b"], sp["c"])


def _quad_mlp_feats(t):
    sp = t["spec"]
    return [slog(sp["a"]), slog(sp["b"]), slog(sp["c"])]


def run_quad_gates(seed=1):
    tasks = E.build_quad_tasks()
    by = _split(tasks)
    Xtr = [_quad_feats(t) for t in by["train"]]
    ytr = [t["label"] for t in by["train"]]
    tree = E.gate_fit(Xtr, ytr, 3, 4)
    acc = {}
    for split in E.SPLIT_NAMES:
        hits = sum(1 for t in by[split]
                   if E.gate_eval(tree, _quad_feats(t)) == t["label"])
        acc[split] = round(hits / len(by[split]), 4)
    cert_ok = cert_total = 0
    for t in tasks:
        sp = t["spec"]
        cs, c1, c2 = E.quad_solve(sp["a"], sp["b"], sp["c"])
        cert_total += 1
        if (cs == t["label"] and
                E.quad_check_cert(sp["a"], sp["b"], sp["c"],
                                  t["label"], c1, c2)):
            cert_ok += 1
    # float MLP baseline on raw coefficient features
    Xm = np.asarray([_quad_mlp_feats(t) for t in by["train"]])
    Ym = onehot(ytr, 4)
    model, l0, l1 = train_mlp(Xm, Ym, 3, 64, 4, 1600, 0.01, seed + 8801,
                              softmax=True)
    base_acc = {}
    conf_wild = [[0] * 4 for _ in range(4)]
    for split in E.SPLIT_NAMES:
        Xs = np.asarray([_quad_mlp_feats(t) for t in by[split]])
        pred = argmax_rows(model.forward(Xs)[0])
        hits = sum(1 for p, t in zip(pred, by[split]) if p == t["label"])
        base_acc[split] = round(hits / len(by[split]), 4)
        if split == "test_wild":
            for p, t in zip(pred, by[split]):
                conf_wild[t["label"]][p] += 1
    per_class_wild = {}
    for c in range(4):
        tot = sum(conf_wild[c])
        per_class_wild[str(c)] = round(conf_wild[c][c] / tot, 4) if tot else 0.0
    # leave-one-case-out: fit without class c, recall on held-out wild c
    heldout = []
    for cls in range(4):
        keep = [t for t in by["train"]
                if t["label"] != cls]
        tree2 = E.gate_fit([_quad_feats(t) for t in keep],
                           [t["label"] for t in keep], 3, 4)
        held = [t for t in by["test_wild"]
                if t["label"] == cls]
        held_hits = sum(1 for t in held
                        if E.gate_eval(tree2, _quad_feats(t)) == t["label"])
        heldout.append({"held_out_case": cls,
                        "train_without_case": len(keep),
                        "wild_case_tasks": len(held),
                        "recall": round(held_hits / len(held), 4)})
    return {
        "counts": {s: len(by[s]) for s in E.SPLIT_NAMES},
        "gate": {"depth": E.gate_depth(tree), "accuracy": acc,
                 "certificates_ok": cert_ok,
                 "certificates_total": cert_total},
        "mlp_baseline": {"params": model.nparams,
                         "loss_first": round(l0, 4),
                         "loss_last": round(l1, 4),
                         "accuracy": base_acc,
                         "confusion_wild": conf_wild,
                         "per_class_wild": per_class_wild},
        "heldout_cases": heldout,
    }


# ------------------------------------------------ 3. support selector
def run_support(seed=1):
    tasks = E.build_support_tasks()
    by = _split(tasks)
    tree = E.gate_fit([E.hermite_predicates(t["spec"]["t0"], t["spec"]["t1"])
                       for t in by["train"]],
                      [t["label"] for t in by["train"]], 2, 4)
    valid = {}
    mask_counts = {}
    gate_by_mask = {1: [0, 0], 2: [0, 0], 3: [0, 0]}
    for split in E.SPLIT_NAMES:
        ok = 0
        mc = {"T2T_only": 0, "T2_1_only": 0, "both": 0}
        for t in by[split]:
            sp = t["spec"]
            mc[{1: "T2T_only", 2: "T2_1_only", 3: "both"}[t["mask"]]] += 1
            pred = E.gate_eval(tree, E.hermite_predicates(sp["t0"], sp["t1"]))
            good = bool(t["mask"] & (1 << pred)) and E.support_solve(
                sp["t0"], sp["t1"], sp["u"], sp["v"], pred) is not None
            if good:
                ok += 1
            gate_by_mask[t["mask"]][1] += 1
            if good:
                gate_by_mask[t["mask"]][0] += 1
        valid[split] = round(ok / len(by[split]), 4)
        mask_counts[split] = mc
    Xm = np.asarray([[slog(t["spec"]["t0"]), slog(t["spec"]["t1"]),
                      slog(t["spec"]["u"]), slog(t["spec"]["v"])]
                     for t in by["train"]])
    model, l0, l1 = train_mlp(Xm, onehot([t["label"] for t in by["train"]], 2),
                              4, 32, 2, 1200, 0.01, seed + 8802, softmax=True)
    base_valid = {}
    base_by_mask = {1: [0, 0], 2: [0, 0], 3: [0, 0]}
    for split in E.SPLIT_NAMES:
        Xs = np.asarray([[slog(t["spec"]["t0"]), slog(t["spec"]["t1"]),
                          slog(t["spec"]["u"]), slog(t["spec"]["v"])]
                         for t in by[split]])
        pred = argmax_rows(model.forward(Xs)[0])
        ok = 0
        for p, t in zip(pred, by[split]):
            sp = t["spec"]
            good = bool(t["mask"] & (1 << p)) and E.support_solve(
                sp["t0"], sp["t1"], sp["u"], sp["v"], p) is not None
            if good:
                ok += 1
            base_by_mask[t["mask"]][1] += 1
            if good:
                base_by_mask[t["mask"]][0] += 1
        base_valid[split] = round(ok / len(by[split]), 4)
    names = {1: "T2T_only", 2: "T2_1_only", 3: "both"}

    def _by_mask(d):
        return {names[k]: [v[0], v[1]] for k, v in d.items()}

    return {
        "counts": {s: len(by[s]) for s in E.SPLIT_NAMES},
        "gate": {"depth": E.gate_depth(tree), "valid_rate": valid,
                 "by_mask": _by_mask(gate_by_mask)},
        "mask_counts": mask_counts,
        "mlp_baseline": {"params": model.nparams,
                         "loss_first": round(l0, 4),
                         "loss_last": round(l1, 4),
                         "valid_rate": base_valid,
                         "by_mask": _by_mask(base_by_mask)},
    }


# ------------------------------------------------ 1. generator-first
def _gen_feats(t):
    sp = t["spec"]
    return [1 if sp["D"] == 0 else 0, 1 if sp["T"] == 0 else 0,
            1 if sp["D"] == 1 else 0, 1 if sp["T"] == 1 else 0]


def run_generators(seed=1):
    rng = random.Random(seed + 9201)
    # --- exact generator library: quad kinds and matrix forms
    quad_verified = 0
    quad_acc = quad_n = 0
    roots_cases = [(F(1, 2), F(-3)), (F(1), F(-1)), (F(0), F(3)),
                   (F(-2), F(-2)), (F(7, 3), F(-5, 4)),
                   (F(-1, 2), F(2, 3))]
    for kind in range(E.QUAD_GEN_KINDS):
        good = all(E.quad_gen_symbolic_verify(r1, r2, kind)
                   for r1, r2 in roots_cases)
        if good:
            quad_verified += 1
        for _ in range(48):
            z = F(rng.randrange(-6, 7), 1 + rng.randrange(0, 3))
            if kind == E.QUAD_GEN_SCALE and z == 0:
                z = F(1)
            p = E.quad_gen_expand(kind, F(1, 2), F(-3), z)
            quad_n += 1
            if p is not None and E.quad_scaled_badness(F(1, 2), F(-3), p) == 0:
                if kind != E.QUAD_GEN_PRIMITIVE_INT or (
                        all(x.denominator == 1 for x in p) and p[0] > 0 and
                        math.gcd(*[abs(x.numerator) for x in p]) == 1):
                    quad_acc += 1
    mat_verified = 0
    mat_acc = mat_n = 0
    T, D = F(5), F(6)
    for form in range(E.MAT_GEN_FORMS):
        ok = 0
        for _ in range(48):
            m = E.mat_gen_sample(form, T, D, rng, max_tries=64)
            mat_n += 1
            if m is not None and E.mat_accept(T, D, m):
                ok += 1
        if ok == 48:
            mat_verified += 1
        mat_acc += ok
    # D == 0: companion/transpose/scaled are invalid init domains
    d0_valid = [f for f in range(E.MAT_GEN_FORMS)
                if E.mat_gen_valid(f, F(3), F(0))]
    d0_invalid = [f for f in range(E.MAT_GEN_FORMS)
                  if not E.mat_gen_valid(f, F(3), F(0))]
    d0_samples = 0
    for form in d0_valid:
        for _ in range(24):
            m = E.mat_gen_sample(form, F(3), F(0), rng, max_tries=64)
            if m is not None and E.mat_accept(F(3), F(0), m):
                d0_samples += 1

    # --- gen_form selector tasks
    gf = E.build_genform_tasks()
    by = _split(gf)
    tree = E.gate_fit([_gen_feats(t) for t in by["train"]],
                      [t["label"] for t in by["train"]], 4, 4)
    gf_valid = {}
    sampler = {"accepted": 0, "samples": 0, "mean_unique": 0.0,
               "tasks_ge2": 0.0, "tasks": 0,
               "by_regime": {"D0": [0, 0], "Dnz": [0, 0]}}
    uniq_counts = []
    srng = random.Random(seed + 9301)
    for split in E.SPLIT_NAMES:
        ok = 0
        for t in by[split]:
            sp = t["spec"]
            pred = E.gate_eval(tree, _gen_feats(t))
            if E.mat_gen_valid(pred, sp["T"], sp["D"]):
                ok += 1
            seen = set()
            reg = "D0" if sp["D"] == 0 else "Dnz"
            for _ in range(8):
                m = E.mat_gen_sample(pred, sp["T"], sp["D"], srng,
                                     max_tries=64)
                sampler["samples"] += 1
                sampler["by_regime"][reg][1] += 1
                if m is not None and E.mat_accept(sp["T"], sp["D"], m):
                    sampler["accepted"] += 1
                    sampler["by_regime"][reg][0] += 1
                    seen.add(m)
            uniq_counts.append(len(seen))
            if len(seen) >= 2:
                sampler["tasks_ge2"] += 1
            sampler["tasks"] += 1
        gf_valid[split] = round(ok / len(by[split]), 4)
    sampler["mean_unique"] = round(float(np.mean(uniq_counts)), 3)
    sampler["tasks_ge2"] = round(sampler["tasks_ge2"] / sampler["tasks"], 3)
    Xm = np.asarray([[slog(t["spec"]["T"]), slog(t["spec"]["D"])]
                     for t in by["train"]])
    # two classes: 0 = D == 0 affine label, 1 = D != 0 companion label
    cls = [0 if t["label"] == E.MAT_GEN_AFFINE else 1 for t in by["train"]]
    model, l0, l1 = train_mlp(Xm, onehot(cls, 2),
                              2, 32, 2, 1200, 0.01, seed + 8803, softmax=True)
    gf_baseline = {}
    base_by_regime = {"D0": [0, 0], "Dnz": [0, 0]}
    for split in E.SPLIT_NAMES:
        Xs = np.asarray([[slog(t["spec"]["T"]), slog(t["spec"]["D"])]
                         for t in by[split]])
        pred = [E.MAT_GEN_AFFINE if c == 0 else E.MAT_GEN_COMPANION
                for c in argmax_rows(model.forward(Xs)[0])]
        ok = 0
        for p, t in zip(pred, by[split]):
            good = E.mat_gen_valid(p, t["spec"]["T"], t["spec"]["D"])
            if good:
                ok += 1
            reg = "D0" if t["spec"]["D"] == 0 else "Dnz"
            base_by_regime[reg][1] += 1
            if good:
                base_by_regime[reg][0] += 1
        gf_baseline[split] = round(ok / len(by[split]), 4)

    # --- generator-parameter policy on 2MC5 G3 / G4 tasks
    g34 = _run_g34_generators(seed)
    return {
        "quad_kinds_verified": quad_verified,
        "quad_samples_accepted": quad_acc,
        "quad_samples_total": quad_n,
        "matrix_forms_verified": mat_verified,
        "matrix_samples_accepted": mat_acc,
        "matrix_samples_total": mat_n,
        "matrix_D0_valid_forms": d0_valid,
        "matrix_D0_invalid_forms": d0_invalid,
        "matrix_D0_samples_accepted": d0_samples,
        "matrix_D0_samples_total": 24 * len(d0_valid),
        "gen_form": {
            "counts": {s: len(by[s]) for s in E.SPLIT_NAMES},
            "gate": {"depth": E.gate_depth(tree), "valid_rate": gf_valid},
            "sampler": sampler,
            "mlp_baseline": {"params": model.nparams,
                             "loss_first": round(l0, 4),
                             "loss_last": round(l1, 4),
                             "valid_rate": gf_baseline,
                             "by_regime": base_by_regime},
        },
        "g3_g4_policy": g34,
    }


def _clamp(v, lim=50.0):
    return max(-lim, min(lim, v))


def _g3_poly(t0, value, a, b):
    # p(t) = (t - t0)*(a*t + b) + value, coefficients ascending
    return (value - b * t0, b - a * t0, a)


def _run_g34_generators(seed):
    all5 = L.build_all()
    g3 = [t for t in all5 if t["grammar"] == "poly_vector_value"]
    g4 = [t for t in all5 if t["grammar"] == "matrix_spectrum"]

    def g3_feats(t):
        t0 = F(t["spec"]["t0"])
        return [slog(F(t0.numerator)), slog(F(t0.denominator)), slog(t0),
                slog(F(t["spec"]["u"])), slog(F(t["spec"]["v"])),
                float(t["spec"]["distinct"])]

    def t0_den(t):
        return F(t["spec"]["t0"]).denominator

    def g3_target(t):
        q = F(t0_den(t))
        d = int(t["spec"]["distinct"])
        return [0.0, float(q), float(q) if d else 0.0, float(q)]

    by3 = _split(g3)
    X3 = np.asarray([g3_feats(t) for t in by3["train"]])
    Y3 = np.asarray([g3_target(t) for t in by3["train"]])
    m3, l30, l31 = train_mlp(X3, Y3, 6, 24, 4, 500, 0.01, seed + 9401)
    g3_mse = {}
    for split in E.SPLIT_NAMES:
        Xs = np.asarray([g3_feats(t) for t in by3[split]])
        Ys = np.asarray([g3_target(t) for t in by3[split]])
        raw, _ = m3.forward(Xs)
        g3_mse[split] = round(float(np.mean((raw - Ys) ** 2)), 4)

    def g4_feats(t):
        return [slog(F(t["spec"]["trace"])), slog(F(t["spec"]["det"]))]

    by4 = _split(g4)
    X4 = np.asarray([g4_feats(t) for t in by4["train"]])
    Y4 = np.asarray([[0.0, 1.0] for _ in by4["train"]])
    m4, l40, l41 = train_mlp(X4, Y4, 2, 16, 2, 500, 0.01, seed + 9402)
    g4_mse = {}
    for split in E.SPLIT_NAMES:
        Xs = np.asarray([g4_feats(t) for t in by4[split]])
        Ys = np.asarray([[0.0, 1.0] for _ in by4[split]])
        raw, _ = m4.forward(Xs)
        g4_mse[split] = round(float(np.mean((raw - Ys) ** 2)), 4)

    def eval_split(tasks, grammar, feats_fn, model, nz, seed_off):
        rng = random.Random(seed + seed_off)
        acc_n = total = first_try = attempts = 0
        uniq = []
        ge2 = 0
        for t in tasks:
            base = model.forward(np.asarray([feats_fn(t)]))[0][0]
            keys = set()
            for _ in range(16):
                accepted = False
                for att in range(32):
                    attempts += 1
                    z = [_clamp(float(base[j])) + rng.choice((-1, 1)) *
                         (rng.randrange(1, 9) / 16.0) for j in range(nz)]
                    if nz == 4:
                        a, b = quant(z[0]), quant(z[1])
                        c0, d0 = quant(z[2]), quant(z[3])
                        t0 = F(t["spec"]["t0"])
                        u, v = F(t["spec"]["u"]), F(t["spec"]["v"])
                        p0 = _g3_poly(t0, u, a, b)
                        p1 = _g3_poly(t0, v, c0, d0)
                        # lang5 stores coefficients descending (c2, c1, c0)
                        w = (tuple(reversed(p0)), tuple(reversed(p1)))
                    else:
                        T, D = F(t["spec"]["trace"]), F(t["spec"]["det"])
                        b = quant(z[1])
                        if b == 0:
                            b = F(1)
                        a = quant(z[0])
                        K = a * (T - a) - D
                        if K == 0:
                            continue
                        w = (a, b, K / b, T - a)
                    if L.check_witness(t, w):
                        accepted = True
                        if att == 0:
                            first_try += 1
                        p = L.witness_key(grammar, w)
                        keys.add(p)
                        break
                total += 1
                if accepted:
                    acc_n += 1
            uniq.append(len(keys))
            if len(keys) >= 2:
                ge2 += 1
        return {"samples": total, "accepted": acc_n,
                "first_try_rate": round(first_try / max(1, total), 4),
                "mean_attempts": round(attempts / max(1, total), 2),
                "mean_unique": round(float(np.mean(uniq)), 3),
                "ge2": round(ge2 / len(tasks), 3)}

    out3 = {s: eval_split(by3[s], "poly_vector_value", g3_feats, m3, 4,
                          E.SPLIT_NAMES.index(s)) for s in E.SPLIT_NAMES}
    out4 = {s: eval_split(by4[s], "matrix_spectrum", g4_feats, m4, 2,
                          100 + E.SPLIT_NAMES.index(s))
            for s in E.SPLIT_NAMES}
    return {
        "g3": {"params": m3.nparams, "loss_first": round(l30, 4),
               "loss_last": round(l31, 4), "target_mse": g3_mse,
               "splits": out3},
        "g4": {"params": m4.nparams, "loss_first": round(l40, 4),
               "loss_last": round(l41, 4), "target_mse": g4_mse,
               "splits": out4},
    }


# ------------------------------------------------ 5. orbit space
def _orbit_feats(t):
    return E.mat_orbit_predicates(t["spec"]["m"])


def _orbit_mlp_feats(t):
    m = t["spec"]["m"]
    T, D, _ = E.mat_invariants(m)
    return [slog(m[0]), slog(m[1]), slog(m[2]), slog(m[3]),
            slog(T), slog(D)]


def run_orbit(seed=1):
    tasks = E.build_orbit_tasks()
    by = _split(tasks)
    tree = E.gate_fit([_orbit_feats(t) for t in by["train"]],
                      [t["label"] for t in by["train"]], 4, 4)
    acc = {}
    cert_ok = cert_total = 0
    sec_total = sec_valid = sec_distinct = 0
    sec_uniq = []
    for split in E.SPLIT_NAMES:
        hits = 0
        for t in by[split]:
            M = t["spec"]["m"]
            if E.gate_eval(tree, _orbit_feats(t)) == t["label"]:
                hits += 1
            cert_total += 1
            T, D, scalar = E.mat_invariants(M)
            C = E.mat_canonical(M)
            P, is_s = E.mat_conjugator(M)
            ok = E.mat_orbit_type(M) == t["label"]
            if scalar:
                ok = (ok and is_s and P == (F(1), F(0), F(0), F(1)) and
                      C == (M[0], F(0), F(0), M[0]))
            else:
                ok = (ok and not is_s and P is not None and
                      E.mat_det(P) != 0 and E.mat_conjugate(P, C) == M)
            C2 = E.mat_mul(C, C)
            lhs = (C2[0] - T * C[0] + D, C2[1] - T * C[1],
                   C2[2] - T * C[2], C2[3] - T * C[3] + D)
            ok = ok and lhs == (0, 0, 0, 0)
            if ok:
                cert_ok += 1
            # exact orbit section witnesses
            sec_total += 1
            Ws = set()
            Ps = [(F(1), F(1), F(0), F(1)), (F(1), F(0), F(1), F(1)),
                  (F(2), F(1), F(1), F(1)), (F(1), F(2), F(1), F(3)),
                  (F(2), F(3), F(1), F(2)), (F(3), F(1), F(2), F(1)),
                  (F(1), F(-1), F(1), F(2)), (F(0), F(1), F(-1), F(0))]
            for Pz in Ps:
                W = E.mat_orbit_section(C, Pz)
                if W is not None and E.mat_same_orbit(M, W):
                    Ws.add(W)
            if Ws:
                sec_valid += 1
            if not scalar:
                if any(W != M for W in Ws):
                    sec_distinct += 1
                sec_uniq.append(len(Ws))
        acc[split] = round(hits / len(by[split]), 4)
    Xm = np.asarray([_orbit_mlp_feats(t) for t in by["train"]])
    model, l0, l1 = train_mlp(
        Xm, onehot([t["label"] for t in by["train"]], 4),
        6, 64, 4, 1600, 0.01, seed + 8804, softmax=True)
    base_acc = {}
    conf_wild = [[0] * 4 for _ in range(4)]
    for split in E.SPLIT_NAMES:
        Xs = np.asarray([_orbit_mlp_feats(t) for t in by[split]])
        pred = argmax_rows(model.forward(Xs)[0])
        hits = sum(1 for p, t in zip(pred, by[split]) if p == t["label"])
        base_acc[split] = round(hits / len(by[split]), 4)
        if split == "test_wild":
            for p, t in zip(pred, by[split]):
                conf_wild[t["label"]][p] += 1
    per_class_wild = {}
    for c in range(4):
        tot = sum(conf_wild[c])
        per_class_wild[str(c)] = round(conf_wild[c][c] / tot, 4) if tot else 0.0
    return {
        "counts": {s: len(by[s]) for s in E.SPLIT_NAMES},
        "gate": {"depth": E.gate_depth(tree), "accuracy": acc},
        "certificates": {"ok": cert_ok, "total": cert_total},
        "section": {"valid": sec_valid, "total": sec_total,
                    "distinct_witness_rate": round(sec_distinct /
                                                   max(1, sec_total), 4),
                    "mean_unique_nonscalar": round(
                        float(np.mean(sec_uniq)) if sec_uniq else 0.0, 3)},
        "mlp_baseline": {"params": model.nparams,
                         "loss_first": round(l0, 4),
                         "loss_last": round(l1, 4),
                         "accuracy": base_acc,
                         "confusion_wild": conf_wild,
                         "per_class_wild": per_class_wild},
    }


# ------------------------------------------------ 6. residual descent
# Task specs live in the exact6 registry (train and wild are disjoint).


def _rand_draft(rng, n):
    return tuple(F(rng.randrange(-4, 5), 1 + rng.randrange(0, 2))
                 for _ in range(n))


def _g3_features(game, s):
    """State-only features; no expert move reward is shown to the policy."""
    p, q = s[:3], s[3:]
    rp = E.poly_eval(p, game.t0) - game.u
    rq = E.poly_eval(q, game.t0) - game.v
    pz = all(x == 0 for x in p)
    qz = all(x == 0 for x in q)
    prop = int(not pz and not qz and game.prop_bad(p, q))
    feat = ([slog(x) for x in s] +
            [float(rp != 0), slog(rp), float(rq != 0), slog(rq),
             float(pz), float(qz), float(prop),
             float(game.penalty(s))])
    apps = [game.apply(s, m) is not None for m in range(game.nmoves)]
    return feat, apps


def _g4_features(game, s):
    """State-only features; no expert move reward is shown to the policy."""
    a, b, c, d = s
    rt = a + d - game.T
    rd = a * d - b * c - game.D
    feat = ([slog(x) for x in s] +
            [float(rt != 0), slog(rt), float(rd != 0), slog(rd),
             float(b == 0), float(c == 0),
             float(game.penalty(s))])
    apps = [game.apply(s, m) is not None for m in range(game.nmoves)]
    return feat, apps


def _collect(game, drafts, is_g3):
    X, Y, A = [], [], []
    feat_fn = _g3_features if is_g3 else _g4_features
    for d in drafts:
        cur = d
        for _ in range(7):
            if cur is None or game.penalty(cur) == 0:
                break
            feat, apps = feat_fn(game, cur)
            mv, _rw = game.expert_move(cur)
            if mv is not None and len(X) < 4096:
                X.append(feat)
                Y.append(mv)
                A.append(apps)
            if mv is None:
                break
            nxt, _r = game.reward(cur, mv)
            if nxt is None:
                break
            cur = nxt
    return X, Y, A


def _g3_drafts(task, rng, wild):
    t0, u, v, _d = task
    drafts = [tuple(F(0) for _ in range(6))]
    off = 5 if wild else 3
    drafts.append((F(u - t0 + off), F(1), F(0),
                   F(v - t0 - off + 1), F(1), F(0)))
    if u != 0:
        lam = F(v, u)
        pc = (F(u - t0), F(1), F(0))
        drafts.append(tuple(pc) + tuple(lam * x for x in pc))
    n_rand = 6 if wild else 12
    for _ in range(n_rand):
        drafts.append(_rand_draft(rng, 6))
    return drafts


def _g4_drafts(rng, wild):
    drafts = [tuple(F(0) for _ in range(4)),
              (F(1), F(0), F(0), F(1)),
              (F(1), F(1), F(0), F(1)),
              (F(1), F(2), F(3), F(4))]
    n_rand = 6 if wild else 12
    for _ in range(n_rand):
        drafts.append(_rand_draft(rng, 4))
    return drafts


def _accepted_check(game, state, is_g3):
    """Game acceptance vs the independent 2MC5 exact checker."""
    if is_g3:
        task = E.g3_task_like(game.t0, game.u, game.v, game.distinct)
        # exact6/G3Game coefficients are ascending; lang5 is descending
        w = (tuple(reversed(state[:3])), tuple(reversed(state[3:])))
    else:
        task = E.g4_task_like(game.T, game.D)
        w = tuple(state)
    return L.check_witness(task, w)


def run_residual(seed=1):
    rng = random.Random(seed + 3101)
    # ---- collect expert best-move states and train the move policies
    X3, Y3, A3 = [], [], []
    for t in E.G3_RESIDUAL_TRAIN:
        g = E.G3Game(F(t[0]), F(t[1]), F(t[2]), t[3])
        x, y, a = _collect(g, _g3_drafts(t, rng, wild=False), True)
        X3 += x
        Y3 += y
        A3 += a
    X4, Y4, A4 = [], [], []
    for t in E.G4_RESIDUAL_TRAIN:
        g = E.G4Game(F(t[0], t[1]), F(t[2], t[3]))
        x, y, a = _collect(g, _g4_drafts(rng, wild=False), False)
        X4 += x
        Y4 += y
        A4 += a
    m3, l30, l31 = train_mlp(np.asarray(X3), onehot(Y3, 4), 14, 32, 4,
                             1500, 0.01, seed + 3301, softmax=True)
    m4, l40, l41 = train_mlp(np.asarray(X4), onehot(Y4, 3), 11, 32, 3,
                             1500, 0.01, seed + 3302, softmax=True)

    def policy_train_acc(model, X, Y, A, nmoves):
        out = model.forward(np.asarray(X))[0]
        hits = 0
        for probs, y, apps in zip(out, Y, A):
            mv, best = None, -1e300
            for m in range(nmoves):
                if apps[m] and probs[m] > best:
                    best, mv = probs[m], m
            if mv == y:
                hits += 1
        return round(hits / len(Y), 4)

    def eval_wild_checked(is_g3, model, random_pol, seed_off):
        rng_w = random.Random(seed + seed_off)
        tasks = E.G3_RESIDUAL_WILD if is_g3 else E.G4_RESIDUAL_WILD
        solved = total = 0
        steps_sum = reward_sum = 0.0
        false_acc = false_rej = tele = 0
        for t in tasks:
            g = (E.G3Game(F(t[0]), F(t[1]), F(t[2]), t[3]) if is_g3 else
                 E.G4Game(F(t[0], t[1]), F(t[2], t[3])))
            drafts = (_g3_drafts(t, rng_w, wild=True) if is_g3 else
                      _g4_drafts(rng_w, wild=True))
            for d in drafts:
                total += 1
                cur = d
                p_start = g.penalty(cur)
                st = 0
                tot = 0
                completed = False
                for st in range(12):
                    if g.penalty(cur) == 0:
                        completed = True
                        break
                    if random_pol:
                        apps = [m for m in range(g.nmoves)
                                if g.apply(cur, m) is not None]
                        if not apps:
                            break
                        mv = rng_w.choice(apps)
                    else:
                        feat, apps = (_g3_features(g, cur) if is_g3 else
                                      _g4_features(g, cur))
                        probs = model.forward(np.asarray([feat]))[0][0]
                        mv, best = None, -1e300
                        for m in range(g.nmoves):
                            if apps[m] and probs[m] > best:
                                best, mv = probs[m], m
                        if mv is None:
                            break
                    nxt, r = g.reward(cur, mv)
                    if nxt is None:
                        break
                    tot += r
                    cur = nxt
                else:
                    st = 12
                if g.penalty(cur) == 0:
                    completed = True
                if abs((p_start - g.penalty(cur)) - tot) > 1e-12:
                    tele += 1
                chk = _accepted_check(g, cur, is_g3)
                if completed and not chk:
                    false_acc += 1
                if chk and not completed:
                    false_rej += 1
                if completed:
                    solved += 1
                    steps_sum += st
                    reward_sum += tot
        return {"solved": solved, "total": total,
                "mean_steps": round(steps_sum / solved, 2) if solved else 0.0,
                "mean_reward": round(reward_sum / solved, 2) if solved else 0.0,
                "telescoping_mismatches": tele,
                "false_accepts": false_acc, "false_rejects": false_rej}

    out = {
        "expert_states": {"g3": len(X3), "g4": len(X4)},
        "train_action_accuracy": {
            "g3": policy_train_acc(m3, X3, Y3, A3, 4),
            "g4": policy_train_acc(m4, X4, Y4, A4, 3)},
        "expert_move_counts": {
            "g3": [Y3.count(m) for m in range(4)],
            "g4": [Y4.count(m) for m in range(3)]},
        "policy": {
            "g3": {"params": m3.nparams, "loss_first": round(l30, 4),
                   "loss_last": round(l31, 4)},
            "g4": {"params": m4.nparams, "loss_first": round(l40, 4),
                   "loss_last": round(l41, 4)},
        },
        "g3_policy": eval_wild_checked(True, m3, False, 5501),
        "g4_policy": eval_wild_checked(False, m4, False, 5502),
        "g3_random": eval_wild_checked(True, None, True, 5503),
        "g4_random": eval_wild_checked(False, None, True, 5504),
    }
    return out


# ------------------------------------------------ 7. unique normal form
NF_GRID = sorted([F(-3), F(-5, 2), F(-2), F(-4, 3), F(-1), F(-2, 3),
                  F(-1, 2), F(-1, 3), F(-1, 4), F(0), F(1, 4), F(1, 3),
                  F(1, 2), F(2, 3), F(1), F(4, 3), F(3, 2), F(2), F(5, 2),
                  F(3), F(5, 3), F(-7, 2), F(7, 3), F(-5, 3)])


def run_normal_form(seed=1):
    rng = random.Random(seed + 4401)
    ranks = set()
    pairs = passed = 0
    for i in range(len(NF_GRID)):
        for j in range(i, len(NF_GRID)):
            r1, r2 = NF_GRID[i], NF_GRID[j]
            pairs += 1
            rk = E.roots_rank(r1, r2)
            rk2 = E.roots_rank(r2, r1)
            sorted_pair = E.roots_normalize(r1, r2)
            back = E.roots_unrank(rk)
            monic = E.quad_from_roots(r1, r2)
            direct = E.quad_from_roots(back[0], back[1])
            scaled = tuple(3 * x for x in monic)
            can = E.quad_canonical(scaled)
            ok = (rk == rk2 and rk >= 0 and rk not in ranks and
                  back == sorted_pair and direct == monic and can == monic)
            if ok:
                ranks.add(rk)
                passed += 1
    enc_ok = 0
    enc_vals = [F(7, 5), F(-11, 3), F(1000000007, 999983), F(0), F(-1, 1),
                F(1, 13), F(-99991, 7), F(123456789, 1000003),
                F(-7, 999999937)]
    for v in enc_vals:
        if E.rat_decode(E.rat_encode(v)) == v:
            enc_ok += 1
    # uniform canonical sampling vs naive coefficient sampling
    n = 500
    # Canonical sampler: 500 distinct sorted rational pairs drawn without
    # replacement -> 500 distinct ranks -> 500 distinct monic quadratics.
    # This is a decode/injectivity round-trip by construction; the
    # non-tautological evidence is the 300-pair image check above (0 duplicate
    # ranks) and the naive raw-coefficient contrast, which repeats normal
    # forms when scalar multiples are drawn from the raw pool.
    samp_vals = sorted({F(num, den) for den in (1, 2, 3, 4)
                        for num in range(-8, 9)})
    pair_pool = [(samp_vals[i], samp_vals[j])
                 for i in range(len(samp_vals))
                 for j in range(i, len(samp_vals))]
    rank_set = set()
    rank_back_ok = 0
    for r1, r2 in rng.sample(pair_pool, n):
        rk = E.roots_rank(r1, r2)
        rank_set.add(rk)
        if E.roots_unrank(rk) == E.roots_normalize(r1, r2):
            rank_back_ok += 1
    monic_set = {E.quad_from_roots(*E.roots_unrank(rk)) for rk in rank_set}
    # Naive: 500 distinct raw coefficient triples, canonicalized.
    raw_pool = [(F(a), F(b), F(c)) for a in range(1, 7)
                for b in range(-5, 6) for c in range(-5, 6)]
    naive = set()
    for a, b, c in rng.sample(raw_pool, n):
        naive.add(E.quad_canonical((a, b, c)))
    return {
        "grid": len(NF_GRID), "pairs": pairs, "pairs_passed": passed,
        "unique_ranks": len(ranks), "duplicate_ranks": pairs - len(ranks),
        "encode_roundtrip_ok": enc_ok,
        "encode_roundtrip_total": len(enc_vals),
        "uniform_rank": {"samples": n, "unique": len(monic_set),
                         "roundtrip_ok": rank_back_ok,
                         "duplicate_fraction": round(
                             1.0 - len(monic_set) / n, 4)},
        "naive_coeff": {"samples": n, "unique": len(naive),
                        "duplicate_fraction": round(
                            1.0 - len(naive) / n, 4)},
    }


# ------------------------------------------------------------ summary
def run_all(seed=1):
    t0 = time.time()
    res = {
        "phase": "2MC6", "seed": seed,
        "quad_root_case": run_quad_gates(seed),
        "hermite_support": run_support(seed),
        "generator_first": run_generators(seed),
        "projection": run_projection(seed),
        "orbit_space": run_orbit(seed),
        "residual_descent": run_residual(seed),
        "normal_form": run_normal_form(seed),
    }
    # Declared claim type per section: "by construction" means exact primitives
    # carry the result; "learned" means a float model is measured against it.
    res["claim_types"] = {
        "quad_root_case": "exact gate (learned MLP baseline separate)",
        "hermite_support": "exact selector (learned MLP baseline separate)",
        "generator_first": "by construction (validity from exact generators)",
        "projection": "exact projection (learned proposal MLP separate)",
        "orbit_space": "exact gate (learned MLP baseline separate)",
        "residual_descent": "exact game (learned move policy separate)",
        "normal_form": "exact (naive sampler baseline separate)",
    }
    res["wall_s"] = round(time.time() - t0, 2)
    return res


def evaluate_thresholds(res):
    """Return a list of failed requirement strings (empty = pass)."""
    fails = []

    def need(cond, msg):
        if not cond:
            fails.append(msg)

    p = res["projection"]
    need(len(p["layers"]) == 4, "projection stack has 4 layers")
    need(p["idempotent_ok"] and p["idempotent_checked"] == 400,
         "projection idempotence 400/400")
    need(p["matrix_valid"] == 256 and p["matrix_idempotent"] == 256,
         "matrix projection valid+idempotent 256/256")
    need(p["matrix_huge_valid"] == 64 and
         p["matrix_huge_idempotent"] == 64,
         "huge-invariant matrix projection valid+idempotent 64/64")
    for lay in p["layers"]:
        need(lay["post_valid_train"] == p["n_train"],
             f"projection layer {lay['layer']} train valid")
        need(lay["post_valid_test"] == p["n_test"],
             f"projection layer {lay['layer']} wild valid")
        need(lay["mse_last"] < lay["mse_first"],
             f"projection layer {lay['layer']} loss falls")
    need(p["layers"][-1]["mse_last"] <= p["layers"][0]["mse_last"] + 1e-9,
         "projection proposal loss does not rise across layers")

    q = res["quad_root_case"]
    for split in E.SPLIT_NAMES:
        need(q["gate"]["accuracy"][split] == 1.0,
             f"quad gate exact on {split}")
    need(q["gate"]["certificates_ok"] == q["gate"]["certificates_total"],
         "quad certificates verify")
    need(len(q["heldout_cases"]) == 4 and
         all(c["recall"] < 0.5 for c in q["heldout_cases"]),
         "no held-out root case is invented")
    need(sum(sum(r) for r in q["mlp_baseline"]["confusion_wild"]) ==
         q["counts"]["test_wild"],
         "quad wild confusion matrix covers all tasks")

    s = res["hermite_support"]
    for split in E.SPLIT_NAMES:
        need(s["gate"]["valid_rate"][split] == 1.0,
             f"support selector valid on {split}")
    need(sum(v[1] for v in s["gate"]["by_mask"].values()) ==
         sum(s["counts"].values()), "support gate by-mask totals")
    need(sum(v[1] for v in s["mlp_baseline"]["by_mask"].values()) ==
         sum(s["counts"].values()), "support MLP by-mask totals")

    g = res["generator_first"]
    need(g["quad_kinds_verified"] == 3, "all quad generator kinds verified")
    need(g["quad_samples_accepted"] == g["quad_samples_total"],
         "quad generator samples accepted")
    need(g["matrix_forms_verified"] == 5, "all matrix generator forms accepted")
    need(g["matrix_samples_accepted"] == g["matrix_samples_total"],
         "matrix generator samples accepted")
    need(g["matrix_D0_valid_forms"] == [0, 1] and
         g["matrix_D0_invalid_forms"] == [2, 3, 4],
         "D == 0 generator form domain")
    need(g["matrix_D0_samples_accepted"] == g["matrix_D0_samples_total"],
         "D == 0 affine/conj samples accepted")
    for split in E.SPLIT_NAMES:
        need(g["gen_form"]["gate"]["valid_rate"][split] == 1.0,
             f"gen_form selector valid on {split}")
    need(g["gen_form"]["sampler"]["accepted"] ==
         g["gen_form"]["sampler"]["samples"],
         "gen_form sampler accepted")
    need(sum(v[1] for v in
             g["gen_form"]["sampler"]["by_regime"].values()) ==
         g["gen_form"]["sampler"]["samples"],
         "gen_form sampler by-regime totals")
    for grammar in ("g3", "g4"):
        for split in E.SPLIT_NAMES:
            sp = g["g3_g4_policy"][grammar]["splits"][split]
            need(sp["accepted"] == sp["samples"],
                 f"{grammar} generator accepted on {split}")

    o = res["orbit_space"]
    for split in E.SPLIT_NAMES:
        need(o["gate"]["accuracy"][split] == 1.0,
             f"orbit gate exact on {split}")
    need(o["certificates"]["ok"] == o["certificates"]["total"],
         "orbit certificates verify")
    need(o["section"]["valid"] == o["section"]["total"],
         "orbit section witnesses valid")
    need(sum(sum(r) for r in o["mlp_baseline"]["confusion_wild"]) ==
         o["counts"]["test_wild"],
         "orbit wild confusion matrix covers all tasks")

    r = res["residual_descent"]
    for name, lim in (("g3_policy", 4.0), ("g4_policy", 5.0)):
        need(r[name]["solved"] == r[name]["total"] and r[name]["total"] > 0,
             f"{name} solves all wild rollouts")
        need(r[name]["mean_steps"] <= lim, f"{name} mean steps <= {lim}")
        need(r[name]["false_accepts"] == 0 and
             r[name]["false_rejects"] == 0, f"{name} checker agreement")
        need(r[name]["telescoping_mismatches"] == 0,
             f"{name} reward telescoping")
    need(r["g3_policy"]["mean_steps"] <= 2.0 and
         r["g4_policy"]["mean_steps"] <= 2.0,
         "residual policy mean steps <= 2.0")
    need(r["g4_policy"]["mean_steps"] <= r["g4_random"]["mean_steps"],
         "G4 residual policy mean steps no worse than random moves")
    need(r["g3_policy"]["total"] == r["g3_random"]["total"] and
         r["g3_policy"]["total"] >= 85 and
         r["g4_policy"]["total"] == r["g4_random"]["total"] and
         r["g4_policy"]["total"] >= 120,
         "residual wild rollout coverage")
    need(r["train_action_accuracy"]["g3"] >= 0.8 and
         r["train_action_accuracy"]["g4"] >= 0.8,
         "residual policies fit the expert moves on train states")

    nf = res["normal_form"]
    need(nf["pairs_passed"] == nf["pairs"] and nf["duplicate_ranks"] == 0,
         "normal form rank/unrank injective and canonical")
    need(nf["encode_roundtrip_ok"] == nf["encode_roundtrip_total"],
         "rational encode/decode roundtrip")
    need(nf["uniform_rank"]["samples"] == 500 and
         nf["naive_coeff"]["samples"] == 500,
         "normal-form contrast uses 500 samples each")
    need(nf["naive_coeff"]["unique"] < nf["naive_coeff"]["samples"],
         "naive coefficient sampling keeps duplicates")
    need(nf["uniform_rank"]["unique"] == nf["uniform_rank"]["samples"],
         "uniform canonical sampling has no duplicates")
    need(nf["uniform_rank"]["roundtrip_ok"] ==
         nf["uniform_rank"]["samples"],
         "rank/unrank roundtrip on sampled canonical pairs")
    return fails


def _print_summary(res):
    q = res["quad_root_case"]
    print(f"[1/7] quad root cases: tree depth {q['gate']['depth']} "
          f"acc {q['gate']['accuracy']} | MLP baseline "
          f"{q['mlp_baseline']['accuracy']} | held-out recalls "
          f"{[c['recall'] for c in q['heldout_cases']]}")
    s = res["hermite_support"]
    print(f"[2/7] hermite support: tree depth {s['gate']['depth']} "
          f"valid {s['gate']['valid_rate']} | MLP baseline "
          f"{s['mlp_baseline']['valid_rate']}")
    print(f"      support MLP validity by mask: "
          f"{s['mlp_baseline']['by_mask']}")
    g = res["generator_first"]
    print(f"[3/7] generator-first: quad {g['quad_samples_accepted']}/"
          f"{g['quad_samples_total']} kinds {g['quad_kinds_verified']}/3, "
          f"matrix {g['matrix_samples_accepted']}/"
          f"{g['matrix_samples_total']} forms "
          f"{g['matrix_forms_verified']}/5")
    for grammar in ("g3", "g4"):
        sw = g["g3_g4_policy"][grammar]["splits"]["test_wild"]
        print(f"      {grammar} wild: accepted {sw['accepted']}/"
              f"{sw['samples']} first_try {sw['first_try_rate']} "
              f"unique {sw['mean_unique']} ge2 {sw['ge2']}")
    p = res["projection"]
    for lay in p["layers"]:
        print(f"[4/7] projection layer {lay['layer']}: mse "
              f"{lay['mse_first']}->{lay['mse_last']} pre-badness "
              f"train {lay['pre_badness_train']} test "
              f"{lay['pre_badness_test']} raw_valid train "
              f"{lay['raw_valid_train']}/{p['n_train']} | projected "
              f"{lay['post_valid_train']}/{p['n_train']} + "
              f"{lay['post_valid_test']}/{p['n_test']}")
    o = res["orbit_space"]
    print(f"[5/7] orbit space: tree depth {o['gate']['depth']} acc "
          f"{o['gate']['accuracy']} | MLP baseline "
          f"{o['mlp_baseline']['accuracy']} | cert "
          f"{o['certificates']['ok']}/{o['certificates']['total']} | section "
          f"{o['section']['valid']}/{o['section']['total']} distinct "
          f"{o['section']['distinct_witness_rate']}")
    r = res["residual_descent"]
    for name in ("g3_policy", "g4_policy", "g3_random", "g4_random"):
        x = r[name]
        print(f"[6/7] residual {name}: solved {x['solved']}/{x['total']} "
              f"mean_steps {x['mean_steps']} mean_reward {x['mean_reward']} "
              f"false_acc {x['false_accepts']} tele "
              f"{x['telescoping_mismatches']}")
    print(f"      residual policy train action accuracy "
          f"{r['train_action_accuracy']}")
    nf = res["normal_form"]
    print(f"[7/7] normal form: pairs {nf['pairs_passed']}/{nf['pairs']} "
          f"dup ranks {nf['duplicate_ranks']} | uniform rank unique "
          f"{nf['uniform_rank']['unique']}/{nf['uniform_rank']['samples']} | "
          f"naive coeff unique {nf['naive_coeff']['unique']}/"
          f"{nf['naive_coeff']['samples']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=0,
                    help="run seeds 1..N; seed 1 writes --out-json, "
                         "seed k > 1 writes <out>_seed<k>.json")
    ap.add_argument("--out-json", default=DEFAULT_OUT)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)
    if args.seeds > 0:
        seeds = list(range(1, args.seeds + 1))
    else:
        seeds = [args.seed]
    base = os.path.abspath(args.out_json)
    any_fail = False
    for sd in seeds:
        res = run_all(sd)
        _print_summary(res)
        fails = evaluate_thresholds(res)
        res["threshold_failures"] = fails
        if not args.no_write:
            if args.seeds > 0 and sd != 1:
                root, ext = os.path.splitext(base)
                out = f"{root}_seed{sd}{ext or '.json'}"
            else:
                out = base
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, "w") as fh:
                json.dump(res, fh, indent=1)
                fh.write("\n")
            print(f"wrote {out}")
        print(f"seed {sd} wall {res['wall_s']}s")
        if fails:
            any_fail = True
            print(f"2MC6 TRAIN seed {sd}: FAIL")
            for f in fails:
                print("  -", f)
        else:
            print(f"2MC6 TRAIN seed {sd}: ALL SEVEN PRIMITIVES "
                  "TRAINED AND EXACTLY VERIFIED")
    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
