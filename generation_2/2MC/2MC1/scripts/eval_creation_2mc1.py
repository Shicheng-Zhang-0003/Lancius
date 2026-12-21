#!/usr/bin/env python3
"""Evaluate the 2MC1 creation-only model (best.bin from train_create).

Replicates the trainer's inpaint forward in float64 numpy:
normalize with checkpoint mu/sd, zero masked coords 53/57/61 in
normalized space, tanh MLP, denormalize.  Metrics per family on the
I7 test splits: masked-coord MSE (raw units), full-row MSE, oracle
agreement (exact sparse-label rule applied to the created row),
balanced accuracy of created-label==4 vs true==4, false-valid rate,
plus a context-permutation control (coords 50/55/58/59/60 shuffled
across rows; balanced-acc must collapse toward the prior).

Usage: python3 generation_2/2MC/2MC1/scripts/eval_creation_2mc1.py
       [--ckpt generation_2/2MC/2MC1/training_create_pooled/best.bin]
Exit 0 always (measurement); FAIL only on load errors.
"""

from __future__ import annotations

import argparse
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
SRC = os.path.join(REPO, "generation_1", "I7", "corpus")
FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
            "probability", "combinatorics", "geometry", "logic"]
MASK = (53, 57, 61)
CONTEXT = (50, 55, 58, 59, 60)


class Model(tuple):
    """Checkpoint tuple (10 fields) plus optional linear-skip attributes."""

    skip_W = None
    skip_b = None


def load_ckpt(path: str):
    buf = open(path, "rb").read()
    off = 0

    def take(fmt):
        nonlocal off
        n = struct.calcsize(fmt)
        vals = struct.unpack_from(fmt, buf, off)
        off += n
        return vals

    (magic,) = take("<I")
    if magic not in (0x43385243, 0x43385244):  # "CR8C" v1 / "CR8D" v2
        raise SystemExit(f"FAIL: bad checkpoint magic {magic:#x}")
    has_skip = magic == 0x43385244
    IN, OUT, H1, H2, BATCH = take("<5Q")
    # layout: long step, double best_mse, uint64 rng_state
    step = struct.unpack_from("<q", buf, off)[0]; off += 8
    best_mse = struct.unpack_from("<d", buf, off)[0]; off += 8
    off += 8  # rng_state

    def take_arr(n):
        nonlocal off
        a = np.frombuffer(buf, dtype=np.float64, count=n, offset=off).copy()
        off += 8 * n
        return a

    muX = take_arr(IN); sdX = take_arr(IN)
    muY = take_arr(OUT); sdY = take_arr(OUT)
    W1 = take_arr(IN * H1).reshape(IN, H1); b1 = take_arr(H1)
    W2 = take_arr(H1 * H2).reshape(H1, H2); b2 = take_arr(H2)
    W3 = take_arr(H2 * OUT).reshape(H2, OUT); b3 = take_arr(OUT)
    Ws = bs = None
    if has_skip:
        Ws = take_arr(IN * OUT).reshape(IN, OUT); bs = take_arr(OUT)
    nparams = IN * H1 + H1 + H1 * H2 + H2 + H2 * OUT + OUT
    if has_skip:
        nparams += IN * OUT + OUT
    print(f"ckpt: {path} step={step} best_val_mse={best_mse:.6g} "
          f"{IN}->{H1}->{H2}->{OUT} params={nparams} ({nparams/1e6:.3f}M)"
          + (" +skip" if has_skip else ""))
    model = Model((muX, sdX, muY, sdY, W1, b1, W2, b2, W3, b3))
    model.skip_W = Ws
    model.skip_b = bs
    return model


def create(model, Xraw):
    muX, sdX, muY, sdY, W1, b1, W2, b2, W3, b3 = model
    Xn = (Xraw - muX) / sdX
    Xn[:, list(MASK)] = 0.0
    h1 = np.tanh(Xn @ W1 + b1)
    h2 = np.tanh(h1 @ W2 + b2)
    z = h2 @ W3 + b3
    if getattr(model, "skip_W", None) is not None:
        z = z + Xn @ model.skip_W + model.skip_b
    return z * sdY + muY


def oracle_labels(X):
    struct_ok = X[:, 50] >= 0.5
    final_exact = X[:, 53] >= 0.5
    undecidable = X[:, 55] >= 0.5
    n_wrong = X[:, 57] > 0.5
    overall = X[:, 59] >= 0.5
    local_exact = X[:, 61] >= 0.5
    is_final = X[:, 60] >= 0.5
    lab = np.full(len(X), 4, dtype=int)
    lab[n_wrong & ~local_exact & final_exact] = 3
    nf = ~final_exact
    lab[nf & is_final & ~local_exact] = 1
    lab[nf & ~(is_final & ~local_exact)] = 4
    lab[overall & ~final_exact] = 1
    lab[overall & final_exact & n_wrong] = 3
    lab[overall & final_exact & ~n_wrong] = 4
    lab[~struct_ok] = 0
    lab[undecidable] = 2
    return lab


def metrics(true_lab, created):
    pred = oracle_labels(created)
    agree = float(np.mean(pred == true_lab))
    tp = int(np.sum((true_lab == 4) & (pred == 4)))
    fn = int(np.sum((true_lab == 4) & (pred != 4)))
    fp = int(np.sum((true_lab != 4) & (pred == 4)))
    tn = int(np.sum((true_lab != 4) & (pred != 4)))
    bacc = 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp))
    fvr = fp / max(1, fp + tn)
    return agree, bacc, fvr


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default=os.path.join(
        REPO, "generation_2", "2MC", "2MC1", "training_create_pooled",
        "best.bin"))
    args = ap.parse_args()
    if not os.path.exists(args.ckpt):
        print(f"FAIL: checkpoint not found: {args.ckpt}")
        return 1
    model = load_ckpt(args.ckpt)
    rng = np.random.default_rng(2026)
    print(f"{'family':16s} {'maskMSE':>9s} {'fullMSE':>9s} {'agree':>7s} "
          f"{'bacc':>6s} {'fvalid':>7s} {'bacc-shuf':>10s}")
    for fam in FAMILIES:
        X = np.fromfile(os.path.join(SRC, fam, "test.X.bin"),
                        dtype=np.float64).reshape(-1, 65)
        L = np.fromfile(os.path.join(SRC, fam, "test.L.bin"),
                        dtype=np.int32)
        F = create(model, X)
        mask_mse = float(np.mean((F[:, list(MASK)] - X[:, list(MASK)]) ** 2))
        full_mse = float(np.mean((F - X) ** 2))
        agree, bacc, fvr = metrics(L, F)
        Xs = X.copy()
        Xs[:, list(CONTEXT)] = X[rng.permutation(len(X))][:, list(CONTEXT)]
        _a, bacc_s, _f = metrics(L, create(model, Xs))
        print(f"{fam:16s} {mask_mse:9.4f} {full_mse:9.5f} {agree:7.3f} "
              f"{bacc:6.3f} {fvr:7.3f} {bacc_s:10.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
