#!/usr/bin/env python3
"""Conformal acceptance thresholds for 2M5 (scripts/calibrate_conformal_2m5.py).

For each family, pick the smallest verdict threshold t such that the
empirical fraction of NOT-fully-valid calibration rows (label < 4)
with verdict >= t is <= alpha (default 0.01).  This is a split-conformal
style finite-sample bound on the false-accept rate at the gate.
Writes generation_2/2M/2M5/conformal.json (per-family + global), consumed
by solve.py:sound_threshold.  Clone-1 verdicts only (aliased clones are
identical by construction, so this loses nothing).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M4", "scripts"))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M1"))

from eval_2m4_all import load_musd, load_split  # noqa: E402

MODELS = os.path.join(REPO, "generation_2", "2M", "2M5", "models")
PLUGIN = os.path.join(REPO, "generation_2", "2M", "2M5", "plugin",
                      "alu_verify_inprocess.so")
CORPUS = os.path.join(REPO, "generation_1", "I7", "corpus")
FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
            "probability", "combinatorics", "geometry", "logic"]
FAM_ID = {f: i for i, f in enumerate(FAMILIES)}


def load_bridge():
    lib = ctypes.CDLL(PLUGIN)
    lib.lancius_verify_init_shared.argtypes = [ctypes.c_char_p]
    lib.lancius_verify_init_shared.restype = ctypes.c_int
    lib.lancius_verify_one.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_float)]
    lib.lancius_verify_one.restype = ctypes.c_int
    lib.lancius_verify_cleanup.argtypes = []
    rc = lib.lancius_verify_init_shared(MODELS.encode())
    if rc != 0:
        raise SystemExit(f"bridge init failed rc={rc}")
    return lib


def verdict1(lib, fam_idx: int, vec: np.ndarray) -> float:
    arr = np.ascontiguousarray(vec, dtype=np.float64)
    ptr = (ctypes.c_double * 65)(*arr.tolist())
    v = ctypes.c_double(0.0)
    c = ctypes.c_float(0.0)
    rc = lib.lancius_verify_one(fam_idx, 1, ptr, 65,
                                ctypes.byref(v), ctypes.byref(c))
    return float(v.value) if rc == 0 else 0.0


def threshold_for(verdicts: np.ndarray, labels: np.ndarray, alpha: float) -> float:
    inv = np.sort(verdicts[labels < 4])[::-1]  # descending
    if len(inv) == 0:
        return 0.8
    k = int(np.floor(alpha * len(inv)))
    k = min(k, len(inv) - 1)
    return float(inv[k]) + 1e-9



def _pava(x, y):
    """Isotonic regression (increasing) via pool-adjacent-violators.
    Returns (fitted values at sorted-unique x knots via block means,
    knot x values, block fitted values)."""
    order = np.argsort(x)
    xs, ys = x[order], y[order].astype(np.float64)
    # block pooling on sorted points (equal x pooled by construction of sort stability is fine)
    vals = list(ys)
    wts = [1.0] * len(ys)
    i = 0
    # classic PAVA with back-pooling
    blocks = [[float(v), 1.0] for v in ys]
    idx = 0
    while idx < len(blocks) - 1:
        if blocks[idx][0] > blocks[idx + 1][0]:
            tw = blocks[idx][1] + blocks[idx + 1][1]
            tv = (blocks[idx][0] * blocks[idx][1] + blocks[idx + 1][0] * blocks[idx + 1][1]) / tw
            blocks[idx] = [tv, tw]
            del blocks[idx + 1]
            if idx > 0:
                idx -= 1
        else:
            idx += 1
    fitted_sorted = np.empty(len(ys))
    pos = 0
    for v, w in blocks:
        cnt = int(round(w))
        fitted_sorted[pos:pos + cnt] = v
        pos += cnt
    knots_x = xs
    knots_y = fitted_sorted
    return knots_x, knots_y


def _isotonic_eval(kx, ky, xs_new):
    return np.interp(xs_new, kx, ky)


def _isotonic_experiment(lib, mu, sd, alpha, rows):
    """Split-half comparison: raw conformal threshold vs isotonic-
    calibrated threshold, evaluated on held-out half (R9)."""
    print(f"isotonic experiment alpha={alpha} (split-half per family)")
    print(f"{'family':16s} {'rawFPR':>8s} {'rawTPR':>8s} {'isoFPR':>8s} {'isoTPR':>8s}")
    for fam in FAMILIES:
        X, L, _S = load_split(CORPUS, fam, "val", rows, mu, sd)
        stride = max(1, len(X) // rows)
        idx = np.arange(0, len(X), stride)[:rows]
        vs = np.array([verdict1(lib, FAM_ID[fam], X[i]) for i in idx])
        ls = L[idx]
        m = len(vs) // 2
        vA, lA, vB, lB = vs[:m], ls[:m], vs[m:], ls[m:]
        # raw conformal on A
        t_raw = threshold_for(vA, lA, alpha)
        raw_fpr = float(np.mean(vB[lB < 4] >= t_raw)) if np.any(lB < 4) else 0.0
        raw_tpr = float(np.mean(vB[lB == 4] >= t_raw)) if np.any(lB == 4) else 0.0
        # isotonic on A: threshold on calibrated prob with same alpha rule
        kx, ky = _pava(vA, (lA == 4).astype(np.float64))
        pA = _isotonic_eval(kx, ky, vA)
        inv = np.sort(pA[lA < 4])[::-1]
        if len(inv) == 0:
            pt = 0.8
        else:
            k = min(int(np.floor(alpha * len(inv))), len(inv) - 1)
            pt = float(inv[k]) + 1e-12
        pB = _isotonic_eval(kx, ky, vB)
        iso_fpr = float(np.mean(pB[lB < 4] >= pt)) if np.any(lB < 4) else 0.0
        iso_tpr = float(np.mean(pB[lB == 4] >= pt)) if np.any(lB == 4) else 0.0
        print(f"{fam:16s} {raw_fpr:8.4f} {raw_tpr:8.4f} {iso_fpr:8.4f} {iso_tpr:8.4f}")

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--rows", type=int, default=1000)
    ap.add_argument("--isotonic-eval", action="store_true",
                    help="split-half raw-vs-isotonic conformal comparison (no file written)")
    ap.add_argument("--out", default=os.path.join(
        REPO, "generation_2", "2M", "2M5", "conformal.json"))
    args = ap.parse_args()

    lib = load_bridge()
    mu, sd = load_musd(CORPUS)
    if args.isotonic_eval:
        _isotonic_experiment(lib, mu, sd, args.alpha, args.rows)
        lib.lancius_verify_cleanup()
        return 0
    per_family = {}
    all_v, all_l = [], []
    print(f"alpha={args.alpha} rows/family={args.rows}")
    for fam in FAMILIES:
        X, L, _S = load_split(CORPUS, fam, "val", args.rows, mu, sd)
        stride = max(1, len(X) // args.rows)
        idx = np.arange(0, len(X), stride)[:args.rows]
        vs = np.array([verdict1(lib, FAM_ID[fam], X[i]) for i in idx])
        ls = L[idx]
        t = threshold_for(vs, ls, args.alpha)
        fpr08 = float(np.mean(vs[ls < 4] >= 0.8)) if np.any(ls < 4) else 0.0
        fprt = float(np.mean(vs[ls < 4] >= t)) if np.any(ls < 4) else 0.0
        per_family[fam] = t
        all_v.append(vs)
        all_l.append(ls)
        print(f"  {fam:16s} thr={t:+.4f}  FPR@0.8={fpr08:.4f}  FPR@thr={fprt:.4f}  n={len(ls)}")
    av = np.concatenate(all_v)
    al = np.concatenate(all_l)
    glob = threshold_for(av, al, args.alpha)
    out = {"alpha": args.alpha, "global": glob, "per_family": per_family,
           "rows_per_family": args.rows}
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"global thr={glob:+.4f} -> {args.out}")
    lib.lancius_verify_cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
