#!/usr/bin/env python3
"""Sheaf-coherence diagnostic for 2M5 judges.

Builds a kNN similarity graph over held-out corpus rows (per family),
scores each node with the judge (clone 1), and measures local verdict
incoherence: mean |v_i - v_j| over graph neighbours.  If the judge's
verdict function is locally coherent (a sheaf-like section), smooth
regions should have low incoherence; incoherent nodes are where local
verdicts fail to glue -- candidate zones to distrust the judge and
defer to the exact checker.

Reports per family: Pearson corr(incoherence, |error|), mean
incoherence for correct vs wrong rows, error rate in the most
incoherent decile vs the rest.
"""

from __future__ import annotations

import ctypes
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M4", "scripts"))

from eval_2m4_all import load_musd, load_split, LEVELS  # noqa: E402

MODELS = os.path.join(REPO, "generation_2", "2M", "2M5", "models")
PLUGIN = os.path.join(REPO, "generation_2", "2M", "2M5", "plugin",
                      "alu_verify_inprocess.so")
CORPUS = os.path.join(REPO, "generation_1", "I7", "corpus")
FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
            "probability", "combinatorics", "geometry", "logic"]
FAM_ID = {f: i for i, f in enumerate(FAMILIES)}
ROWS = 1000
KNN = 8


def main() -> int:
    lib = ctypes.CDLL(PLUGIN)
    lib.lancius_verify_init_shared.argtypes = [ctypes.c_char_p]
    lib.lancius_verify_init_shared.restype = ctypes.c_int
    lib.lancius_verify_one.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_float)]
    lib.lancius_verify_one.restype = ctypes.c_int
    lib.lancius_verify_cleanup.argtypes = []
    have_probs = hasattr(lib, "lancius_verify_one_probs")
    if have_probs:
        lib.lancius_verify_one_probs.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
            ctypes.c_int, ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double)]
        lib.lancius_verify_one_probs.restype = ctypes.c_int
    if lib.lancius_verify_init_shared(MODELS.encode()) != 0:
        raise SystemExit("bridge init failed")
    mu, sd = load_musd(CORPUS)

    def verdict1(fam_idx: int, vec: np.ndarray) -> float:
        arr = np.ascontiguousarray(vec, dtype=np.float64)
        ptr = (ctypes.c_double * 65)(*arr.tolist())
        v = ctypes.c_double(0.0)
        c = ctypes.c_float(0.0)
        rc = lib.lancius_verify_one(fam_idx, 1, ptr, 65,
                                    ctypes.byref(v), ctypes.byref(c))
        return float(v.value) if rc == 0 else 0.0

    def verdict1_probs(fam_idx: int, vec: np.ndarray):
        arr = np.ascontiguousarray(vec, dtype=np.float64)
        ptr = (ctypes.c_double * 65)(*arr.tolist())
        if not have_probs:
            return verdict1(fam_idx, vec), None
        probs = (ctypes.c_double * 5)()
        v = ctypes.c_double(0.0)
        rc = lib.lancius_verify_one_probs(fam_idx, 1, ptr, 65, probs,
                                          ctypes.byref(v))
        if rc != 0:
            return 0.0, None
        return float(v.value), [float(x) for x in probs]

    sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M5"))
    import solve as S5  # noqa: E402
    creates = S5.CreateBridge(verbose=False)
    print(f"{'family':16s} {'corr(inc,|e|)':>13s} {'inc@wrong':>10s} "
          f"{'inc@right':>10s} {'err@top10%inc':>13s} {'err@rest':>9s}")
    firstpass = {}
    for fam in FAMILIES:
        X, L, _S = load_split(CORPUS, fam, "test", ROWS, mu, sd)
        n = len(X)
        if have_probs:
            vp = [verdict1_probs(FAM_ID[fam], X[i]) for i in range(n)]
            V = np.array([v for v, _p in vp])
            P = np.array([p for _v, p in vp]) if all(p is not None for _v, p in vp) else None
        else:
            V = np.array([verdict1(FAM_ID[fam], X[i]) for i in range(n)])
            P = None
        raw = X * sd + mu
        # cosine kNN on raw rows
        Xn = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
        sim = Xn @ Xn.T
        np.fill_diagonal(sim, -np.inf)
        nn = np.argpartition(-sim, KNN, axis=1)[:, :KNN]
        incoh = np.mean(np.abs(V[nn] - V[:, None]), axis=1)
        err = np.abs(V - LEVELS[L])
        wrong = np.clip(np.round((V + 1) * 2), 0, 4).astype(int) != L
        corr = float(np.corrcoef(incoh, err)[0, 1]) if np.std(incoh) > 0 else 0.0
        thr = np.quantile(incoh, 0.9)
        top = incoh >= thr
        print(f"{fam:16s} {corr:13.3f} "
              f"{float(np.mean(incoh[wrong])) if wrong.any() else float('nan'):10.4f} "
              f"{float(np.mean(incoh[~wrong])):10.4f} "
              f"{float(np.mean(wrong[top])):13.3f} "
              f"{float(np.mean(wrong[~top])):9.3f}  (acc={1-float(np.mean(wrong)):.4f})")
        firstpass[fam] = (V, P, nn, err, wrong)

    if have_probs:
        print("\nFisher (posterior) incoherence vs verdict incoherence:")
        print(f"{'family':16s} {'corrF(inc,|e|)':>14s} {'corrV':>8s} "
              f"{'err@top10%F':>12s} {'err@restF':>10s}")
        for fam in FAMILIES:
            V, P, nn, err, wrong = firstpass[fam]
            if P is None:
                print(f"{fam:16s} n/a")
                continue
            sqrtP = np.sqrt(np.clip(P, 0.0, None))
            bc = np.clip(sqrtP @ sqrtP.T, 0.0, 1.0)
            dist = (2.0 / np.pi) * np.arccos(bc)
            incohF = np.mean(dist[np.arange(len(V))[:, None], nn], axis=1)
            incohV = np.mean(np.abs(V[nn] - V[:, None]), axis=1)
            corrF = float(np.corrcoef(incohF, err)[0, 1]) if np.std(incohF) > 0 else 0.0
            corrV = float(np.corrcoef(incohV, err)[0, 1]) if np.std(incohV) > 0 else 0.0
            thrF = np.quantile(incohF, 0.9)
            topF = incohF >= thrF
            print(f"{fam:16s} {corrF:14.3f} {corrV:8.3f} "
                  f"{float(np.mean(wrong[topF])):12.3f} "
                  f"{float(np.mean(wrong[~topF])):10.3f}")

    # --- created rows: where judge/oracle disagreements actually live ---
    print("\ncreated rows (judge vs exact oracle label):")
    print(f"{'family':16s} {'corr(inc,|e|)':>13s} {'inc@disagree':>13s} "
          f"{'inc@agree':>10s} {'dis@top10%':>11s} {'dis@rest':>9s}")
    for fam in FAMILIES:
        X, L, _S = load_split(CORPUS, fam, "test", 500, mu, sd)
        raw = X * sd + mu
        created = []
        for i in range(len(X)):
            c = creates.create(fam, raw[i])
            if c is not None:
                created.append(c)
        if len(created) < 50:
            print(f"{fam:16s} n/a")
            continue
        C = np.array(created)
        Cn = np.clip((C - mu) / sd, -8, 8)
        V = np.array([verdict1(FAM_ID[fam], Cn[i]) for i in range(len(Cn))])
        ora = np.array([S5._oracle_label_raw(c) for c in C])
        err = np.abs(V - LEVELS[ora])
        pred = np.clip(np.round((V + 1) * 2), 0, 4).astype(int)
        dis = pred != ora
        Xn = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
        sim = Xn @ Xn.T
        np.fill_diagonal(sim, -np.inf)
        nn = np.argpartition(-sim, KNN, axis=1)[:, :KNN]
        incoh = np.mean(np.abs(V[nn] - V[:, None]), axis=1)
        corr = float(np.corrcoef(incoh, err)[0, 1]) if np.std(incoh) > 0 else 0.0
        thr = np.quantile(incoh, 0.9)
        top = incoh >= thr
        print(f"{fam:16s} {corr:13.3f} "
              f"{float(np.mean(incoh[dis])) if dis.any() else float('nan'):13.4f} "
              f"{float(np.mean(incoh[~dis])):10.4f} "
              f"{float(np.mean(dis[top])):11.3f} "
              f"{float(np.mean(dis[~top])):9.3f}  (disagree={float(np.mean(dis)):.3f})")
    if creates.available:
        creates.close()
    lib.lancius_verify_cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
