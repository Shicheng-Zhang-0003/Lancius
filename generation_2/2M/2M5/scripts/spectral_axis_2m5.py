#!/usr/bin/env python3
"""Spectral axis weights for 2M5 graph3d x-coordinates.

For each family, builds a kNN similarity graph over a subsample of raw
I7 corpus rows, takes the first two non-trivial Laplacian eigenvectors
(Laplacian eigenmaps), and regresses them onto the 65 features to get
runtime Nyström weights w1,w2 (solve.py:_spectral_x uses w1).
Writes generation_2/2M/2M5/spectral/spectral_<family>.json.

Also reports, per family:
  - kNN label purity in spectral 2D vs predicate-bit buckets vs raw X
  - Euclidean vs Poincare-ball distortion on landmark subsets
    (diagnostic for whether a hyperbolic x-axis would help)
"""

from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
SRC = os.path.join(REPO, "generation_1", "I7", "corpus")
DST = os.path.join(HERE, "..", "spectral")
FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
            "probability", "combinatorics", "geometry", "logic"]
N = 2000
KNN = 10


def knn_purity(Z: np.ndarray, L: np.ndarray, k: int = 5) -> float:
    # pairwise distances (2000x2000 fine)
    sq = np.sum(Z ** 2, axis=1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2 * Z @ Z.T, 0.0)
    np.fill_diagonal(D2, np.inf)
    nn = np.argpartition(D2, k, axis=1)[:, :k]
    agree = np.mean(L[nn] == L[:, None])
    return float(agree)


def bits_bucket_purity(X: np.ndarray, L: np.ndarray) -> float:
    cols = [50, 53, 55, 57, 60, 61]
    b = np.zeros(len(X), dtype=int)
    for i, c in enumerate(cols):
        b += (X[:, c] >= 0.5).astype(int) << i
    agree = 0
    for v in np.unique(b):
        m = b == v
        vals, counts = np.unique(L[m], return_counts=True)
        agree += counts.max()
    return agree / len(X)


def poincare_dist(a: np.ndarray, b: np.ndarray) -> float:
    # a,b rows in unit ball (already scaled); dist = acosh(1+2|a-b|^2/((1-|a|^2)(1-|b|^2)))
    num = 1.0 + 2.0 * np.sum((a - b) ** 2, axis=1) / np.maximum(
        (1 - np.sum(a ** 2, axis=1)) * (1 - np.sum(b ** 2, axis=1)), 1e-12)
    return np.arccosh(np.clip(num, 1.0, None))


def stress(Za: np.ndarray, Zb: np.ndarray, idx: np.ndarray) -> float:
    # normalized RMSE between pairwise distances in Za and Zb on idx
    A, B = Za[idx], Zb[idx]
    da = np.sqrt(np.maximum(np.sum(A**2,1)[:,None]+np.sum(A**2,1)[None,:]-2*A@A.T,0))
    db = np.sqrt(np.maximum(np.sum(B**2,1)[:,None]+np.sum(B**2,1)[None,:]-2*B@B.T,0))
    m = np.triu(np.ones_like(da, dtype=bool), 1)
    num = np.sqrt(np.mean((da[m] - db[m]) ** 2))
    den = np.sqrt(np.mean(da[m] ** 2))
    return float(num / den) if den > 0 else 0.0


def main() -> int:
    os.makedirs(DST, exist_ok=True)
    rng = np.random.RandomState(7)
    for fam in FAMILIES:
        Xall = np.fromfile(os.path.join(SRC, fam, "train.X.bin"),
                           dtype=np.float64).reshape(-1, 65)
        Lall = np.fromfile(os.path.join(SRC, fam, "train.L.bin"),
                           dtype=np.int32)
        stride = max(1, len(Xall) // N)
        X = Xall[::stride][:N].copy()
        L = Lall[::stride][:N]
        center = X.mean(axis=0)
        Xc = X - center
        # cosine-ish affinity on standardized rows
        scale = X.std(axis=0)
        scale[scale < 1e-12] = 1.0
        Xs = Xc / scale
        sq = np.sum(Xs ** 2, axis=1)
        D2 = np.maximum(sq[:, None] + sq[None, :] - 2 * Xs @ Xs.T, 0.0)
        n = len(X)
        knn_idx = np.argpartition(D2, KNN, axis=1)[:, :KNN]
        kth = np.sort(D2, axis=1)[:, KNN]
        sigma2 = float(np.median(kth[kth > 0])) if np.any(kth > 0) else 1.0
        W = np.zeros((n, n))
        for i in range(n):
            js = knn_idx[i]
            W[i, js] = np.exp(-D2[i, js] / max(sigma2, 1e-12))
        W = np.maximum(W, W.T)
        deg = W.sum(axis=1)
        Dm12 = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
        Lsym = np.eye(n) - W * Dm12[:, None] * Dm12[None, :]
        evals, evecs = np.linalg.eigh(Lsym)
        # skip constant eigenvector (index 0)
        U = evecs[:, 1:3]  # n x 2 spectral coords (eigenmaps)
        # regress coords onto centered raw features (Nyström weights)
        A = Xc.T @ Xc + 1e-6 * np.eye(65)
        Wt = np.linalg.solve(A, Xc.T @ U)  # 65 x 2
        proj = Xc @ Wt
        lo = [float(np.quantile(proj[:, j], 0.01)) for j in range(2)]
        hi = [float(np.quantile(proj[:, j], 0.99)) for j in range(2)]
        # diagnostics
        p_spec = knn_purity(U, L)
        p_raw = knn_purity(Xs, L)
        p_bits = bits_bucket_purity(X, L)
        # hyperbolic distortion diagnostic on 300 landmarks
        idx = rng.choice(n, size=min(300, n), replace=False)
        Z = U.copy()
        r = np.sqrt(np.sum(Z ** 2, axis=1, keepdims=True))
        Zball = Z * (np.tanh(r) / np.maximum(r, 1e-12)) * 0.999
        # Euclidean stress: spectral vs raw-standardized; hyperbolic: poincare vs raw
        # (compare distance matrices directly, euclidean-in-ball as proxy for ball coords)
        d_raw = np.sqrt(np.maximum(np.sum(Xs[idx]**2,1)[:,None]+np.sum(Xs[idx]**2,1)[None,:]-2*Xs[idx]@Xs[idx].T,0))
        def stress_vs(Dtarget):
            # scale-normalize both distance matrices (mean distance = 1)
            # before RMSE -- otherwise scale mismatch dominates.
            m = np.triu(np.ones_like(Dtarget, dtype=bool), 1)
            Dt = Dtarget / max(np.mean(Dtarget[m]), 1e-12)
            Dr = d_raw / max(np.mean(d_raw[m]), 1e-12)
            return float(np.sqrt(np.mean((Dt[m]-Dr[m])**2)))
        Zsub = Z[idx]
        d_euc = np.sqrt(np.maximum(np.sum(Zsub**2,1)[:,None]+np.sum(Zsub**2,1)[None,:]-2*Zsub@Zsub.T,0))
        # hyperbolic pairwise
        # compute via broadcasting loops on index pairs (300^2 fine)
        ii, jj = np.triu_indices(len(idx), 1)
        d_hyp_vals = poincare_dist(Zball[idx][ii], Zball[idx][jj])
        d_hyp = np.zeros((len(idx), len(idx)))
        d_hyp[ii, jj] = d_hyp_vals; d_hyp[jj, ii] = d_hyp_vals
        s_euc = stress_vs(d_euc)
        s_hyp = stress_vs(d_hyp)
        out = {
            "center": center.tolist(),
            "w1": Wt[:, 0].tolist(),
            "w2": Wt[:, 1].tolist(),
            "lo": lo, "hi": hi,
            "diagnostics": {
                "purity_spectral2d": p_spec,
                "purity_raw": p_raw,
                "purity_bits_bucket": p_bits,
                "stress_euclidean": s_euc,
                "stress_poincare": s_hyp,
                "n": int(n),
            },
        }
        with open(os.path.join(DST, f"spectral_{fam}.json"), "w") as fh:
            json.dump(out, fh)
        print(f"{fam:16s} purity spec={p_spec:.3f} raw={p_raw:.3f} bits={p_bits:.3f} "
              f"| stress euc={s_euc:.3f} poincare={s_hyp:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
