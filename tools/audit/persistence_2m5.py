#!/usr/bin/env python3
"""0-dimensional persistence diagnostic for 2M5 solution regions.

Sweeps a threshold downward over judge verdicts on a kNN graph of
held-out corpus rows (union-find over superlevel sets {v >= t}).
Tracks connected components of the high-verdict region: how many
basins exist, how large the largest is, and when components merge.
This is the merge-tree (0-dim persistence) of the verdict field --
a coverage/topology audit of the solution space per family.
"""

from __future__ import annotations

import ctypes
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M4", "scripts"))

from eval_2m4_all import load_musd, load_split  # noqa: E402

MODELS = os.path.join(REPO, "generation_2", "2M", "2M5", "models")
PLUGIN = os.path.join(REPO, "generation_2", "2M", "2M5", "plugin",
                      "alu_verify_inprocess.so")
CORPUS = os.path.join(REPO, "generation_1", "I7", "corpus")
FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
            "probability", "combinatorics", "geometry", "logic"]
FAM_ID = {f: i for i, f in enumerate(FAMILIES)}
ROWS = 2000
KNN = 10


class DSU:
    def __init__(self, n):
        self.p = list(range(n))
        self.sz = [1] * n

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.sz[ra] < self.sz[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        self.sz[ra] += self.sz[rb]
        return True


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

    print(f"{'family':16s} {'comp@0.8':>8s} {'largest@0.8':>12s} "
          f"{'comp@0.0':>9s} {'largest@0.0':>12s} {'merges':>7s} {'peakcomp':>9s}")
    for fam in FAMILIES:
        X, L, _S = load_split(CORPUS, fam, "test", ROWS, mu, sd)
        n = len(X)
        V = np.array([verdict1(FAM_ID[fam], X[i]) for i in range(n)])
        raw = X * sd + mu
        Xn = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
        sim = Xn @ Xn.T
        np.fill_diagonal(sim, -np.inf)
        nn = np.argpartition(-sim, KNN, axis=1)[:, :KNN]
        adj = [[] for _ in range(n)]
        for i in range(n):
            for j in nn[i]:
                adj[i].append(int(j))
        order = np.argsort(-V)
        dsu = DSU(n)
        active = np.zeros(n, dtype=bool)
        parent = list(range(n))
        # component sizes via DSU.sz at roots; track snapshots in sweep
        snap = {}
        merges = 0
        peak = 0
        comp_count = 0
        checkpoints = {0.8: None, 0.5: None, 0.0: None}
        thresholds = sorted(checkpoints.keys(), reverse=True)
        ti = 0
        # DSU with explicit parent dict for counting (reuse DSU class)
        dsu2 = DSU(n)
        active = np.zeros(n, dtype=bool)
        for idx in order:
            active[idx] = True
            comp_count += 1
            for j in adj[idx]:
                if active[j] and dsu2.union(idx, j):
                    comp_count -= 1
                    merges += 1
            peak = max(peak, comp_count)
            while ti < len(thresholds) and V[idx] < thresholds[ti]:
                # snapshot BEFORE activating nodes below threshold: handled
                # by recording current state at crossing below
                ti += 1
            # record snapshots when crossing thresholds (approx: after
            # processing all nodes with V >= t, i.e. check next node)
            # simpler: snapshot at exact activation boundaries below
            for t in thresholds:
                if checkpoints[t] is None and V[idx] >= t:
                    # will be overwritten until crossing; do final below
                    pass
            # store state keyed by current V band
            for t in thresholds:
                if V[idx] >= t:
                    checkpoints[t] = comp_count
        # largest component at 0.8: recompute via DSU replay quickly
        # (approximate with final sizes is wrong; do a clean replay)
        def largest_at(t):
            d = DSU(n)
            act = V >= t
            for i in range(n):
                if not act[i]:
                    continue
                for j in adj[i]:
                    if act[j]:
                        d.union(i, j)
            roots = {}
            for i in range(n):
                if act[i]:
                    r = d.find(i)
                    roots[r] = roots.get(r, 0) + 1
            return (len(roots), max(roots.values()) if roots else 0)

        c08, l08 = largest_at(0.8)
        c00, l00 = largest_at(0.0)
        print(f"{fam:16s} {c08:8d} {l08:12d} {c00:9d} {l00:12d} {merges:7d} {peak:9d}")
    lib.lancius_verify_cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
