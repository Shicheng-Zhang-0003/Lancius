#!/usr/bin/env python3
"""
2M4 / 1I8 — evaluate a 64-ALU combined model tree on the I7 corpus.

Loads the in-process ALU bridge against a model directory, then measures how
well each family's 8-clone ensemble reproduces the corpus labels on held-out
rows.

Model directory layouts understood by the bridge:
    alu_<family>_clone<1..8>.lancius   (2M4 combined tree)
    <family>/alu_<family>_graph3d.lancius  (raw 1I8 output)
    alu_<family>_graph3d.lancius       (flat 1I8 output)
    alu_<family>.lancius               (base I7 / 2M3 tree)

Metrics per family:
    acc     fraction of rows whose rounded fluid verdict equals L
    mae     mean |verdict - level(L)|
    mean_v  mean predicted fluid verdict
    mean_l  mean true level
Split by overall rows (S == 0) and per-step rows (S > 0) when available.

Usage:
    python3 generation_2/2M/2M4/scripts/eval_2m4_all.py \\
        --models-dir generation_2/2M/2M4/models --n 200
    python3 generation_2/2M/2M4/scripts/eval_2m4_all.py \\
        --models-dir generation_1/I7/models_verified --families algebra logic
    python3 generation_2/2M/2M4/scripts/eval_2m4_all.py --full  # load all 64
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))

# Canonical I7 corpus order == bridge routing index == coord-58 family id.
FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
            "probability", "combinatorics", "geometry", "logic"]
FAMILY_ID = {name: i for i, name in enumerate(FAMILIES)}
LEVELS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float64)

ALU_PLUGIN = os.path.join(REPO, "generation_2", "2M", "2M4", "plugin",
                          "alu_verify_inprocess.so")
DEFAULT_CORPUS = os.path.join(REPO, "generation_1", "I7", "corpus")


class AluBridge:
    def __init__(self, models_dir: str, full: bool = False):
        self.lib = ctypes.CDLL(ALU_PLUGIN)
        lib = self.lib

        lib.lancius_verify_one.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float),
        ]
        lib.lancius_verify_one.restype = ctypes.c_int
        lib.lancius_verify_ensemble.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.lancius_verify_ensemble.restype = ctypes.c_int
        lib.lancius_verify_cleanup.argtypes = []
        lib.lancius_verify_cleanup.restype = None

        if full:
            init = lib.lancius_verify_init
            mode = "64 independent"
        else:
            init = getattr(lib, "lancius_verify_init_shared",
                           lib.lancius_verify_init)
            mode = "8 shared (one per family)"
        init.argtypes = [ctypes.c_char_p]
        init.restype = ctypes.c_int

        t0 = time.time()
        rc = init(models_dir.encode())
        self.load_s = time.time() - t0
        if rc != 0:
            raise SystemExit(
                f"ALU init failed ({rc}) for {models_dir}; "
                f"run scripts/prepare_models.sh"
            )
        self.mode = mode
        self.models_dir = models_dir
        self.full = full

    def verify(self, family: str, vec: np.ndarray) -> tuple[float, float, float]:
        arr = np.ascontiguousarray(vec, dtype=np.float64)
        ptr = (ctypes.c_double * len(arr))(*arr.tolist())
        med = ctypes.c_double(0.0)
        conf = ctypes.c_float(0.0)
        t0 = time.time()
        rc = self.lib.lancius_verify_ensemble(
            FAMILY_ID[family], ptr, len(arr),
            ctypes.byref(med), None, ctypes.byref(conf),
        )
        ms = (time.time() - t0) * 1000.0
        if rc != 0:
            raise RuntimeError(f"ensemble verify failed for {family}")
        return float(med.value), float(conf.value), ms

    def close(self) -> None:
        try:
            self.lib.lancius_verify_cleanup()
        except Exception:  # noqa: BLE001
            pass


def load_musd(corpus_dir: str) -> tuple[np.ndarray, np.ndarray]:
    path = os.path.join(corpus_dir, "mu_sd.txt")
    mu, sd = [], []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("MU "):
                mu.append(float(line[3:]))
            elif line.startswith("SD "):
                sd.append(float(line[3:]))
    if len(mu) < 65 or len(sd) < 65:
        raise SystemExit(f"{path}: expected 65 MU/SD lines")
    mu_arr = np.asarray(mu[:65], dtype=np.float64)
    sd_arr = np.asarray(sd[:65], dtype=np.float64)
    sd_arr[~(sd_arr > 1e-12)] = 1.0
    return mu_arr, sd_arr


def load_split(corpus_dir: str, family: str, split: str, n: int = 0,
               mu: np.ndarray | None = None,
               sd: np.ndarray | None = None
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fam_dir = os.path.join(corpus_dir, family)
    x_path = os.path.join(fam_dir, f"{split}.X.bin")
    l_path = os.path.join(fam_dir, f"{split}.L.bin")
    s_path = os.path.join(fam_dir, f"{split}.S.bin")

    feat = 65
    n_rows = os.path.getsize(x_path) // (feat * 8)
    if n:
        n_rows = min(n_rows, n)
    X = np.fromfile(x_path, dtype=np.float64,
                    count=n_rows * feat).reshape(n_rows, feat)
    # The exported verifiers expect the pinned z-scored feature space.
    if mu is not None and sd is not None:
        X = np.clip((X - mu) / sd, -8.0, 8.0)
    L = np.fromfile(l_path, dtype=np.int32, count=n_rows)
    S = (np.fromfile(s_path, dtype=np.int32, count=n_rows)
         if os.path.exists(s_path) else np.zeros(n_rows, dtype=np.int32))
    return X, L, S


def rounded_class(verdict: float) -> int:
    return int(np.clip(round((verdict + 1.0) * 2.0), 0, 4))


def metrics(preds: np.ndarray, labels: np.ndarray) -> dict:
    if len(labels) == 0:
        return {"n": 0}
    true_levels = LEVELS[labels]
    err = preds - true_levels
    classes = np.clip(np.round((preds + 1.0) * 2.0), 0, 4).astype(np.int64)
    return {
        "n": int(len(labels)),
        "acc": float(np.mean(classes == labels)),
        "mae": float(np.mean(np.abs(err))),
        "mse": float(np.mean(err * err)),
        "mean_v": float(np.mean(preds)),
        "mean_l": float(np.mean(true_levels)),
    }


def eval_family(bridge: AluBridge, corpus_dir: str, family: str,
                n: int, ms_samples: list[float],
                mu: np.ndarray, sd: np.ndarray) -> dict:
    X, L, S = load_split(corpus_dir, family, "test", n, mu, sd)
    preds = np.empty(len(L), dtype=np.float64)
    for i in range(len(L)):
        verdict, _, ms = bridge.verify(family, X[i])
        preds[i] = verdict
        ms_samples.append(ms)

    overall = S == 0
    step = ~overall
    return {
        "family": family,
        "family_id": FAMILY_ID[family],
        "all": metrics(preds, L),
        "overall": metrics(preds[overall], L[overall]),
        "step": metrics(preds[step], L[step]),
        "mean_verdict": float(np.mean(preds)),
        "mean_label_level": float(np.mean(LEVELS[L])),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate 2M4 ALU model tree")
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--corpus-dir", default=DEFAULT_CORPUS)
    ap.add_argument("--split", default="test", choices=["test", "val", "train"])
    ap.add_argument("--families", nargs="*", default=FAMILIES)
    ap.add_argument("--n", type=int, default=200,
                    help="rows per family (0 = all)")
    ap.add_argument("--full", action="store_true",
                    help="load all 64 models independently (slow, 5.5 GB)")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    unknown = [f for f in args.families if f not in FAMILY_ID]
    if unknown:
        print(f"unknown families: {unknown}", file=sys.stderr)
        return 2

    mu, sd = load_musd(args.corpus_dir)
    print(f"[eval] models: {args.models_dir}")
    bridge = AluBridge(args.models_dir, full=args.full)
    print(f"[eval] {bridge.mode}: ready in {bridge.load_s:.1f}s")

    ms_samples: list[float] = []
    results = []
    t0 = time.time()
    try:
        for family in args.families:
            r = eval_family(bridge, args.corpus_dir, family,
                            args.n, ms_samples, mu, sd)
            results.append(r)
            a, o, s = r["all"], r["overall"], r["step"]
            print(f"  {family:16s} id={r['family_id']} n={a['n']:5d} "
                  f"acc={a['acc']:.3f} MAE={a['mae']:.3f} "
                  f"mean_v={a['mean_v']:+.3f} mean_l={a['mean_l']:+.3f}")
            print(f"  {'':16s}      overall n={o['n']:4d} acc={o['acc']:.3f} "
                  f"MAE={o['mae']:.3f}  |  step n={s['n']:4d} "
                  f"acc={s['acc']:.3f} MAE={s['mae']:.3f}")
    finally:
        bridge.close()

    total = time.time() - t0
    if ms_samples:
        ms = np.asarray(ms_samples)
        print(f"[eval] {len(ms)} ensemble calls in {total:.1f}s "
              f"(mean {ms.mean():.1f} ms, p95 {np.percentile(ms, 95):.1f} ms)")

    if len(results) > 1:
        all_n = sum(r["all"]["n"] for r in results)
        if all_n:
            mean_acc = sum(r["all"]["acc"] * r["all"]["n"]
                           for r in results) / all_n
            mean_mae = sum(r["all"]["mae"] * r["all"]["n"]
                           for r in results) / all_n
            print(f"[eval] macro: n={all_n} acc={mean_acc:.3f} "
                  f"MAE={mean_mae:.3f}")

    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump({
                "models_dir": args.models_dir,
                "mode": bridge.mode,
                "split": args.split,
                "n_per_family": args.n,
                "load_seconds": bridge.load_s,
                "families": results,
                "latency_ms": {
                    "mean": float(np.mean(ms_samples)) if ms_samples else None,
                    "p95": float(np.percentile(ms_samples, 95))
                    if ms_samples else None,
                },
            }, fh, indent=2)
        print(f"[eval] wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
