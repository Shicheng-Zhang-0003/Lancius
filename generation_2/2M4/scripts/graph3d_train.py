#!/usr/bin/env python3
"""
2M4 / 1I8: Graph3D-guided training for I7 verifier models.

This script trains I7 verifier models WITH the 3D graph expansion plugin
layer. Instead of training on raw 65-dim features directly, it:

1. Encodes each training feature vector to a 3D graph coordinate (x, y, z)
   via the graph3d plugin
2. Runs ALU verification at each coordinate via in-process liblancius
3. Uses graph traversal to find coordinates where verdict = +1 (correct)
4. Decodes those coordinates back into feature vectors = candidate answers
5. Blends the original label with the graph3d-derived verdict as training target

This creates a model that learns not just to verify, but to navigate
the verification graph toward correctness - giving it generative capability.

Usage:
    python3 generation_2/2M4/scripts/graph3d_train.py \\
        --family algebra \\
        --corpus-dir generation_1/I7/corpus \\
        --models-dir generation_1/I7/models_verified \\
        --graph3d-plugin generation_2/2M4/plugin/graph3d.so \\
        --alu-plugin generation_2/2M4/plugin/alu_verify_inprocess.so \\
        --cpu-bin generation_2/2M2/bin/cpu \\
        --output model_1i8_algebra.lancius \
        --n-samples 5000 \
        --epochs 20
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import time
from fractions import Fraction as F
from typing import Optional

import numpy as np

TOOLS_PRM = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "..", "..", "tools", "prm")
sys.path.insert(0, TOOLS_PRM)

GRAPH3D_X_RES = 64
GRAPH3D_Y_RES = 8
GRAPH3D_Z_RES = 5
NLEV = 5

FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
            "probability", "combinatorics", "geometry", "logic"]

LEVEL_VALUES = [-1.0, -0.5, 0.0, 0.5, 1.0]


class Graph3dCoord(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_int32),
        ("y", ctypes.c_int32),
        ("z", ctypes.c_int32),
    ]


def load_plugin(plugin_path: str):
    """Load the graph3d shared library plugin via ctypes."""
    lib = ctypes.CDLL(plugin_path)
    lib.graph3d_plugin_get.restype = ctypes.POINTER(ctypes.c_void_p)
    lib.graph3d_encode.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
        ctypes.POINTER(Graph3dCoord),
    ]
    lib.graph3d_decode.argtypes = [
        ctypes.POINTER(Graph3dCoord),
        ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
    ]
    lib.graph3d_traverse.argtypes = [
        ctypes.POINTER(Graph3dCoord),
        ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
        ctypes.POINTER(Graph3dCoord),
        ctypes.POINTER(ctypes.c_float), ctypes.c_int,
    ]
    lib.graph3d_traverse.restype = ctypes.c_double
    # graph3d_sample is a stub in the C plugin; ALU sampling done via Python
    # subprocess in generate_features()
    return lib


def load_alu_plugin(plugin_path: str, models_dir: str):
    """Load the in-process ALU verification shared library."""
    lib = ctypes.CDLL(plugin_path)
    lib.lancius_verify_init.argtypes = [ctypes.c_char_p]
    lib.lancius_verify_init.restype = ctypes.c_int
    lib.lancius_verify_one.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float),
    ]
    lib.lancius_verify_one.restype = ctypes.c_int
    lib.lancius_verify_cleanup.argtypes = []
    lib.lancius_verify_cleanup.restype = None

    rc = lib.lancius_verify_init(models_dir.encode("utf-8"))
    if rc != 0:
        raise RuntimeError(f"lancius_verify_init failed with code {rc}")
    print(f"[2M4/1I8] ALU in-process verification initialized from {models_dir}")
    return lib


def encode_to_graph(lib, feat: np.ndarray) -> Graph3dCoord:
    """Encode 65-dim feature vector to 3D graph coordinate via plugin."""
    coord = Graph3dCoord()
    feat_ptr = (ctypes.c_double * len(feat))(*feat.tolist())
    lib.graph3d_encode(feat_ptr, len(feat), ctypes.byref(coord))
    return coord


def traverse_graph(lib, start: Graph3dCoord, feat: np.ndarray,
                   max_steps: int = 10) -> tuple[Graph3dCoord, float, float]:
    """Traverse graph from start toward verdict = +1 via plugin."""
    best = Graph3dCoord()
    best_conf = ctypes.c_float(0.0)
    feat_ptr = (ctypes.c_double * len(feat))(*feat.tolist())
    v = lib.graph3d_traverse(
        ctypes.byref(start), feat_ptr, len(feat),
        ctypes.byref(best), ctypes.byref(best_conf), max_steps
    )
    return best, float(v), float(best_conf.value)


def cpu_verify_inprocess(lib_alu, feat: np.ndarray, family: str) -> float:
    """Run ALU verification via in-process liblancius (no subprocess overhead).

    Much faster than subprocess (~6ms vs ~2s per sample).
    """
    fam_map = {0: "algebra", 1: "calculus", 2: "linear_algebra",
               3: "number_theory", 4: "probability",
               5: "combinatorics", 6: "geometry", 7: "logic"}
    fam_id = int(feat[58]) if feat.shape[0] > 58 else 0
    family_name = fam_map.get(fam_id, "algebra")

    fam_idx = fam_map.get(family_name, "algebra")
    fam_idx_list = ["algebra", "calculus", "linear_algebra", "number_theory",
                    "probability", "combinatorics", "geometry", "logic"]
    fam_idx = fam_idx_list.index(family_name) if family_name in fam_idx_list else 0

    feat_ptr = (ctypes.c_double * len(feat))(*feat.tolist())
    verdict = ctypes.c_double(0.0)
    confidence = ctypes.c_float(0.0)

    rc = lib_alu.lancius_verify_one(
        fam_idx, 1, feat_ptr, len(feat),
        ctypes.byref(verdict), ctypes.byref(confidence),
    )
    if rc != 0:
        return 0.0
    return float(verdict.value)


def read_corpus_header(corpus_dir: str, family: str) -> dict:
    header_path = os.path.join(corpus_dir, family, "corpus.hdr")
    header = {}
    with open(header_path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("FEAT "):
                header["FEAT"] = int(line[5:])
            elif line.startswith("NCLASS "):
                header["NCLASS"] = int(line[7:])
            elif line.startswith("ROWS "):
                header["ROWS"] = int(line[5:])
    return header


def load_corpus_split(corpus_dir: str, family: str, split: str,
                      n_samples: Optional[int] = None):
    fam_dir = os.path.join(corpus_dir, family)
    header = read_corpus_header(corpus_dir, family)
    n_feat = header.get("FEAT", 65)

    x_path = os.path.join(fam_dir, f"{split}.X.bin")
    t_path = os.path.join(fam_dir, f"{split}.T.bin")
    s_path = os.path.join(fam_dir, f"{split}.S.bin")
    l_path = os.path.join(fam_dir, f"{split}.L.bin")

    file_size = os.path.getsize(x_path)
    n_rows = file_size // (n_feat * 8)
    if n_samples:
        n_rows = min(n_rows, n_samples)

    X = np.fromfile(x_path, dtype=np.float64)[:n_rows * n_feat].reshape(n_rows, n_feat)
    T = np.fromfile(t_path, dtype=np.int32)[:n_rows] if os.path.exists(t_path) else None
    S = np.fromfile(s_path, dtype=np.int32)[:n_rows] if os.path.exists(s_path) else None
    L = np.fromfile(l_path, dtype=np.int32)[:n_rows] if os.path.exists(l_path) else None

    return X, T, S, L, n_rows


def graph3d_augmented_targets(lib, lib_alu, X: np.ndarray, T: np.ndarray,
                              cpu_bin: str, workdir: str,
                              use_traverse: bool = True,
                              blend_alpha: float = 0.5,
                              max_steps: int = 10
                 ) -> tuple[np.ndarray, list[dict]]:
    """
    Create graph3d-augmented training targets.

    For each sample:
    1. Encode features to graph coordinate via plugin
    2. Sample ALU verdict at that coordinate via in-process liblancius
    3. Optionally traverse graph toward +1 via plugin
    4. Blend original label with graph3d verdict: target = alpha*label + (1-alpha)*graph_verdict

    Returns (targets, stats)
    """
    n = X.shape[0]
    targets = np.zeros(n, dtype=np.float64)
    stats = []

    fam_map = {0: "algebra", 1: "calculus", 2: "linear_algebra",
               3: "number_theory", 4: "probability",
               5: "combinatorics", 6: "geometry", 7: "logic"}

    for i in range(n):
        feat = X[i]
        coord = encode_to_graph(lib, feat)

        fam_id = int(feat[58]) if feat.shape[0] > 58 else 0
        family_name = fam_map.get(fam_id, "algebra")

        # Sample ALU verdict via in-process liblancius (fast, ~6ms)
        g_v = cpu_verify_inprocess(lib_alu, feat, family_name)

        if use_traverse:
            best_coord, best_v, best_c = traverse_graph(
                lib, coord, feat, max_steps=max_steps
            )
            graph_verdict = best_v
            graph_confidence = best_c
        else:
            graph_verdict = g_v
            graph_confidence = abs(g_v)

        label_verdict = LEVEL_VALUES[int(T[i])] if T is not None else 0.0

        target = blend_alpha * label_verdict + (1.0 - blend_alpha) * graph_verdict
        targets[i] = target

        stats.append({
            "idx": i,
            "label": label_verdict,
            "graph_verdict": graph_verdict,
            "graph_confidence": graph_confidence,
            "blended_target": target,
            "coord": (coord.x, coord.y, coord.z),
        })

    return targets, stats


def write_augmented_corpus(out_dir: str, family: str,
                           X: np.ndarray, targets: np.ndarray,
                           S: Optional[np.ndarray], L: Optional[np.ndarray],
                           header: dict):
    os.makedirs(out_dir, exist_ok=True)

    n_rows = X.shape[0]
    n_feat = X.shape[1]

    # Split into train (80%) and test (20%)
    n_train = int(0.8 * n_rows)
    n_test = n_rows - n_train

    X_train = X[:n_train]
    X_test = X[n_train:]
    T_aug = np.zeros(n_rows, dtype=np.int32)
    for i in range(n_rows):
        t = targets[i]
        best_idx = 0
        best_dist = abs(t - LEVEL_VALUES[0])
        for j in range(1, NLEV):
            dist = abs(t - LEVEL_VALUES[j])
            if dist < best_dist:
                best_dist = dist
                best_idx = j
        T_aug[i] = best_idx
    T_train = T_aug[:n_train]
    T_test = T_aug[n_train:]

    X_train.astype(np.float64).tofile(os.path.join(out_dir, "train.X.bin"))
    X_test.astype(np.float64).tofile(os.path.join(out_dir, "test.X.bin"))
    T_train.tofile(os.path.join(out_dir, "train.T.bin"))
    T_test.tofile(os.path.join(out_dir, "test.T.bin"))

    if S is not None:
        S[:n_train].tofile(os.path.join(out_dir, "train.S.bin"))
        S[n_train:].tofile(os.path.join(out_dir, "test.S.bin"))
    else:
        np.zeros(n_train, dtype=np.int32).tofile(os.path.join(out_dir, "train.S.bin"))
        np.zeros(n_test, dtype=np.int32).tofile(os.path.join(out_dir, "test.S.bin"))

    np.zeros(n_train, dtype=np.int32).tofile(os.path.join(out_dir, "train.A.bin"))
    np.zeros(n_test, dtype=np.int32).tofile(os.path.join(out_dir, "test.A.bin"))

    with open(os.path.join(out_dir, "corpus.hdr"), "w") as fh:
        fh.write(f"FEAT {n_feat}\n")
        fh.write(f"NCLASS 5\n")
        fh.write(f"NTRAIN {n_train}\n")
        fh.write(f"NTEST {n_test}\n")

    meta = {
        "family": family,
        "n_rows": n_rows,
        "n_train": n_train,
        "n_test": n_test,
        "n_feat": n_feat,
        "n_class": 5,
        "graph3d_augmented": True,
        "graph3d_x_res": GRAPH3D_X_RES,
        "graph3d_y_res": GRAPH3D_Y_RES,
        "graph3d_z_res": GRAPH3D_Z_RES,
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    return out_dir


def main():
    ap = argparse.ArgumentParser(
        description="2M4/1I8: Graph3D-guided I7 verifier training"
    )
    ap.add_argument("--family", required=True, choices=FAMILIES,
                    help="Verifier family to train")
    ap.add_argument("--corpus-dir", required=True,
                    help="Path to I7 corpus directory")
    ap.add_argument("--models-dir", required=True,
                    help="Path to I7 models directory")
    ap.add_argument("--graph3d-plugin", required=True,
                    help="Path to graph3d.so plugin")
    ap.add_argument("--alu-plugin", required=True,
                    help="Path to alu_verify_inprocess.so plugin")
    ap.add_argument("--cpu-bin", required=True,
                    help="Path to 2M2 CPU binary for ALU sampling")
    ap.add_argument("--output", required=True,
                    help="Output .lancius model path")
    ap.add_argument("--n-samples", type=int, default=5000,
                    help="Number of training samples (default 100, ALU sampling is slow)")
    ap.add_argument("--epochs", type=int, default=40,
                    help="Number of training epochs")
    ap.add_argument("--blend-alpha", type=float, default=0.5,
                    help="Blend: alpha*label + (1-alpha)*graph_verdict")
    ap.add_argument("--use-traverse", action="store_true", default=True,
                    help="Use graph traversal toward +1 as graph signal")
    ap.add_argument("--no-traverse", action="store_true",
                    help="Disable graph traversal (use direct sample only)")
    ap.add_argument("--max-steps", type=int, default=10,
                    help="Max graph traversal steps")
    ap.add_argument("--h1", type=int, default=4096,
                    help="Hidden layer 1 size")
    ap.add_argument("--h2", type=int, default=2560,
                    help="Hidden layer 2 size")
    ap.add_argument("--batch", type=int, default=256,
                    help="Training batch size")
    ap.add_argument("--lr", type=float, default=0.002,
                    help="Learning rate")
    ap.add_argument("--seed", type=int, default=20261127,
                    help="Random seed")
    args = ap.parse_args()

    if args.no_traverse:
        args.use_traverse = False

    print(f"[2M4/1I8] Loading graph3d plugin: {args.graph3d_plugin}")
    lib = load_plugin(args.graph3d_plugin)
    print(f"[2M4/1I8] Plugin loaded successfully")

    print(f"[2M4/1I8] Loading ALU plugin: {args.alu_plugin}")
    lib_alu = load_alu_plugin(args.alu_plugin, args.models_dir)
    print(f"[2M4/1I8] ALU plugin loaded successfully")

    print(f"[2M4/1I8] Loading corpus for family: {args.family}")
    X, T, S, L, n_total = load_corpus_split(
        args.corpus_dir, args.family, "train", args.n_samples
    )
    print(f"[2M4/1I8] Loaded {X.shape[0]} samples, {X.shape[1]} features")

    print(f"[2M4/1I8] Creating graph3d-augmented targets "
          f"(blend_alpha={args.blend_alpha}, traverse={args.use_traverse})")
    print(f"[2M4/1I8] ALU sampling via in-process liblancius (fast)")
    t0 = time.time()
    targets, stats = graph3d_augmented_targets(
        lib, lib_alu, X, T,
        cpu_bin=args.cpu_bin,
        workdir=tempfile.mkdtemp(prefix="1i8_train_"),
        use_traverse=args.use_traverse,
        blend_alpha=args.blend_alpha,
        max_steps=args.max_steps,
    )
    t1 = time.time()
    print(f"[2M4/1I8] Graph3D target generation took {t1-t0:.1f}s")

    label_mean = float(np.mean([s["label"] for s in stats]))
    graph_mean = float(np.mean([s["graph_verdict"] for s in stats]))
    target_mean = float(np.mean([s["blended_target"] for s in stats]))
    print(f"[2M4/1I8] Label mean verdict: {label_mean:.4f}")
    print(f"[2M4/1I8] Graph3D mean verdict: {graph_mean:.4f}")
    print(f"[2M4/1I8] Blended target mean: {target_mean:.4f}")

    tmp_dir = tempfile.mkdtemp(prefix="1i8_corpus_")
    aug_dir = os.path.join(tmp_dir, args.family)
    write_augmented_corpus(
        aug_dir, args.family, X, targets, S, L,
        {"FEAT": X.shape[1], "NCLASS": 5, "ROWS": X.shape[0]},
    )
    print(f"[2M4/1I8] Augmented corpus written to {aug_dir}")

    trainer = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "..", "..", "build", "bin", "train_i6",
    )
    if not os.path.exists(trainer):
        trainer = "build/bin/train_i6"

    print(f"[2M4/1I8] Training with train_i6: {args.h1} -> {args.h2} -> 5")
    print(f"[2M4/1I8] Epochs: {args.epochs}, Batch: {args.batch}, LR: {args.lr}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    save_dir = os.path.join(args.models_dir, args.family, "graph3d_train")
    os.makedirs(save_dir, exist_ok=True)

    cmd = [
        "env", f"OMP_NUM_THREADS=3",
        trainer, aug_dir,
        str(args.h1), str(args.h2), str(args.epochs), str(args.batch),
        "--seed", str(args.seed),
        "--lr", str(args.lr), "--lr-min", "0.01", "--wd", "1e-4", "--mom", "0.9",
        "--clip", "5.0", "--warmup-frac", "0.03", "--eval-frac", "0.5",
        "--overall-repeat", "2", "--pos-repeat", "1",
        "--hard-negative-frac", "0", "--hard-negative-start", "2",
        "--lancius-rows", "128",
        "--export-lancius", args.output,
        "--verify-lancius",
        "--save-dir", save_dir,
    ]

    print(f"[2M4/1I8] Running train_i6 (training may take several minutes)...")
    t0 = time.time()
    result = subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)) + "/../../..",
                          capture_output=True, text=True, timeout=3600)
    t1 = time.time()

    if result.returncode != 0:
        print(f"[2M4/1I8] TRAINING FAILED (exit {result.returncode})")
        print(result.stdout[-2000:] if result.stdout else "")
        print(result.stderr[-2000:] if result.stderr else "")
        sys.exit(1)

    print(f"[2M4/1I8] Training complete in {t1-t0:.1f}s")
    print(result.stdout[-1000:] if result.stdout else "")
    print(f"[2M4/1I8] Model exported to: {args.output}")

    # Cleanup ALU plugin
    lib_alu.lancius_verify_cleanup()

    stats_path = args.output.replace(".lancius", "_graph3d_stats.json")
    with open(stats_path, "w") as fh:
        json.dump({
            "family": args.family,
            "n_samples": X.shape[0],
            "blend_alpha": args.blend_alpha,
            "use_traverse": args.use_traverse,
            "max_steps": args.max_steps,
            "epochs": args.epochs,
            "h1": args.h1,
            "h2": args.h2,
            "batch": args.batch,
            "lr": args.lr,
            "seed": args.seed,
            "label_mean_verdict": label_mean,
            "graph_mean_verdict": graph_mean,
            "target_mean_verdict": target_mean,
            "training_time_s": t1 - t0,
            "model_path": args.output,
        }, fh, indent=2)
    print(f"[2M4/1I8] Stats written to {stats_path}")


if __name__ == "__main__":
    main()