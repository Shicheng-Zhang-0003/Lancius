#!/usr/bin/env python3
"""
2M4 / 1I8: Graph3D-guided training for I7 verifier models.

What this script really does
----------------------------
It trains a standard 65 -> 4096 -> 2560 -> 5 Lancius verifier, but the
targets are produced with the 3D graph expansion layer active:

1. Encode each sample's 65-dim feature vector to a graph coordinate
   (x = problem bucket, y = family, z = verdict level) via graph3d.so.
2. Ask the in-process ALU ensemble for that sample's verdict (correct
   family routing, ~6 ms/call instead of ~2 s via the CPU subprocess).
3. Preserve the dataset label.  The graph verdict is only allowed to
   *soften* the label when the two agree within --graph-margin.  When the
   ALU disagrees strongly, the label wins.  This prevents the collapse
   that happened when the old script blended every label with a graph
   verdict of 0.0 (targets were halved and 7/8 models learned to answer 0).

The graph coordinate is recorded in the stats file and is used by the 2M4
runtime for navigation / memory, but the verifier learns from labels first.

Train-time ALU teacher
----------------------
Use generation_2/2M/2M1/models (the verified base I7 64-clone tree) as the
teacher.  Do NOT use generation_1/I7/models_verified: its graph3d models
are the corrupted outputs this script is meant to replace.

Usage:
    python3 generation_2/2M/2M4/scripts/graph3d_train.py \\
        --family algebra \\
        --corpus-dir generation_1/I7/corpus \\
        --models-dir generation_2/2M/2M1/models \\
        --graph3d-plugin generation_2/2M/2M4/plugin/graph3d.so \\
        --alu-plugin generation_2/2M/2M4/plugin/alu_verify_inprocess.so \\
        --output generation_1/I7/models_verified/algebra/alu_algebra_graph3d.lancius \\
        --n-samples 20000 --epochs 40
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
from typing import Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))

GRAPH3D_X_RES = 64
GRAPH3D_Y_RES = 8
GRAPH3D_Z_RES = 5
NLEV = 5

# Canonical I7 corpus order: this is the family id stored at feature
# coord 58, the 2M2 ISA order and the ALU-bridge routing index.  Do not
# reorder (it was previously -- incorrectly -- alphabetical here).
FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
            "probability", "combinatorics", "geometry", "logic"]
FAMILY_ID = {name: i for i, name in enumerate(FAMILIES)}

LEVEL_VALUES = [-1.0, -0.5, 0.0, 0.5, 1.0]


class Graph3dCoord(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_int32),
        ("y", ctypes.c_int32),
        ("z", ctypes.c_int32),
    ]


def load_plugin(plugin_path: str):
    """Load graph3d.so (coordinate encode/decode only)."""
    lib = ctypes.CDLL(plugin_path)
    lib.graph3d_encode.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
        ctypes.POINTER(Graph3dCoord),
    ]
    lib.graph3d_decode.argtypes = [
        ctypes.POINTER(Graph3dCoord),
        ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
    ]
    return lib


def load_alu_plugin(plugin_path: str, models_dir: str):
    """Load the in-process ALU bridge, sharing one graph per family.

    Training only needs a teacher verdict; loading 64 independent 86 MB
    graphs would cost ~5.5 GB per process for no benefit.  The 2M4
    combined runtime still loads all 64 independently.
    """
    lib = ctypes.CDLL(plugin_path)
    lib.lancius_verify_one.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float),
    ]
    lib.lancius_verify_one.restype = ctypes.c_int
    lib.lancius_verify_cleanup.argtypes = []
    lib.lancius_verify_cleanup.restype = None

    init_shared = getattr(lib, "lancius_verify_init_shared", None)
    if init_shared is not None:
        init_shared.argtypes = [ctypes.c_char_p]
        init_shared.restype = ctypes.c_int
        rc = init_shared(models_dir.encode("utf-8"))
    else:
        lib.lancius_verify_init.argtypes = [ctypes.c_char_p]
        lib.lancius_verify_init.restype = ctypes.c_int
        rc = lib.lancius_verify_init(models_dir.encode("utf-8"))

    if rc != 0:
        raise RuntimeError(f"ALU init failed with code {rc}")
    print(f"[2M4/1I8] ALU teacher initialized from {models_dir}")
    return lib


def encode_to_graph(lib, feat: np.ndarray) -> Graph3dCoord:
    coord = Graph3dCoord()
    feat_ptr = (ctypes.c_double * len(feat))(*feat.tolist())
    lib.graph3d_encode(feat_ptr, len(feat), ctypes.byref(coord))
    return coord


def alu_verdict(lib_alu, feat: np.ndarray, family: str) -> Optional[float]:
    """One ALU verdict (clone 1, correct family)."""
    fam_idx = FAMILY_ID[family]
    feat_ptr = (ctypes.c_double * len(feat))(*feat.tolist())
    verdict = ctypes.c_double(0.0)
    confidence = ctypes.c_float(0.0)
    rc = lib_alu.lancius_verify_one(
        fam_idx, 1, feat_ptr, len(feat),
        ctypes.byref(verdict), ctypes.byref(confidence),
    )
    if rc != 0:
        return None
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
    l_path = os.path.join(fam_dir, f"{split}.L.bin")
    s_path = os.path.join(fam_dir, f"{split}.S.bin")
    a_path = os.path.join(fam_dir, f"{split}.A.bin")

    file_size = os.path.getsize(x_path)
    n_total = file_size // (n_feat * 8)
    n_rows = n_total
    if n_samples:
        n_rows = min(n_total, n_samples)

    X_all = np.fromfile(x_path, dtype=np.float64).reshape(n_total, n_feat)
    if n_rows < n_total:
        # Ordered sampling would bias toward the first algorithms in the
        # corpus; take a reproducible random subset instead.
        rng = np.random.default_rng(20261127)
        idx = np.sort(rng.choice(n_total, n_rows, replace=False))
        X = X_all[idx]
        T = (np.fromfile(t_path, dtype=np.int32)[idx]
             if os.path.exists(t_path) else None)
        L = (np.fromfile(l_path, dtype=np.int32)[idx]
             if os.path.exists(l_path) else None)
        S = (np.fromfile(s_path, dtype=np.int32)[idx]
             if os.path.exists(s_path) else None)
        A = (np.fromfile(a_path, dtype=np.int32)[idx]
             if os.path.exists(a_path) else None)
    else:
        X = X_all
        T = np.fromfile(t_path, dtype=np.int32) if os.path.exists(t_path) else None
        L = np.fromfile(l_path, dtype=np.int32) if os.path.exists(l_path) else None
        S = np.fromfile(s_path, dtype=np.int32) if os.path.exists(s_path) else None
        A = np.fromfile(a_path, dtype=np.int32) if os.path.exists(a_path) else None

    # T is the overall-verdict label and is -1 on per-step rows; L is the
    # per-row label and is always valid.  Training must use L.
    if L is None:
        L = np.where(T >= 0, T, 0)

    return X, T, L, S, A, n_rows


def load_musd(path: str) -> tuple[np.ndarray, np.ndarray]:
    mu, sd = [], []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("MU "):
                mu.append(float(line[3:]))
            elif line.startswith("SD "):
                sd.append(float(line[3:]))
    if len(mu) < 65 or len(sd) < 65:
        raise RuntimeError(f"{path}: expected 65 MU/SD lines")
    mu_arr = np.asarray(mu[:65], dtype=np.float64)
    sd_arr = np.asarray(sd[:65], dtype=np.float64)
    sd_arr[~(sd_arr > 1e-12)] = 1.0
    return mu_arr, sd_arr


def normalize_rows(X: np.ndarray, mu: np.ndarray,
                   sd: np.ndarray) -> np.ndarray:
    """Same pinned z-score + clamp(8) used by train_i6 and feature_extractor."""
    return np.clip((X - mu) / sd, -8.0, 8.0)


def _batch_verdicts(plugin_path: str, models_dir: str, family: str,
                    Xn: np.ndarray) -> Optional[np.ndarray]:
    """All clone-1 verdicts via the C batch_verdicts tool (falls back
    to None -> per-row ctypes loop in the caller)."""
    import subprocess as _sp
    import tempfile as _tf

    binary = os.path.join(REPO, "build", "bin", "batch_verdicts")
    if not os.path.exists(binary):
        return None
    try:
        with _tf.TemporaryDirectory(prefix="bv_") as td:
            xin = os.path.join(td, "x.bin")
            vout = os.path.join(td, "v.bin")
            np.ascontiguousarray(Xn, dtype=np.float64).tofile(xin)
            r = _sp.run([binary, "--plugin", plugin_path, "--models", models_dir,
                         "--family", str(FAMILY_ID[family]),
                         "--in", xin, "--out", vout],
                        capture_output=True, text=True, timeout=3600)
            if r.returncode != 0:
                return None
            vs = np.fromfile(vout, dtype=np.float64)
            return vs if len(vs) == len(Xn) else None
    except Exception:  # noqa: BLE001
        return None


def graph3d_targets(lib, lib_alu, X: np.ndarray, labels: np.ndarray,
                    family: str, alpha: float = 0.85,
                    graph_margin: float = 0.5,
                    mu: Optional[np.ndarray] = None,
                    sd: Optional[np.ndarray] = None,
                    batch_plugin: Optional[str] = None,
                    batch_models: Optional[str] = None):
    """Create label-preserving graph3d targets.

    target = alpha * label + (1-alpha) * alu_verdict  when |alu-label| <= margin
    target = label                                   otherwise

    X is the raw corpus array.  The ALU teacher and the graph encoder are
    fed the pinned z-scored vector, because that is the space both the
    exported verifier and the runtime graph3d layer operate in.
    """
    if mu is None or sd is None:
        raise RuntimeError("graph3d_targets requires pinned MU/SD")
    Xn = normalize_rows(X, mu, sd)
    n = X.shape[0]
    # C batch verdicts when available (identical clone-1 bridge calls,
    # loop in C instead of Python); falls back to the per-row loop.
    batch_vs = None
    if batch_plugin and batch_models:
        batch_vs = _batch_verdicts(batch_plugin, batch_models, family, Xn)
    targets = np.zeros(n, dtype=np.float64)
    stats = []
    agree = 0
    used_blend = 0
    coord_family_mismatches = 0

    for i in range(n):
        feat = Xn[i]
        coord = encode_to_graph(lib, feat)
        label_v = LEVEL_VALUES[int(labels[i])]
        alu_v = float(batch_vs[i]) if batch_vs is not None else alu_verdict(lib_alu, feat, family)
        if alu_v is None:
            alu_v = label_v

        diff = abs(alu_v - label_v)
        if diff <= graph_margin:
            target = alpha * label_v + (1.0 - alpha) * alu_v
            used_blend += 1
        else:
            target = label_v
        if diff <= 0.25:
            agree += 1

        if coord.y != FAMILY_ID[family]:
            coord_family_mismatches += 1

        targets[i] = target
        stats.append({
            "idx": i,
            "label": label_v,
            "alu_verdict": alu_v,
            "abs_diff": diff,
            "blended_target": target,
            "coord": (coord.x, coord.y, coord.z),
        })

    return targets, stats, {
        "agree_rate": agree / n if n else 0.0,
        "blend_rate": used_blend / n if n else 0.0,
        # graph3d_encode must recover this family's I7 id from coord 58;
        # nonzero here means the encode/family-order contract regressed.
        "coord_family_mismatches": coord_family_mismatches,
    }


def target_to_class(target: float) -> int:
    return int(np.argmin([abs(target - v) for v in LEVEL_VALUES]))


def reset_checkpoint_step(src: str, dst: str) -> None:
    """Copy a train_i6 checkpoint for --resume.

    (Previously this patched step/best bytes at fixed offsets 44/52 so the
    fine-tune would not skip epochs.  train_i6 now provides --reset-step
    for exactly this, so the copy is verbatim -- no binary layout coupling.)
    """
    import shutil

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst)
    print(f"[2M4/1I8] resume checkpoint copied verbatim; "
          f"train_i6 --reset-step restarts counters")


def write_augmented_corpus(out_dir: str, family: str,
                           X: np.ndarray, targets: np.ndarray,
                           L_original: np.ndarray,
                           S: Optional[np.ndarray],
                           header: dict):
    """Write the corpus expected by train_i6.

    train.L is the graph3d target class.  test.L is the *original* per-row
    label (0..4), so the trainer's final metrics measure real accuracy
    instead of accuracy against the easier blended targets.  test.S is
    preserved so overall (S=0) and per-step (S>0) metrics stay separated.
    """
    os.makedirs(out_dir, exist_ok=True)

    n_rows = X.shape[0]
    n_feat = X.shape[1]
    n_train = int(0.8 * n_rows)
    n_test = n_rows - n_train

    X_train = X[:n_train]
    X_test = X[n_train:]

    T_target = np.array([target_to_class(t) for t in targets], dtype=np.int32)

    X_train.astype(np.float64).tofile(os.path.join(out_dir, "train.X.bin"))
    X_test.astype(np.float64).tofile(os.path.join(out_dir, "test.X.bin"))
    T_target[:n_train].tofile(os.path.join(out_dir, "train.L.bin"))
    L_original[n_train:].astype(np.int32).tofile(os.path.join(out_dir, "test.L.bin"))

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
        "train_labels": "graph3d_target",
        "test_labels": "original_L",
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)


def main():
    ap = argparse.ArgumentParser(
        description="2M4/1I8: Graph3D-guided I7 verifier training"
    )
    ap.add_argument("--family", required=True, choices=FAMILIES)
    ap.add_argument("--corpus-dir", required=True)
    ap.add_argument("--models-dir", required=True,
                    help="Teacher ALU tree (use generation_2/2M/2M1/models)")
    ap.add_argument("--graph3d-plugin", required=True)
    ap.add_argument("--alu-plugin", required=True)
    ap.add_argument("--cpu-bin", default=None,
                    help="Unused; kept for CLI compatibility")
    ap.add_argument("--output", required=True)
    ap.add_argument("--n-samples", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--blend-alpha", type=float, default=0.85,
                    help="Weight on the true label (default 0.85)")
    ap.add_argument("--graph-margin", type=float, default=0.5,
                    help="ALU may soften the label only within this distance")
    ap.add_argument("--h1", type=int, default=4096)
    ap.add_argument("--h2", type=int, default=2560)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=7.8125e-6,
                    help="Mean-CE LR (batch-invariant). 7.8125e-6 == the "
                         "historical 0.002 at batch 256 under the old "
                         "1/rows target scaling.")
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--eval-frac", type=float, default=0.2)
    ap.add_argument("--prepare-only", action="store_true",
                    help="Write the augmented corpus/stats, then exit")
    ap.add_argument("--resume-from", default=None,
                    help="Fine-tune from a train_i6 best.bin/last.bin checkpoint")
    ap.add_argument("--lr-min", type=float, default=0.01,
                    help="LR floor as a fraction of --lr (1.0 = constant LR)")
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--mu-sd", default=None,
                    help="Pinned I7 MU/SD file (default: <corpus-dir>/mu_sd.txt)")
    ap.add_argument("--save-dir", default=None,
                    help="Checkpoint dir (default: training/<family>/<output stem>)")
    args = ap.parse_args()

    print(f"[2M4/1I8] family={args.family} (id={FAMILY_ID[args.family]})")
    print(f"[2M4/1I8] Loading graph3d plugin: {args.graph3d_plugin}")
    lib = load_plugin(args.graph3d_plugin)

    print(f"[2M4/1I8] Loading ALU teacher: {args.models_dir}")
    lib_alu = load_alu_plugin(args.alu_plugin, args.models_dir)

    print(f"[2M4/1I8] Loading corpus for {args.family}")
    X, T, L, S, A, _ = load_corpus_split(
        args.corpus_dir, args.family, "train", args.n_samples
    )
    if L is None:
        raise SystemExit("corpus is missing train.L.bin")
    print(f"[2M4/1I8] Loaded {X.shape[0]} samples x {X.shape[1]} features")
    print(f"[2M4/1I8] Overall rows: {(S == 0).sum() if S is not None else 'n/a'}, "
          f"step rows: {(S > 0).sum() if S is not None else 'n/a'}")

    musd_path = args.mu_sd or os.path.join(args.corpus_dir, "mu_sd.txt")
    if not os.path.exists(musd_path):
        raise SystemExit(f"missing pinned MU/SD file: {musd_path}")
    mu, sd = load_musd(musd_path)
    print(f"[2M4/1I8] Pinned MU/SD: {musd_path}")

    print(f"[2M4/1I8] Creating graph3d targets "
          f"(alpha={args.blend_alpha}, margin={args.graph_margin})")
    t0 = time.time()
    targets, stats, extra = graph3d_targets(
        lib, lib_alu, X, L, args.family,
        alpha=args.blend_alpha, graph_margin=args.graph_margin,
        mu=mu, sd=sd,
        batch_plugin=args.alu_plugin, batch_models=args.models_dir,
    )
    t1 = time.time()
    print(f"[2M4/1I8] Target generation took {t1 - t0:.1f}s")

    label_mean = float(np.mean([s["label"] for s in stats]))
    alu_mean = float(np.mean([s["alu_verdict"] for s in stats]))
    target_mean = float(np.mean(targets))
    print(f"[2M4/1I8] Label mean verdict:   {label_mean:+.4f}")
    print(f"[2M4/1I8] ALU teacher mean:      {alu_mean:+.4f}")
    print(f"[2M4/1I8] Graph3D target mean:   {target_mean:+.4f}")
    print(f"[2M4/1I8] ALU/label agreement:   {extra['agree_rate']:.1%}")
    print(f"[2M4/1I8] Softened labels:       {extra['blend_rate']:.1%}")

    tmp_dir = tempfile.mkdtemp(prefix="1i8_corpus_")
    aug_dir = os.path.join(tmp_dir, args.family)
    write_augmented_corpus(
        aug_dir, args.family, X, targets, L, S,
        {"FEAT": X.shape[1], "NCLASS": 5, "ROWS": X.shape[0]},
    )
    print(f"[2M4/1I8] Augmented corpus: {aug_dir}")

    if args.prepare_only:
        lib_alu.lancius_verify_cleanup()
        print(f"[2M4/1I8] --prepare-only: stopping before training")
        print(f"AUG_DIR={aug_dir}")
        return

    trainer = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "..", "..", "..", "build", "bin", "train_i6",
    )
    if not os.path.exists(trainer):
        trainer = "build/bin/train_i6"

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    if args.save_dir:
        save_dir = args.save_dir
    else:
        stem = os.path.splitext(os.path.basename(args.output))[0]
        save_dir = os.path.join(HERE, "..", "training", args.family, stem)
    save_dir = os.path.abspath(save_dir)
    os.makedirs(save_dir, exist_ok=True)

    cmd = [
        "env", f"OMP_NUM_THREADS={args.threads}",
        trainer, aug_dir,
        str(args.h1), str(args.h2), str(args.epochs), str(args.batch),
        "--seed", str(args.seed),
        "--lr", str(args.lr), "--lr-min", str(args.lr_min),
        "--wd", "1e-4", "--mom", "0.9",
        "--clip", "5.0", "--warmup-frac", str(args.warmup_frac),
        "--eval-frac", str(args.eval_frac),
        "--overall-repeat", "2", "--pos-repeat", "1",
        "--hard-negative-frac", "0", "--hard-negative-start", "2",
        "--lancius-rows", "128",
        "--export-lancius", args.output,
        "--verify-lancius",
        "--mu-sd", musd_path,
        "--save-dir", save_dir,
    ]
    if args.resume_from:
        resume_path = os.path.join(
            tempfile.mkdtemp(prefix="1i8_resume_"), "init.bin"
        )
        reset_checkpoint_step(args.resume_from, resume_path)
        cmd.extend(["--resume", resume_path, "--reset-step"])

    print(f"[2M4/1I8] Training {args.h1} -> {args.h2} -> 5, "
          f"{args.epochs} epochs, batch {args.batch}")
    t2 = time.time()
    result = subprocess.run(
        cmd, cwd=os.path.dirname(os.path.abspath(__file__)) + "/../../../..",
        capture_output=True, text=True, timeout=7200,
    )
    t3 = time.time()

    if result.returncode != 0:
        print(f"[2M4/1I8] TRAINING FAILED (exit {result.returncode})")
        print((result.stdout or "")[-3000:])
        print((result.stderr or "")[-3000:])
        lib_alu.lancius_verify_cleanup()
        sys.exit(1)

    print(f"[2M4/1I8] Training complete in {t3 - t2:.1f}s")
    print((result.stdout or "")[-1200:])
    print(f"[2M4/1I8] Model exported: {args.output}")

    stats_path = args.output.replace(".lancius", "_graph3d_stats.json")
    with open(stats_path, "w") as fh:
        json.dump({
            "family": args.family,
            "family_id": FAMILY_ID[args.family],
            "n_samples": int(X.shape[0]),
            "blend_alpha": args.blend_alpha,
            "graph_margin": args.graph_margin,
            "epochs": args.epochs,
            "h1": args.h1,
            "h2": args.h2,
            "batch": args.batch,
            "lr": args.lr,
            "seed": args.seed,
            "label_mean_verdict": label_mean,
            "alu_mean_verdict": alu_mean,
            "target_mean_verdict": target_mean,
            "alu_label_agreement": extra["agree_rate"],
            "softened_fraction": extra["blend_rate"],
            "coord_family_mismatches": extra["coord_family_mismatches"],
            "target_generation_s": t1 - t0,
            "training_time_s": t3 - t2,
            "model_path": args.output,
        }, fh, indent=2)
    print(f"[2M4/1I8] Stats written: {stats_path}")

    lib_alu.lancius_verify_cleanup()


if __name__ == "__main__":
    main()
