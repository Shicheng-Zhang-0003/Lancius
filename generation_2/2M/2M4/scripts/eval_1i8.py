#!/usr/bin/env python3
"""
2M4 / 1I8: Evaluate I7 verifier models WITH the 3D graph expansion plugin layer.

Runs strict evaluation of each family expert with graph3d plugin integration:
- Loads trained .lancius models
- Encodes test features to 3D graph coordinates via the plugin
- Samples ALU verdicts at graph coordinates via in-process liblancius (no subprocess)
- Traverses graph toward verdict = +1 via the plugin
- Compares model predictions vs graph3d-sampled verdicts
- Reports per-family MAE/MSE with graph3d plugin active
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import tempfile
from typing import Optional

import numpy as np

TOOLS_PRM = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "..", "..", "..", "tools", "prm")
sys.path.insert(0, TOOLS_PRM)

GRAPH3D_X_RES = 64
GRAPH3D_Y_RES = 8
GRAPH3D_Z_RES = 5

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


def sample_graph_verdict(lib, Graph3dCoord, coord: Graph3dCoord,
                         feat: np.ndarray, lib_alu) -> tuple[float, float]:
    """Sample ALU verdict at a graph coordinate via in-process liblancius."""
    # coord.y is the denormalized I7 family id from graph3d_encode.  (The old
    # code used int(feat[58]) on a z-scored vector, yielding garbage ids.)
    fam_id = int(coord.y)

    feat_ptr = (ctypes.c_double * len(feat))(*feat.tolist())
    verdict = ctypes.c_double(0.0)
    confidence = ctypes.c_float(0.0)

    rc = lib_alu.lancius_verify_one(
        fam_id, 1, feat_ptr, len(feat),
        ctypes.byref(verdict), ctypes.byref(confidence),
    )
    if rc != 0:
        return 0.0, 0.0
    return float(verdict.value), float(confidence.value)


def traverse_graph(lib, Graph3dCoord, start: Graph3dCoord,
                   feat: np.ndarray, max_steps: int = 10
                   ) -> tuple[Graph3dCoord, float, float]:
    """Traverse graph from start toward verdict = +1 via plugin."""
    best = Graph3dCoord()
    best_conf = ctypes.c_float(0.0)
    feat_ptr = (ctypes.c_double * len(feat))(*feat.tolist())
    verdict = lib.graph3d_traverse(
        ctypes.byref(start), feat_ptr, len(feat),
        ctypes.byref(best), ctypes.byref(best_conf), max_steps
    )
    return best, float(verdict), float(best_conf.value)


def read_corpus_header(corpus_dir: str, family: str) -> dict:
    """Read a Lancius corpus.hdr file."""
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


def load_bin_matrix(path: str, rows: int, cols: int) -> np.ndarray:
    """Load a .bin matrix file."""
    data = np.fromfile(path, dtype=np.float64)
    return data[:rows * cols].reshape(rows, cols)


def load_bin_int(path: str, rows: int, dtype=np.int32) -> np.ndarray:
    """Load a .bin int vector file."""
    if not os.path.exists(path):
        return None
    return np.fromfile(path, dtype=dtype)[:rows]


def cpu_verify_model(feat: np.ndarray, family_name: str,
                     cpu_bin: str, workdir: str) -> float:
    """Run ALU verification via 2M2 CPU subprocess (for model baseline)."""
    vec_path = os.path.join(workdir, "vector.bin")
    asm_path = os.path.join(workdir, "verify.asm")

    with open(vec_path, "wb") as fh:
        for _ in range(128):
            feat.astype(np.float64).tofile(fh)

    with open(asm_path, "w") as fh:
        fh.write(f"LOAD R0, 0x100\nVERIFYALL R0, {family_name}\nHALT\n")

    try:
        result = subprocess.run(
            [cpu_bin, "--asm-file", asm_path, "--feature-file", vec_path,
             "--max-cycles", "10"],
            capture_output=True, text=True, timeout=60,
        )
        output = result.stdout + result.stderr
        for line in output.splitlines():
            if "VERIFYALL" in line and "verdict=" in line:
                idx = line.index("verdict=") + 8
                v = float(line[idx:].split()[0])
                if v > 1.0:
                    v = 1.0
                if v < -1.0:
                    v = -1.0
                return v
    except Exception:
        pass
    return 0.0


def evaluate_family(lib, Graph3dCoord, lib_alu, family: str,
                    models_dir: str, corpus_dir: str,
                    cpu_bin: str, workdir: str,
                    n_runs: int = 100) -> dict:
    """Evaluate a single family with graph3d plugin active."""
    model_path = os.path.join(models_dir, f"alu_{family}_graph3d.lancius")
    if not os.path.exists(model_path):
        model_path = os.path.join(models_dir, f"alu_{family}.lancius")

    fam_corpus = os.path.join(corpus_dir, family)
    test_X = os.path.join(fam_corpus, "test.X.bin")
    test_T = os.path.join(fam_corpus, "test.T.bin")
    test_S = os.path.join(fam_corpus, "test.S.bin")
    test_L = os.path.join(fam_corpus, "test.L.bin")

    header = read_corpus_header(corpus_dir, family)
    n_rows = header.get("ROWS", 0)
    n_feat = header.get("FEAT", 65)

    if n_rows == 0:
        file_size = os.path.getsize(test_X)
        n_rows = file_size // (n_feat * 8)

    n_eval = min(n_runs, n_rows)

    X = load_bin_matrix(test_X, n_rows, n_feat)[:n_eval]
    T = load_bin_int(test_T, n_rows)[:n_eval] if os.path.exists(test_T) else None

    # Get model verdicts via CPU subprocess (baseline)
    print(f"  Running model verification on {n_eval} samples ...", flush=True)
    model_verdicts = []
    for i in range(n_eval):
        feat = X[i]
        fam_id = int(feat[58]) if feat.shape[0] > 58 else 0
        fam_map = {0: "algebra", 1: "calculus", 2: "linear_algebra",
                   3: "number_theory", 4: "probability",
                   5: "combinatorics", 6: "geometry", 7: "logic"}
        family_name = fam_map.get(fam_id, "algebra")
        v = cpu_verify_model(feat, family_name, cpu_bin, workdir)
        model_verdicts.append(v)

    model_verdicts = np.array(model_verdicts)

    # Encode features to graph coordinates and sample ALU verdicts
    graph_verdicts = []
    traverse_verdicts = []
    graph_confidences = []
    traverse_confidences = []

    print(f"  Running graph3d plugin on {n_eval} samples ...", flush=True)
    for i in range(n_eval):
        feat = X[i]

        # Encode to graph coordinate
        coord = encode_to_graph(lib, feat)

        # Sample ALU verdict at graph coordinate (via in-process liblancius)
        g_v, g_c = sample_graph_verdict(lib, Graph3dCoord, coord, feat, lib_alu)
        graph_verdicts.append(g_v)
        graph_confidences.append(abs(g_v))

        # Traverse graph toward +1
        best_coord, best_v, best_c = traverse_graph(
            lib, coord, feat, max_steps=10
        )
        traverse_verdicts.append(best_v)
        traverse_confidences.append(best_c)

    graph_verdicts = np.array(graph_verdicts)
    traverse_verdicts = np.array(traverse_verdicts)

    # True labels
    if T is not None:
        true_verdicts = np.array([LEVEL_VALUES[t] for t in T[:n_eval]])
    else:
        true_verdicts = np.zeros(n_eval)

    # Metrics
    model_mae = float(np.mean(np.abs(model_verdicts - true_verdicts)))
    model_mse = float(np.mean((model_verdicts - true_verdicts) ** 2))

    graph_mae = float(np.mean(np.abs(graph_verdicts - true_verdicts)))
    graph_mse = float(np.mean((graph_verdicts - true_verdicts) ** 2))

    traverse_mae = float(np.mean(np.abs(traverse_verdicts - true_verdicts)))
    traverse_mse = float(np.mean((traverse_verdicts - true_verdicts) ** 2))

    graph_improvement = model_mae - graph_mae
    traverse_improvement = model_mae - traverse_mae

    return {
        "family": family,
        "n_eval": n_eval,
        "model_verdict_mae": model_mae,
        "model_verdict_mse": model_mse,
        "graph3d_verdict_mae": graph_mae,
        "graph3d_verdict_mse": graph_mse,
        "traverse_verdict_mae": traverse_mae,
        "traverse_verdict_mse": traverse_mse,
        "graph3d_improvement_mae": graph_improvement,
        "traverse_improvement_mae": traverse_improvement,
        "avg_graph_confidence": float(np.mean(graph_confidences)),
        "avg_traverse_confidence": float(np.mean(traverse_confidences)),
    }


def main():
    ap = argparse.ArgumentParser(
        description="2M4/1I8: Evaluate I7 models with graph3d plugin"
    )
    ap.add_argument("--models-dir", required=True,
                    help="Directory containing alu_*.lancius models")
    ap.add_argument("--corpus-dir", required=True,
                    help="Directory containing family corpus subdirectories")
    ap.add_argument("--graph3d-plugin", required=True,
                    help="Path to graph3d.so plugin")
    ap.add_argument("--alu-plugin", required=True,
                    help="Path to alu_verify_inprocess.so plugin")
    ap.add_argument("--cpu-bin", required=True,
                    help="Path to 2M2 CPU binary for model baseline verification")
    ap.add_argument("--n-runs", type=int, default=100,
                    help="Number of evaluation runs per family")
    ap.add_argument("--strict-targets", action="store_true",
                    help="Exit non-zero if any MAE >= 1e-3")
    ap.add_argument("--outdir", default=None,
                    help="Output directory for results JSON")
    args = ap.parse_args()

    lib, Graph3dCoord = load_plugin(args.graph3d_plugin)
    lib_alu = load_alu_plugin(args.alu_plugin, args.models_dir)

    results = []
    overall_pass = True

    with tempfile.TemporaryDirectory(prefix="1i8_eval_") as workdir:
        for family in FAMILIES:
            print(f"[2M4/1I8] Evaluating {family} with graph3d plugin ...",
                  flush=True)
            try:
                result = evaluate_family(
                    lib, Graph3dCoord, lib_alu, family,
                    args.models_dir, args.corpus_dir,
                    args.cpu_bin, workdir, args.n_runs,
                )
                results.append(result)

                print(f"  Model MAE: {result['model_verdict_mae']:.6f} "
                      f"MSE: {result['model_verdict_mse']:.6f}")
                print(f"  Graph3D MAE: {result['graph3d_verdict_mae']:.6f} "
                      f"MSE: {result['graph3d_verdict_mse']:.6f}")
                print(f"  Traverse MAE: {result['traverse_verdict_mae']:.6f} "
                      f"MSE: {result['traverse_verdict_mse']:.6f}")
                print(f"  Graph3D improvement: "
                      f"{result['graph3d_improvement_mae']:+.6f} MAE | "
                      f"Traverse improvement: "
                      f"{result['traverse_improvement_mae']:+.6f} MAE")

                if args.strict_targets and result["graph3d_verdict_mae"] >= 1e-3:
                    overall_pass = False
                    print(f"  FAIL: Graph3D MAE {result['graph3d_verdict_mae']:.6f} >= 1e-3")
                else:
                    print(f"  PASS")
            except Exception as exc:
                print(f"  ERROR evaluating {family}: {exc}")
                import traceback
                traceback.print_exc()
                overall_pass = False

    lib_alu.lancius_verify_cleanup()

    print("\n=== 2M4/1I8 Evaluation Summary ===")
    for r in results:
        status = "PASS" if (not args.strict_targets or
                            r["graph3d_verdict_mae"] < 1e-3) else "FAIL"
        print(f"  {r['family']:16s} model_MAE={r['model_verdict_mae']:.6f} "
              f"graph3d_MAE={r['graph3d_verdict_mae']:.6f} "
              f"traverse_MAE={r['traverse_verdict_mae']:.6f} "
              f"[{status}]")

    avg_graph_mae = float(np.mean([r["graph3d_verdict_mae"] for r in results]))
    avg_traverse_mae = float(np.mean([r["traverse_verdict_mae"] for r in results]))
    print(f"\nAverage Graph3D MAE: {avg_graph_mae:.6f}")
    print(f"Average Traverse MAE: {avg_traverse_mae:.6f}")

    if args.outdir:
        os.makedirs(args.outdir, exist_ok=True)
        out_path = os.path.join(args.outdir, "eval_1i8_results.json")
        with open(out_path, "w") as fh:
            json.dump({
                "results": results,
                "avg_graph3d_mae": avg_graph_mae,
                "avg_traverse_mae": avg_traverse_mae,
                "n_families": len(results),
            }, fh, indent=2)
        print(f"\nResults written to {out_path}")

    return 0 if overall_pass else 3


if __name__ == "__main__":
    sys.exit(main())