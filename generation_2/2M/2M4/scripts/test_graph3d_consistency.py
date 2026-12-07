#!/usr/bin/env python3
"""
2M4 graph3d consistency tests (audit regressions).

Previously graph3d_encode read raw thresholds (coord > 0.5) off Z-SCORED
vectors and summed coords 0-49 (which are always 0 in the sparse schema),
so y (family) was garbage and x was identically 0; decode emitted raw 0/1
predicates into a z-scored pipeline and stuffed the x bucket into coord 60
(the is-final-step flag).  These tests pin the corrected contract:

  * inputs are pinned z-scored vectors; coords are denormalized with the
    corpus MU/SD (the C tables must match corpus/mu_sd.txt);
  * y recovers the I7 family id from coord 58 for all 8 families;
  * z is the feature-implied level (I6 oracle, overall-row semantics);
  * decode -> oracle label == the coordinate's z, for every z;
  * encode(decode(coord)) round-trips y and z.

Requires generation_2/2M/2M4/plugin/graph3d.so (build via
scripts/train_1i8.sh build-plugin).  Corpus rows are checked if present.

Run:  python3 generation_2/2M/2M4/scripts/test_graph3d_consistency.py
"""

from __future__ import annotations

import ctypes
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M1"))
sys.path.insert(0, os.path.join(REPO, "tools", "prm"))

import feature_extractor as FE  # noqa: E402
import verifier5 as V  # noqa: E402

PLUGIN = os.path.join(REPO, "generation_2", "2M", "2M4", "plugin", "graph3d.so")
CORPUS = os.path.join(REPO, "generation_1", "I7", "corpus")
FAILURES: list[str] = []
CHECKS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    mark = "PASS" if cond else "FAIL"
    print(f"  [{mark}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


class Coord(ctypes.Structure):
    _fields_ = [("x", ctypes.c_int32), ("y", ctypes.c_int32),
                ("z", ctypes.c_int32)]


def main() -> int:
    if not os.path.exists(PLUGIN):
        print(f"SKIP: {PLUGIN} not built (run train_1i8.sh build-plugin)")
        return 0
    lib = ctypes.CDLL(PLUGIN)
    lib.graph3d_encode.argtypes = [ctypes.POINTER(ctypes.c_double),
                                   ctypes.c_size_t,
                                   ctypes.POINTER(Coord)]
    lib.graph3d_encode.restype = None
    lib.graph3d_decode.argtypes = [ctypes.POINTER(Coord),
                                   ctypes.POINTER(ctypes.c_double),
                                   ctypes.c_size_t]
    lib.graph3d_decode.restype = None

    def encode(vec_norm: np.ndarray) -> Coord:
        c = Coord()
        ptr = (ctypes.c_double * 65)(*vec_norm.tolist())
        lib.graph3d_encode(ptr, 65, ctypes.byref(c))
        return c

    def decode(x: int, y: int, z: int) -> np.ndarray:
        out = np.zeros(65, dtype=np.float64)
        ptr = (ctypes.c_double * 65)(*out.tolist())
        lib.graph3d_decode(ctypes.byref(Coord(x, y, z)), ptr, 65)
        return np.frombuffer(bytes(ptr), dtype=np.float64).copy()

    print("== C MU/SD tables match corpus/mu_sd.txt ==")
    src = open(os.path.join(REPO, "generation_2", "2M", "2M4", "plugin",
                            "graph3d.c")).read()
    for name, want in (("GRAPH3D_MU", FE.MU), ("GRAPH3D_SD", FE.SD)):
        m = re.search(name + r"\[65\] = \{([^}]*)\}", src)
        vals = [float(t) for t in re.findall(r"[-+0-9.eE]+", m.group(1))]
        check(f"{name} has 65 entries", len(vals) == 65, f"n={len(vals)}")
        check(f"{name} matches pinned normalization",
              len(vals) == 65 and np.allclose(vals, want, atol=1e-12),
              "" if len(vals) == 65 else "missing")

    print("== encode: family recovery for all 8 families (z-scored input) ==")
    for fam in FE.I7_FAMILIES:
        raw = np.zeros(65)
        raw[58] = FE.I7_FAM_ID[fam]
        raw[59] = 1.0
        raw[50] = 1.0
        raw[53] = 1.0
        raw[61] = 1.0
        c = encode(FE.normalize(raw))
        check(f"y({fam}) == {FE.I7_FAM_ID[fam]}",
              c.y == FE.I7_FAM_ID[fam], f"got y={c.y} x={c.x} z={c.z}")
    # x must actually vary with the predicate pattern (was identically 0).
    raw = np.zeros(65)
    raw[58] = 3
    raw[59] = 1.0
    raw[50] = 1.0
    raw[53] = 1.0
    raw[61] = 1.0
    c_all = encode(FE.normalize(raw))
    raw2 = np.zeros(65)
    raw2[58] = 3
    raw2[59] = 1.0
    raw2[61] = 1.0
    c_some = encode(FE.normalize(raw2))
    check("x varies with predicate pattern", c_all.x != c_some.x,
          f"x_all={c_all.x} x_some={c_some.x}")
    check("z(all-exact pattern) == 4 (+1)", c_all.z == 4, f"z={c_all.z}")

    print("== decode: oracle label == z for every level ==")
    for z in range(5):
        vec = decode(0, 3, z)
        raw_out = vec * FE.SD + FE.MU
        lab = V.i6_label_from_features([float(v) for v in raw_out])
        check(f"decode(z={z}) -> oracle class {z}", lab == z, f"got {lab}")
        check(f"decode(z={z}) coord60 raw == 0 (is-final flag)",
              abs(raw_out[60]) < 1e-9, f"{raw_out[60]:.4f}")

    print("== round-trip encode(decode(coord)) preserves y and z ==")
    for fam in FE.I7_FAMILIES:
        for z in (0, 2, 4):
            vec = decode(7, FE.I7_FAM_ID[fam], z)
            c = encode(vec)
            check(f"round-trip {fam} z={z}",
                  c.y == FE.I7_FAM_ID[fam] and c.z == z,
                  f"got y={c.y} z={c.z}")

    print("== corpus rows: y == I7 family id ==")
    for fam in FE.I7_FAMILIES:
        path = os.path.join(CORPUS, fam, "test.X.bin")
        if not os.path.exists(path):
            print(f"  [SKIP] {fam} corpus missing")
            continue
        X = np.fromfile(path, dtype=np.float64, count=65 * 25).reshape(-1, 65)
        Xn = np.clip((X - FE.MU) / FE.SD, -8, 8)
        ok = all(encode(Xn[i]).y == FE.I7_FAM_ID[fam] for i in range(len(Xn)))
        check(f"corpus y({fam})", ok)

    # --- traversal (multigrid/expander/heat phases) via 2M2 CPU ---
    # Uses the 2M5 plugin copy (multigrid traverse lives there; 2M4's
    # plugin keeps the classic neighbour crawl).
    cpu_bin = os.path.join(REPO, "generation_2", "2M", "2M2", "bin", "cpu")
    plugin5 = os.path.join(REPO, "generation_2", "2M", "2M5", "plugin", "graph3d.so")
    if os.path.exists(cpu_bin) and os.path.exists(plugin5):
        lib = ctypes.CDLL(plugin5)
        os.environ["LANCIUS_CPU_BIN"] = cpu_bin
        os.environ["LANCIUS_MODELS_DIR"] = os.path.join(
            REPO, "generation_2", "2M", "2M5", "models")
        lib.graph3d_traverse.argtypes = [
            ctypes.POINTER(Coord), ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t, ctypes.POINTER(Coord),
            ctypes.POINTER(ctypes.c_float), ctypes.c_int]
        lib.graph3d_traverse.restype = ctypes.c_double
        feat0 = np.zeros(65)
        fptr = (ctypes.c_double * 65)(*feat0.tolist())
        start = Coord(0, 3, 0)  # x=0, number_theory, z=plain-false
        best = Coord()
        bconf = ctypes.c_float(0.0)
        bv = lib.graph3d_traverse(ctypes.byref(start), fptr, 65,
                                  ctypes.byref(best), ctypes.byref(bconf), 10)
        check("traverse reaches +1 region from z=0",
              bv >= 0.99 and best.z == 4,
              f"best_v={bv:+.3f} at ({best.x},{best.y},{best.z})")
    else:
        print("  [SKIP] traverse (2M2 cpu binary missing)")

    print(f"\n{CHECKS - len(FAILURES)}/{CHECKS} checks passed")
    if FAILURES:
        print("FAILED:")
        for name in FAILURES:
            print(f"  - {name}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
