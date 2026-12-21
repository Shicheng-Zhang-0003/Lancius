#!/usr/bin/env python3
"""2MC4 P1: parity checks for the 2MC creation bridge.

Loads both ctypes bridges on the same raw 65-dim inputs:

  old   generation_2/2M/2M8/plugin/create_bridge.so  (65 -> 65 inpainting,
        models from generation_2/2M/2M6/models)
  new   generation_2/2MC/2MC4/plugin/create_bridge_2mc.so  (pooled
        predicate model, 65 -> 3 written at 53/57/61)

Checks:
  - both bridges run and return finite output;
  - the new bridge leaves every non-masked coordinate bit-identical;
  - its created predicates equal the Python evaluator (load_ckpt +
    create_pred) on the same raw row within 1e-9;
  - determinism and family-argument invariance.

Usage:
  python3 generation_2/2MC/2MC4/scripts/check_create_bridge_2mc.py
"""

from __future__ import annotations

import ctypes
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2MC", "2MC1",
                                "scripts"))
from eval_creation_2mc1 import load_ckpt  # noqa: E402
from eval_creation_2mc1_pred import PRED, create_pred  # noqa: E402

OLD_SO = os.path.join(REPO, "generation_2", "2M", "2M8", "plugin",
                     "create_bridge.so")
NEW_SO = os.path.join(REPO, "generation_2", "2MC", "2MC4", "plugin",
                     "create_bridge_2mc.so")
OLD_MODELS = os.path.join(REPO, "generation_2", "2M", "2M6", "models")
NEW_MODELS = os.path.join(REPO, "generation_2", "2MC", "2MC4", "models")
CKPT = os.path.join(REPO, "generation_2", "2MC", "2MC2",
                    "training_create_2mc2_pooled_small", "best.bin")
CORPUS = os.path.join(REPO, "generation_2", "2MC", "2MC2",
                      "corpus_v2_family_0_algebra", "test.X.bin")


def load_so(path):
    lib = ctypes.CDLL(path)
    lib.lancius_create_init.argtypes = [ctypes.c_char_p]
    lib.lancius_create_init.restype = ctypes.c_int
    lib.lancius_create_run.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double)]
    lib.lancius_create_run.restype = ctypes.c_int
    lib.lancius_create_cleanup.argtypes = []
    lib.lancius_create_cleanup.restype = None
    return lib


def run(lib, family, row):
    inp = (ctypes.c_double * 65)(*row.tolist())
    out = (ctypes.c_double * 65)()
    rc = lib.lancius_create_run(family, inp, out)
    return rc, np.array([out[i] for i in range(65)], dtype=np.float64)


def main() -> int:
    checks = []

    def check(name, ok, detail=""):
        checks.append(bool(ok))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}"
              + (f"  ({detail})" if detail else ""))

    old = load_so(OLD_SO)
    new = load_so(NEW_SO)
    check("old bridge init", old.lancius_create_init(
        OLD_MODELS.encode()) == 0)
    check("2mc bridge init", new.lancius_create_init(
        NEW_MODELS.encode()) == 0)
    X = np.fromfile(CORPUS, dtype=np.float64).reshape(-1, 65)[:8]
    model = load_ckpt(CKPT)
    py = create_pred(model, X)
    for i, row in enumerate(X):
        rc_o, out_o = run(old, 0, row)
        rc_n, out_n = run(new, 0, row)
        check(f"row {i}: both bridges run", rc_o == 0 and rc_n == 0,
              f"old_rc={rc_o} new_rc={rc_n}")
        check(f"row {i}: old finite", bool(np.all(np.isfinite(out_o))))
        check(f"row {i}: new finite", bool(np.all(np.isfinite(out_n))))
        keep = [k for k in range(65) if k not in PRED]
        check(f"row {i}: new leaves non-masked coords identical",
              bool(np.array_equal(out_n[keep], row[keep])))
        check(f"row {i}: new predicates == Python evaluator",
              float(np.max(np.abs(out_n[PRED] - py[i]))) <= 1e-9,
              f"maxdiff={float(np.max(np.abs(out_n[PRED] - py[i]))):.3g}")
    _rc, a = run(new, 0, X[0])
    _rc, b = run(new, 0, X[0])
    check("determinism", bool(np.array_equal(a, b)))
    _rc, c = run(new, 5, X[0])
    check("family argument ignored (interface parity)",
          bool(np.array_equal(a, c)))
    old.lancius_create_cleanup()
    new.lancius_create_cleanup()
    n_ok = sum(checks)
    print(f"\nRESULT: {'PASS' if n_ok == len(checks) else 'FAIL'} "
          f"({n_ok}/{len(checks)} checks)")
    return 0 if n_ok == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
