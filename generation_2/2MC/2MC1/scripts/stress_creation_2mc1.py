#!/usr/bin/env python3
"""Stress test for the 2MC1 creation-only 30.1M model.

Self-contained battery (exit 0 iff all checks pass):
  1. Full I7 test splits (all 13,287 rows): finite outputs, masked /
     full MSE, oracle agreement, balanced-acc, false-valid per family.
  2. Determinism: repeated forward identical; reloaded checkpoint
     identical on a subset.
  3. Mask invariance: scrambling masked coords (53/57/61) with large
     finite values changes nothing (exact).
  4. Permutation controls: context shuffle collapses balanced-acc
     (<=0.65 gate); coord-55 / coord-50 single shuffles reported;
     family-id (58) rotated to a wrong family reported.
  5. Robustness: gaussian noise (sigma 0.01/0.1) and random coord
     zeroing (10%/50%) on raw inputs — finite outputs, degradation
     reported.
  6. Out-of-cover inputs: zero / constant / random / extreme finite
     rows (incl. invalid family ids) — finite outputs, no NaN/Inf.
  7. Label distribution: created-label histogram vs true, per family
     and pooled (no collapse).
  8. Exported graph equivalence: models/create_2mc1.lancius executed
     via a small C harness, compared against the checkpoint forward
     (maxrel gate 1e-9); exported masked-coord invariance exact.

Usage: python3 generation_2/2MC/2MC1/scripts/stress_creation_2mc1.py
Requires build/lib/liblancius.a for check 8 (make build/bin/train_create).
"""

from __future__ import annotations

import os
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, HERE)
from eval_creation_2mc1 import (  # noqa: E402
    CONTEXT, FAMILIES, SRC, create, load_ckpt, metrics, oracle_labels,
)
from eval_creation_2mc1 import MASK

CKPT = os.path.join(REPO, "generation_2", "2MC", "2MC1",
                    "training_create_pooled", "best.bin")
EXPORT = os.path.join(REPO, "generation_2", "2MC", "2MC1", "models",
                      "create_2mc1.lancius")
LIB = os.path.join(REPO, "build", "lib", "liblancius.a")

CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def load_test(fam):
    X = np.fromfile(os.path.join(SRC, fam, "test.X.bin"),
                    dtype=np.float64).reshape(-1, 65)
    L = np.fromfile(os.path.join(SRC, fam, "test.L.bin"), dtype=np.int32)
    return X, L


HARNESS_C = r"""
#include <lancius.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
/* usage: harness model.lancius rows in.bin nbatches out.bin
 * in: nbatches*rows*65 float64 raw; out: same shape created rows. */
int main(int argc, char** argv){
    if (argc != 6) { fprintf(stderr, "usage\n"); return 2; }
    size_t rows = strtoul(argv[2], NULL, 10);
    FILE* fin = fopen(argv[3], "rb"); FILE* fout = fopen(argv[5], "wb");
    lancius_graph* g = lancius_graph_load(argv[1]);
    if (!g || !fin || !fout) { fprintf(stderr, "load/open fail\n"); return 2; }
    size_t nb = strtoul(argv[4], NULL, 10);
    lancius_node* Xn = NULL;
    for (uint32_t i = 0; i < g->node_count; i++) {
        lancius_node* nd = g->nodes[i];
        if (nd && nd->op == LANCIUS_OP_INPUT && nd->ndim == 2 &&
            nd->shape[0] == rows && nd->shape[1] == 65) { Xn = nd; break; }
    }
    if (!Xn) { fprintf(stderr, "no input node\n"); return 2; }
    double* buf = malloc(rows * 65 * sizeof(double));
    lancius_node_bind_external(Xn, buf);
    lancius_schedule* sch = lancius_ir_schedule(g);
    lancius_arena* ar = lancius_arena_create(512u * 1024u * 1024u);
    if (!sch || !ar) { fprintf(stderr, "schedule fail\n"); return 2; }
    for (size_t b = 0; b < nb; b++) {
        if (fread(buf, 8, rows * 65, fin) != rows * 65) return 2;
        lancius_arena_reset(ar);
        lancius_schedule_execute(sch, ar);
        if ((int)lancius_get_error() != 0) {
            fprintf(stderr, "exec err %s\n", lancius_error_string(lancius_get_error()));
            return 2;
        }
        lancius_node* out = NULL;
        for (uint32_t i = 0; i < g->node_count && !out; i++) {
            lancius_node* nd = g->nodes[i];
            if (!nd || !nd->runtime_data || nd->ndim != 2) continue;
            if (nd->op == LANCIUS_OP_INPUT || nd->op == LANCIUS_OP_CONST) continue;
            if (nd->shape[0] != rows || nd->shape[1] != 65) continue;
            int consumed = 0;
            for (uint32_t j = 0; j < g->node_count && !consumed; j++) {
                lancius_node* mm = g->nodes[j];
                if (!mm || !mm->inputs) continue;
                for (uint32_t c = 0; c < mm->input_count; c++)
                    if (mm->inputs[c] == nd) { consumed = 1; break; }
            }
            if (!consumed) out = nd;
        }
        if (!out) { fprintf(stderr, "no output node\n"); return 2; }
        fwrite(out->runtime_data, 8, rows * 65, fout);
    }
    fclose(fin); fclose(fout);
    return 0;
}
"""


def export_forward(X):
    """Run exported graph (rows=128 fixed) in batches of 128, padding
    the tail batch by repeating its first rows. Returns (out, maxrel
    vs checkpoint forward for the same rows)."""
    model = load_ckpt(CKPT)
    rows = 128
    n = len(X)
    nb = (n + rows - 1) // rows
    pad = nb * rows - n
    Xp = np.concatenate([X, X[:pad]], axis=0) if pad else X.copy()
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "harness.c")
        exe = os.path.join(td, "harness")
        inp = os.path.join(td, "in.bin"); outp = os.path.join(td, "out.bin")
        open(src, "w").write(HARNESS_C)
        cc = subprocess.run(["gcc", "-O2", f"-I{os.path.join(REPO, 'include')}",
                             "-o", exe, src, LIB, "-lm", "-fopenmp",
                             "-lpthread"], capture_output=True, text=True)
        if cc.returncode != 0:
            raise RuntimeError(f"harness build failed: {cc.stderr[:500]}")
        Xp.astype(np.float64).tofile(inp)
        rr = subprocess.run([exe, EXPORT, str(rows), inp, str(nb), outp],
                            capture_output=True, text=True)
        if rr.returncode != 0:
            raise RuntimeError(f"harness run failed: {rr.stderr[:500]}")
        out = np.fromfile(outp, dtype=np.float64).reshape(-1, 65)[:n]
    ref = create(model, X)
    rel = np.abs(out - ref) / (1.0 + np.abs(ref))
    return out, float(rel.max()), model


def main() -> int:
    t0 = time.time()
    if not os.path.exists(CKPT):
        print(f"FAIL: checkpoint missing: {CKPT}")
        return 1
    model = load_ckpt(CKPT)
    rng = np.random.default_rng(20261207)

    # ---- 1. full test splits ----
    print("\n== full I7 test (13,287 rows) ==")
    pooled_true, pooled_pred = [], []
    worst_bacc = 1.0
    fam_data = {}
    for fam in FAMILIES:
        X, L = load_test(fam)
        F = create(model, X)
        fam_data[fam] = (X, L, F)
        finite = bool(np.all(np.isfinite(F)))
        mm = float(np.mean((F[:, list(MASK)] - X[:, list(MASK)]) ** 2))
        fm = float(np.mean((F - X) ** 2))
        ag, ba, fv = metrics(L, F)
        pooled_true.append(L); pooled_pred.append(oracle_labels(F))
        worst_bacc = min(worst_bacc, ba)
        check(f"{fam}: finite+metrics", finite and fm < 0.01 and mm < 0.20
              and ag >= 0.75 and ba >= 0.80 and fv <= 0.20,
              f"maskMSE={mm:.4f} fullMSE={fm:.5f} agree={ag:.3f} "
              f"bacc={ba:.3f} fvalid={fv:.3f}")
    Pt = np.concatenate(pooled_true); Pp = np.concatenate(pooled_pred)
    # pooled metrics directly from label arrays
    tp = int(np.sum((Pt == 4) & (Pp == 4))); fn = int(np.sum((Pt == 4) & (Pp != 4)))
    fp = int(np.sum((Pt != 4) & (Pp == 4))); tn = int(np.sum((Pt != 4) & (Pp != 4)))
    ba_pool = 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp))
    check("pooled: balanced-acc", ba_pool >= 0.85,
          f"bacc={ba_pool:.3f} agree={float(np.mean(Pt == Pp)):.3f} "
          f"false-valid={fp / max(1, fp + tn):.3f}")

    # ---- 2. determinism ----
    X0, L0, F0 = fam_data["algebra"]
    sub = X0[:512]
    Fa = create(model, sub); Fb = create(model, sub)
    d1 = float(np.max(np.abs(Fa - Fb)))
    model2 = load_ckpt(CKPT)
    Fc = create(model2, sub)
    d2 = float(np.max(np.abs(Fa - Fc)))
    check("determinism (repeat + reload)", d1 == 0.0 and d2 == 0.0,
          f"maxdiff repeat={d1:.3g} reload={d2:.3g}")

    # ---- 3. mask invariance ----
    Xs = sub.copy()
    Xs[:, list(MASK)] = rng.choice([-1e6, -100.0, 0.0, 3.7, 1e6],
                                   size=(len(sub), 3))
    Fs = create(model, Xs)
    dm = float(np.max(np.abs(Fs - Fa)))
    check("masked-coord invariance (exact)", dm == 0.0, f"maxdiff={dm:.3g}")

    # ---- 4. permutation controls ----
    for label, coords in [("context-all", CONTEXT), ("coord55", (55,)),
                          ("coord50", (50,))]:
        bas = []
        for fam in FAMILIES:
            X, L, _F = fam_data[fam]
            Xp = X.copy()
            Xp[:, list(coords)] = X[rng.permutation(len(X))][:, list(coords)]
            bas.append(metrics(L, create(model, Xp))[1])
        gate = (max(bas) <= 0.65) if label == "context-all" else True
        check(f"permutation {label}", gate,
              "bacc per family: " + " ".join(f"{b:.2f}" for b in bas))
    # family-id rotated to wrong family
    bas = []
    for i, fam in enumerate(FAMILIES):
        X, L, _F = fam_data[fam]
        Xp = X.copy(); Xp[:, 58] = float((i + 1) % 8)
        bas.append(metrics(L, create(model, Xp))[1])
    check("family-id mismatch degrades (reported)", True,
          "bacc rotated-58: " + " ".join(f"{b:.2f}" for b in bas))

    # ---- 5. robustness ----
    for sigma in (0.01, 0.1):
        bas = []
        for fam in FAMILIES:
            X, L, _F = fam_data[fam]
            Xn = X + rng.normal(0.0, sigma, X.shape)
            bas.append(metrics(L, create(model, Xn))[1])
        check(f"gaussian noise sigma={sigma}", min(bas) >= 0.60,
              "bacc min=%.3f mean=%.3f" % (min(bas), statistics.mean(bas)))
    for frac in (0.10, 0.50):
        bas = []
        for fam in FAMILIES:
            X, L, _F = fam_data[fam]
            Xz = X.copy()
            m = rng.random(X.shape) < frac
            Xz[m] = 0.0
            bas.append(metrics(L, create(model, Xz))[1])
        check(f"random zeroing {int(frac*100)}%", True,
              "bacc min=%.3f mean=%.3f" % (min(bas), statistics.mean(bas)))

    # ---- 6. out-of-cover inputs ----
    ood = {
        "all-zero": np.zeros((256, 65)),
        "all-one": np.ones((256, 65)),
        "all-minus-one": -np.ones((256, 65)),
        "uniform[-5,5]": rng.uniform(-5, 5, (512, 65)),
        "normal*10": rng.normal(0, 10, (512, 65)),
        "sparse-extreme": np.where(rng.random((512, 65)) < 0.05,
                                   rng.uniform(-1e5, 1e5, (512, 65)), 0.0),
    }
    bad_fam = rng.normal(0, 1, (256, 65)); bad_fam[:, 58] = 99.0
    ood["bad-family-id-99"] = bad_fam
    for name, Xo in ood.items():
        Fo = create(model, Xo)
        check(f"OOD {name}", bool(np.all(np.isfinite(Fo))),
              f"out range [{Fo.min():.3g},{Fo.max():.3g}]")

    # ---- 7. label distribution ----
    hist_t = np.bincount(Pt, minlength=5) / len(Pt)
    hist_p = np.bincount(Pp, minlength=5) / len(Pp)
    check("label distribution (pooled, no collapse)",
          float(hist_p.max()) < 0.95 and np.all(hist_p > 0.005),
          "true=" + " ".join(f"{v:.2f}" for v in hist_t)
          + " created=" + " ".join(f"{v:.2f}" for v in hist_p))

    # ---- 8. exported graph ----
    if not (os.path.exists(EXPORT) and os.path.exists(LIB)):
        check("exported graph available", False,
              "run make build/bin/train_create first")
    else:
        try:
            out, maxrel, _m = export_forward(sub)
            finite = bool(np.all(np.isfinite(out)))
            check("exported graph == checkpoint forward", finite and maxrel <= 1e-9,
                  f"maxrel={maxrel:.3g}")
            # invariance through the exported graph: masked coords folded
            Xin = sub.copy(); Xin[:, list(MASK)] = 12345.0
            out2, maxrel2, _m2 = export_forward(Xin)
            d = float(np.max(np.abs(out2 - out))) / (1.0 + float(np.max(np.abs(out))))
            check("exported masked-coord invariance", d <= 1e-9,
                  f"maxreldiff={d:.3g}")
            tt = time.time()
            export_forward(sub)
            check("exported forward timing (512 rows)", True,
                  f"{time.time() - tt:.2f}s incl. harness build+load")
        except Exception as exc:  # noqa: BLE001
            check("exported graph forward", False, str(exc)[:200])

    n_ok = sum(CHECKS)
    print(f"\nRESULT: {'PASS' if n_ok == len(CHECKS) else 'FAIL'} "
          f"({n_ok}/{len(CHECKS)} checks)  elapsed={time.time() - t0:.1f}s")
    return 0 if n_ok == len(CHECKS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
