#!/usr/bin/env python3
"""Stress battery for a 2MC2 per-family predicate-creation model.

Contract checks for the chosen model/corpus export:
  - deterministic repeat and reload;
  - finite outputs and metrics under gaussian noise and input zeroing;
  - out-of-cover inputs stay finite;
  - content-permutation relative bacc drop >= 0.10 and context collapse;
  - created-label histogram stays below the 0.80 max-share floor and
    produces every class present in test;
  - content-zero sparse parity: true masked predicates with zeroed content
    reproduce the recorded label exactly;
  - exported graph matches the checkpoint forward (maxrel <= 1e-9),
    ignores scrambled masked raw coordinates, and stays finite/identical
    for NaN/Inf at masked raw coordinates (columns physically sliced).

Usage:
  python3 generation_2/2MC/2MC2/scripts/stress_creation_2mc2_pred.py \\
      --family algebra --ckpt .../best.bin \\
      --export .../create_2mc2_pooled_small.lancius \\
      [--corpus DIR] [--bce] [--thresholds t53,t57,t61]
Exit 0 iff all checks pass.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "generation_2", "2MC", "2MC1",
                                "scripts"))
from eval_creation_2mc1 import load_ckpt, metrics, oracle_labels  # noqa: E402
from eval_creation_2mc1_pred import (CONTENT, CONTEXT, PRED,  # noqa: E402
                                     create_pred)
from eval_creation_2mc2_pred import _sigmoid, find_corpus  # noqa: E402

LIB = os.path.join(REPO, "build", "lib", "liblancius.a")
HARNESS_C = r"""
#include <lancius.h>
#include <stdio.h>
#include <stdlib.h>
/* usage: harness model.lancius rows outdim in.bin nbatches out.bin */
int main(int argc, char** argv){
    if (argc != 7) return 2;
    size_t rows = strtoul(argv[2], NULL, 10);
    size_t outdim = strtoul(argv[3], NULL, 10);
    size_t nb = strtoul(argv[5], NULL, 10);
    FILE* fin = fopen(argv[4], "rb"); FILE* fout = fopen(argv[6], "wb");
    lancius_graph* g = lancius_graph_load(argv[1]);
    if (!g || !fin || !fout) { fprintf(stderr, "load/open fail\n"); return 2; }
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
            fprintf(stderr, "exec err %s\n",
                    lancius_error_string(lancius_get_error()));
            return 2;
        }
        lancius_node* out = NULL;
        for (uint32_t i = 0; i < g->node_count && !out; i++) {
            lancius_node* nd = g->nodes[i];
            if (!nd || !nd->runtime_data || nd->ndim != 2) continue;
            if (nd->op == LANCIUS_OP_INPUT || nd->op == LANCIUS_OP_CONST)
                continue;
            if (nd->shape[0] != rows || nd->shape[1] != outdim) continue;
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
        fwrite(out->runtime_data, 8, rows * outdim, fout);
    }
    fclose(fin); fclose(fout);
    return 0;
}
"""


class Battery:
    def __init__(self):
        self.checks = []

    def check(self, name, ok, detail=""):
        self.checks.append(bool(ok))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}"
              + (f"  ({detail})" if detail else ""))


def _prob(model, X, bce):
    p = create_pred(model, X)
    return _sigmoid(p) if bce else p


def _rows(X, prob, th):
    rows = X.copy()
    rows[:, PRED] = (prob >= np.asarray(th, dtype=np.float64)).astype(float)
    return rows


def _export_forward(export, X, rows=128, outdim=3):
    n = len(X)
    nb = (n + rows - 1) // rows
    pad = nb * rows - n
    Xp = np.concatenate([X, X[:pad]], axis=0) if pad else X.copy()
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "harness.c")
        exe = os.path.join(td, "harness")
        inp = os.path.join(td, "in.bin")
        outp = os.path.join(td, "out.bin")
        with open(src, "w") as fh:
            fh.write(HARNESS_C)
        cc = subprocess.run(
            ["gcc", "-O2", f"-I{os.path.join(REPO, 'include')}",
             "-o", exe, src, LIB, "-lm", "-fopenmp", "-lpthread"],
            capture_output=True, text=True)
        if cc.returncode != 0:
            raise RuntimeError(f"harness build failed: {cc.stderr[:300]}")
        Xp.astype(np.float64).tofile(inp)
        rr = subprocess.run([exe, export, str(rows), str(outdim), inp,
                             str(nb), outp], capture_output=True, text=True)
        if rr.returncode != 0:
            raise RuntimeError(f"harness run failed: {rr.stderr[:300]}")
        out = np.fromfile(outp, dtype=np.float64).reshape(-1, outdim)[:n]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", required=True)
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--export", required=True)
    ap.add_argument("--bce", action="store_true")
    ap.add_argument("--thresholds", default=None)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()
    th = [0.5, 0.5, 0.5]
    if args.thresholds:
        th = [float(x) for x in args.thresholds.split(",")]
        if len(th) != 3:
            print("FAIL: --thresholds expects 3 comma-separated values")
            return 2
    corpus = find_corpus(args.family, args.corpus)
    if not os.path.exists(args.ckpt):
        print(f"FAIL: checkpoint missing: {args.ckpt}")
        return 1
    if not os.path.exists(args.export):
        print(f"FAIL: export missing: {args.export}")
        return 1
    if not os.path.exists(LIB):
        print(f"FAIL: {LIB} missing; run make build/bin/train_create")
        return 1

    b = Battery()
    model = load_ckpt(args.ckpt)
    X = np.fromfile(os.path.join(corpus, "test.X.bin"),
                    dtype=np.float64).reshape(-1, 65)
    Y = np.fromfile(os.path.join(corpus, "test.Y.bin"),
                    dtype=np.float64).reshape(-1, 3)
    L = np.fromfile(os.path.join(corpus, "test.L.bin"), dtype=np.int32)
    A = np.fromfile(os.path.join(corpus, "test.A.bin"), dtype=np.int32)
    cm = json.load(open(os.path.join(REPO, "generation_2", "2MC", "2MC1",
                                     "corpus_content", "meta.json")))
    algo_names = cm.get("algo_names")
    rng = np.random.default_rng(2026)

    prob = _prob(model, X, args.bce)
    rows = _rows(X, prob, th)
    P = oracle_labels(rows)
    agree, bacc, fv = metrics(L, rows)
    l1 = L == 1
    l1rec = float(np.mean(P[l1] == 1)) if l1.any() else None
    b.check("finite test predictions", bool(np.all(np.isfinite(prob))),
            f"n={len(X)} pred_mse={float(np.mean((prob - Y) ** 2)):.6f}")
    b.check("default metrics finite and bacc >= 0.90", bacc >= 0.90,
            f"agree={agree:.4f} bacc={bacc:.4f} false_valid={fv:.4f} "
            f"l1rec={l1rec}")

    # determinism
    sub = X[:512]
    Fa = _prob(model, sub, args.bce)
    Fb = _prob(model, sub, args.bce)
    Fc = _prob(load_ckpt(args.ckpt), sub, args.bce)
    b.check("determinism (repeat + reload)",
            np.array_equal(Fa, Fb) and np.array_equal(Fa, Fc),
            f"maxdiff={float(max(np.max(np.abs(Fa-Fb)), np.max(np.abs(Fa-Fc)))):.3g}")

    # controls
    def ctrl(Xi):
        ri = _rows(Xi, _prob(model, Xi, args.bce), th)
        return metrics(L, ri)

    Xp = X.copy()
    Xp[:, CONTENT] = X[rng.permutation(len(X))][:, CONTENT]
    ag_p, ba_p, fv_p = ctrl(Xp)
    Xz = X.copy(); Xz[:, CONTENT] = 0.0
    ag_z, ba_z, fv_z = ctrl(Xz)
    Xc = X.copy()
    Xc[:, CONTEXT] = X[rng.permutation(len(X))][:, CONTEXT]
    ag_c, ba_c, fv_c = ctrl(Xc)
    b.check("content-permutation relative bacc drop >= 0.10",
            bacc - ba_p >= 0.10,
            f"clean={bacc:.4f} permuted={ba_p:.4f} drop={bacc-ba_p:.4f} "
            f"zeroed={ba_z:.4f}")
    b.check("content-permuted at/below content-zeroed prior",
            ba_p <= ba_z + 0.02,
            f"permuted={ba_p:.4f} zeroed={ba_z:.4f}")
    b.check("context-permutation collapses bacc <= 0.65", ba_c <= 0.65,
            f"context_permuted={ba_c:.4f} false_valid={fv_c:.4f}")

    # robustness
    for sigma in (0.01, 0.1):
        Fn = _prob(model, X + rng.normal(0.0, sigma, X.shape), args.bce)
        ok = bool(np.all(np.isfinite(Fn)))
        rn = _rows(X, Fn, th)
        agn, ban, fvn = metrics(L, rn)
        b.check(f"gaussian noise sigma={sigma} finite", ok,
                f"bacc={ban:.4f} false_valid={fvn:.4f}")
    for frac in (0.10, 0.50):
        Xq = X.copy()
        Xq[rng.random(Xq.shape) < frac] = 0.0
        Fq = _prob(model, Xq, args.bce)
        b.check(f"random zeroing {int(frac*100)}% finite",
                bool(np.all(np.isfinite(Fq))),
                f"bacc={metrics(L, _rows(Xq, Fq, th))[1]:.4f}")

    # OOD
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
        Fo = _prob(model, Xo, args.bce)
        b.check(f"OOD {name} finite", bool(np.all(np.isfinite(Fo))),
                f"range=[{Fo.min():.3g},{Fo.max():.3g}]")

    # label distribution
    hist_t = np.bincount(L, minlength=5)
    hist_p = np.bincount(P, minlength=5)
    share = hist_p / max(1, len(P))
    present = [c for c in range(5) if hist_t[c] > 0]
    b.check("label distribution (max share < 0.80, present classes produced)",
            float(share.max()) < 0.80
            and all(hist_p[c] > 0 for c in present),
            f"true={hist_t.tolist()} created={hist_p.tolist()}")

    # sparse parity
    Xpar = X.copy()
    Xpar[:, PRED] = Y
    Xpar[:, CONTENT] = 0.0
    b.check("content-zero sparse parity (true predicates -> exact label)",
            bool(np.array_equal(oracle_labels(Xpar), L)),
            f"mismatches={int(np.sum(oracle_labels(Xpar) != L))}")

    # per-algo worst (report only; gate is checked against pooled family row)
    per_algo = []
    for a in sorted(set(int(x) for x in A)):
        m = A == a
        if int(m.sum()) < 100:
            continue
        ag, ba, _fv = metrics(L[m], rows[m])
        rec1 = (float(np.mean(oracle_labels(rows[m])[L[m] == 1] == 1))
                if np.any(L[m] == 1) else None)
        name = (algo_names[a] if algo_names and a < len(algo_names)
                else f"algo_{a}")
        per_algo.append({"algo": name, "n": int(m.sum()), "agree": ag,
                         "balanced_acc": ba, "label1_recall": rec1})
    per_algo.sort(key=lambda r: r["balanced_acc"])
    b.check("per-algo worst case (n>=100) bacc >= 0.90",
            all(r["balanced_acc"] >= 0.90 for r in per_algo),
            f"worst={per_algo[0] if per_algo else None}")

    # exported graph
    try:
        ref = create_pred(model, X[:512])
        if args.bce:
            ref_graph = _sigmoid(ref)
        else:
            ref_graph = ref
        out = _export_forward(args.export, sub)
        rel = np.abs(out - ref_graph) / (1.0 + np.abs(ref_graph))
        b.check("exported graph == checkpoint forward",
                bool(np.all(np.isfinite(out))) and float(rel.max()) <= 1e-9,
                f"maxrel={float(rel.max()):.3g}")
        Xin = sub.copy()
        Xin[:, PRED] = rng.choice([-1e6, -100.0, 0.0, 3.7, 1e6],
                                  size=(len(sub), len(PRED)))
        out2 = _export_forward(args.export, Xin)
        d = float(np.max(np.abs(out2 - out))) / (
            1.0 + float(np.max(np.abs(out))))
        b.check("exported masked-coordinate scrambling invariance d <= 1e-9",
                d <= 1e-9, f"maxreldiff={d:.3g}")
        Xbad = sub.copy()
        Xbad[:, PRED] = np.array([np.nan, np.inf, -np.inf])
        outb = _export_forward(args.export, Xbad)
        db = float(np.max(np.abs(outb - out))) / (
            1.0 + float(np.max(np.abs(out))))
        b.check("exported ignores NaN/Inf masked coordinates",
                bool(np.all(np.isfinite(outb))) and db <= 1e-9,
                f"maxreldiff={db:.3g}")
    except Exception as exc:  # noqa: BLE001
        b.check("exported graph", False, str(exc)[:300])

    n_ok = sum(b.checks)
    print(f"\nRESULT: {'PASS' if n_ok == len(b.checks) else 'FAIL'} "
          f"({n_ok}/{len(b.checks)} checks)")
    out = {
        "family": args.family,
        "corpus": os.path.abspath(corpus),
        "checkpoint": os.path.abspath(args.ckpt),
        "export": os.path.abspath(args.export),
        "bce": bool(args.bce), "thresholds": th,
        "checks_passed": n_ok, "checks_total": len(b.checks),
        "per_algo_worst": per_algo[:5],
    }
    if args.out_json:
        with open(args.out_json, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"wrote {args.out_json}")
    return 0 if n_ok == len(b.checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
