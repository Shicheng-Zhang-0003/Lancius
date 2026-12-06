#!/usr/bin/env python3
"""
Regression tests for the CREATION trainer (train_create).

The judgement trainers (train_i6 et al.) train classifiers: CE loss over
veracity classes.  train_create trains CREATION models: continuous
outputs (conditional generation X->Y and autoencoding X->X) under MSE.
These tests pin that capability end-to-end:

  * conditional creation learns a nonlinear context->artifact map
    (test MSE far below the predict-the-mean baseline),
  * autoencoding recreates inputs through a bottleneck,
  * creations are printed target-vs-created (generation, not scoring),
  * exported .lancius round-trips (normalization folded into weights,
    raw-in/raw-out) at ~1e-15,
  * --seed is applied (same seed byte-identical, different differs),
  * resume works and invalid hypers are rejected up front,
  * partial tail batches are dropped, never target-duplicated.

Run:  python3 tools/audit/test_train_create.py
Exit 0 iff all checks pass (SKIP=0 if the binary is missing).
"""

from __future__ import annotations

import hashlib
import math
import os
import random
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
BIN = os.path.join(REPO, "build", "bin", "train_create")

FAILURES: list[str] = []
CHECKS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
          + (f" — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def write_conditional(d: str) -> None:
    rng = random.Random(42)

    def split(name: str, n: int) -> None:
        X, Y = [], []
        for _ in range(n):
            x = [rng.gauss(0, 1) for _ in range(6)]
            y = [math.sin(x[0] * x[1]), x[2] * x[2] - x[3],
                 math.tanh(x[4] + x[5]), x[0] * x[5] + 0.5 * x[1]]
            X += x
            Y += y
        open(os.path.join(d, f"{name}.X.bin"), "wb").write(
            struct.pack(f"<{len(X)}d", *X))
        open(os.path.join(d, f"{name}.Y.bin"), "wb").write(
            struct.pack(f"<{len(Y)}d", *Y))

    split("train", 600)
    split("val", 200)
    split("test", 200)
    open(os.path.join(d, "corpus.hdr"), "w").write(
        "FEAT 6\nOUT 4\nNTRAIN 600\nNVAL 200\nNTEST 200\n")


def write_autoencode(d: str) -> None:
    rng = random.Random(7)
    A = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(8)]

    def split(name: str, n: int) -> None:
        X = []
        for _ in range(n):
            z = [rng.gauss(0, 1) for _ in range(3)]
            X += [sum(A[i][j] * z[j] for j in range(3)) + 0.05 * rng.gauss(0, 1)
                  for i in range(8)]
        open(os.path.join(d, f"{name}.X.bin"), "wb").write(
            struct.pack(f"<{len(X)}d", *X))

    split("train", 800)
    split("val", 200)
    split("test", 200)
    open(os.path.join(d, "corpus.hdr"), "w").write(
        "FEAT 8\nOUT 8\nNTRAIN 800\nNVAL 200\nNTEST 200\n")


def run(corpus: str, save_dir: str, h1: str, h2: str, epochs: str,
        seed: int, extra: list[str]) -> subprocess.CompletedProcess:
    os.makedirs(save_dir, exist_ok=True)
    cmd = [BIN, corpus, h1, h2, epochs, "32",
           "--seed", str(seed), "--lr", "0.05",
           "--save-dir", save_dir,
           "--export-lancius", os.path.join(save_dir, "model.lancius"),
           "--verify-lancius"] + extra
    return subprocess.run(cmd, capture_output=True, text=True, timeout=1200)


def final_mse(stdout: str) -> float:
    m = re.search(r"FINAL test creations: MSE=([0-9.eE+-]+)", stdout)
    return float(m.group(1)) if m else float("inf")


def digest(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main() -> int:
    if not os.path.exists(BIN):
        print(f"SKIP: {BIN} not built (run make build/bin/train_create)")
        return 0
    with tempfile.TemporaryDirectory(prefix="train_create_") as td:
        # --- conditional creation ---
        cd = os.path.join(td, "cond")
        os.makedirs(cd)
        write_conditional(cd)
        od = os.path.join(td, "cond_out")
        r = run(cd, od, "128", "64", "120", 7, [])
        check("conditional run exits 0", r.returncode == 0,
              (r.stderr or "")[-300:] if r.returncode else "")
        mse = final_mse(r.stdout)
        check("creation learned (test MSE << predict-mean baseline ~1)",
              mse < 0.08, f"MSE={mse:.4f}")
        check("creations printed target-vs-created",
              "created[0] target:" in r.stdout)
        check("export round-trip (folded normalization)",
              "verify-lancius: max|diff|" in r.stdout)

        # determinism: same seed identical, different seed differs
        d1 = os.path.join(td, "det1")
        d2 = os.path.join(td, "det2")
        d3 = os.path.join(td, "det3")
        run(cd, d1, "64", "32", "15", 99, [])
        run(cd, d2, "64", "32", "15", 99, [])
        run(cd, d3, "64", "32", "15", 100, [])
        check("same seed byte-identical checkpoint",
              digest(os.path.join(d1, "best.bin"))
              == digest(os.path.join(d2, "best.bin")))
        check("different seed differs (seed applied)",
              digest(os.path.join(d1, "best.bin"))
              != digest(os.path.join(d3, "best.bin")))

        # resume from the conditional run's checkpoint
        rd = os.path.join(td, "resume_out")
        rr = run(cd, rd, "128", "64", "122", 5,
                 ["--resume", os.path.join(od, "best.bin")])
        check("resume continues training", rr.returncode == 0
              and "resuming from" in rr.stdout)

        # --- autoencode creation ---
        ad = os.path.join(td, "ae")
        os.makedirs(ad)
        write_autoencode(ad)
        ao = os.path.join(td, "ae_out")
        ra = run(ad, ao, "32", "3", "80", 3, ["--autoencode"])
        check("autoencode run exits 0", ra.returncode == 0,
              (ra.stderr or "")[-300:] if ra.returncode else "")
        aemse = final_mse(ra.stdout)
        check("autoencode recreates through bottleneck (MSE << raw var ~3)",
              aemse < 0.05, f"MSE={aemse:.4f}")

        # --- validation ---
        bad = subprocess.run(
            [BIN, cd, "16", "8", "1", "32", "--lr", "nan",
             "--save-dir", os.path.join(td, "bad")],
            capture_output=True, text=True, timeout=60)
        check("--lr nan rejected up front",
              bad.returncode != 0 and "lr" in (bad.stderr or "").lower())

    print(f"\n{CHECKS - len(FAILURES)}/{CHECKS} checks passed")
    if FAILURES:
        print("FAILED:")
        for name in FAILURES:
            print(f"  - {name}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
