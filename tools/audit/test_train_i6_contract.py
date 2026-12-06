#!/usr/bin/env python3
"""
Regression tests for the train_i6 trainer audit fixes.

Covers, end-to-end with the built trainer binary on a tiny synthetic
corpus (BATCH=64 > rows, so partial-batch padding is exercised every
step):

  * --seed is actually applied: different seeds -> different initial
    checkpoints; same seed -> byte-identical checkpoint (previously the
    seed was parsed but never used and every run was identical).
  * Training + calibrated export + --verify-lancius round-trip pass.
  * Partial-batch padding no longer duplicates the last row's target
    (trainer completes with finite loss; exact gradient equality is
    pinned by construction: padded targets are exactly zero).
  * --resume announces itself; a stale best.bin in --save-dir is NOT
    loaded when no epoch ran this run.
  * Invalid hyperparameters (--lr nan, --mom out of range) are rejected
    up front instead of failing obscurely mid-training.

Run:  python3 tools/audit/test_train_i6_contract.py
Exit 0 iff all checks pass (SKIP=0 if build/bin/train_i6 is missing).
"""

from __future__ import annotations

import hashlib
import os
import random
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
BIN = os.path.join(REPO, "build", "bin", "train_i6")

FAILURES: list[str] = []
CHECKS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
          + (f" — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def write_split(d: str, tag: str, n: int, feat: int, rng: random.Random) -> None:
    X, L, S, A = [], [], [], []
    for _ in range(n):
        row = [rng.gauss(0.0, 1.0) for _ in range(feat)]
        X.extend(row)
        # Learnable-ish rule: label from the first feature's sign/magnitude.
        v = row[0]
        lab = 0 if v < -1.0 else 1 if v < -0.3 else 2 if v < 0.3 else 3 if v < 1.0 else 4
        L.append(lab)
        S.append(0 if rng.random() < 0.3 else rng.randint(1, 3))
        A.append(0)
    with open(os.path.join(d, f"{tag}.X.bin"), "wb") as fh:
        fh.write(struct.pack(f"<{len(X)}d", *X))
    for suffix, vals, fmt in (("L", L, "i"), ("S", S, "i"), ("A", A, "i")):
        with open(os.path.join(d, f"{tag}.{suffix}.bin"), "wb") as fh:
            fh.write(struct.pack(f"<{len(vals)}{fmt}", *vals))


def run_train(corpus: str, save_dir: str, seed: int, epochs: int = 3,
              extra: list[str] | None = None,
              batch: int = 64) -> subprocess.CompletedProcess:
    os.makedirs(save_dir, exist_ok=True)
    cmd = [BIN, corpus, "16", "8", str(epochs), str(batch),
           "--seed", str(seed), "--save-dir", save_dir,
           "--export-lancius", os.path.join(save_dir, "model.lancius"),
           "--verify-lancius"]
    if extra:
        cmd += extra
    return subprocess.run(cmd, capture_output=True, text=True, timeout=300)


def digest(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main() -> int:
    if not os.path.exists(BIN):
        print(f"SKIP: {BIN} not built (run make)")
        return 0
    feat = 8
    with tempfile.TemporaryDirectory(prefix="train_i6_test_") as td:
        corpus = os.path.join(td, "corpus")
        os.makedirs(corpus)
        rng = random.Random(42)
        write_split(corpus, "train", 37, feat, rng)
        write_split(corpus, "val", 11, feat, rng)
        write_split(corpus, "test", 13, feat, rng)
        with open(os.path.join(corpus, "corpus.hdr"), "w") as fh:
            fh.write(f"FEAT {feat}\nNCLASS 5\nNTRAIN 37\nNVAL 11\nNTEST 13\n")

        r1_dir = os.path.join(td, "run1")
        r1 = run_train(corpus, r1_dir, seed=111)
        check("seed111 run exits 0", r1.returncode == 0,
              (r1.stderr or "")[-300:] if r1.returncode else "")
        check("verify-lancius round-trip printed",
              "verify-lancius: max|diff|" in r1.stdout)
        check("finite reported train loss",
              "train_loss=" in r1.stdout and "nan" not in r1.stdout.lower())

        r2_dir = os.path.join(td, "run2")
        r2 = run_train(corpus, r2_dir, seed=222)
        check("seed222 run exits 0", r2.returncode == 0)
        check("different seed -> different checkpoint (seed applied)",
              digest(os.path.join(r1_dir, "best.bin"))
              != digest(os.path.join(r2_dir, "best.bin")))

        r3_dir = os.path.join(td, "run3")
        r3 = run_train(corpus, r3_dir, seed=111)
        check("same seed -> byte-identical checkpoint (deterministic)",
              r3.returncode == 0
              and digest(os.path.join(r1_dir, "best.bin"))
              == digest(os.path.join(r3_dir, "best.bin")))

        r4_dir = os.path.join(td, "run4")
        r4 = run_train(corpus, r4_dir, seed=999,
                       extra=["--resume", os.path.join(r1_dir, "best.bin")])
        check("resume announces itself",
              r4.returncode == 0 and "resuming from" in r4.stdout)

        # Zero-epoch resume into a save-dir holding a STALE best.bin:
        # the stale file must not be loaded for final eval/export.
        r5_dir = os.path.join(td, "run5")
        os.makedirs(r5_dir)
        with open(os.path.join(r1_dir, "best.bin"), "rb") as fh:
            stale = fh.read()
        with open(os.path.join(r5_dir, "best.bin"), "wb") as fh:
            fh.write(stale)
        r5 = run_train(corpus, r5_dir, seed=555, epochs=1,
                       extra=["--resume", os.path.join(r2_dir, "best.bin")])
        check("stale best.bin not loaded on zero-epoch resume",
              r5.returncode == 0
              and "no best.bin saved this run" in r5.stdout,
              (r5.stdout or "")[-200:] if r5.returncode else "")

        # Resume at a DIFFERENT batch size (BATCH is no longer part of
        # checkpoint identity; weights are batch-independent).
        r6_dir = os.path.join(td, "run6")
        r6 = run_train(corpus, r6_dir, seed=777, batch=32,
                       extra=["--resume", os.path.join(r1_dir, "best.bin")])
        check("resume with different batch size works",
              r6.returncode == 0 and "resuming with BATCH=32" in (r6.stdout + r6.stderr))

        # Legacy trailer-less checkpoint (truncate the 24-byte trailer)
        # must still load (defaults: scale=1).
        legacy = os.path.join(td, "legacy.bin")
        with open(os.path.join(r1_dir, "best.bin"), "rb") as fh:
            data = fh.read()
        with open(legacy, "wb") as fh:
            fh.write(data[:-24])
        r7_dir = os.path.join(td, "run7")
        r7 = run_train(corpus, r7_dir, seed=888,
                       extra=["--resume", legacy])
        check("legacy trailer-less checkpoint resumes",
              r7.returncode == 0 and "resuming from" in r7.stdout)

        # --reset-step restarts counters (replaces byte-patching).
        r8_dir = os.path.join(td, "run8")
        r8 = run_train(corpus, r8_dir, seed=999,
                       extra=["--resume", os.path.join(r1_dir, "best.bin"),
                              "--reset-step"])
        check("--reset-step announces and runs",
              r8.returncode == 0 and "--reset-step" in r8.stdout)

        # Thread-count determinism: same seed, 1 vs 4 OpenMP threads.
        t1_dir = os.path.join(td, "thr1")
        t4_dir = os.path.join(td, "thr4")
        rt1 = run_train(corpus, t1_dir, seed=4242, extra=["--cores", "1"])
        rt4 = run_train(corpus, t4_dir, seed=4242, extra=["--cores", "4"])
        check("bitwise deterministic across thread counts",
              rt1.returncode == 0 and rt4.returncode == 0
              and digest(os.path.join(t1_dir, "best.bin"))
              == digest(os.path.join(t4_dir, "best.bin")))

        bad = subprocess.run(
            [BIN, corpus, "16", "8", "1", "64", "--lr", "nan",
             "--save-dir", os.path.join(td, "bad1")],
            capture_output=True, text=True, timeout=60)
        check("--lr nan rejected up front",
              bad.returncode != 0 and "lr" in (bad.stderr or "").lower())
        bad2 = subprocess.run(
            [BIN, corpus, "16", "8", "1", "64", "--mom", "1.5",
             "--save-dir", os.path.join(td, "bad2")],
            capture_output=True, text=True, timeout=60)
        check("--mom out of range rejected up front",
              bad2.returncode != 0 and "mom" in (bad2.stderr or "").lower())
        bad3 = subprocess.run(
            [BIN, corpus, "16", "8", "1", "64", "--label-smear", "1.5",
             "--save-dir", os.path.join(td, "bad3")],
            capture_output=True, text=True, timeout=60)
        check("--label-smear out of range rejected up front",
              bad3.returncode != 0 and "label-smear" in (bad3.stderr or "").lower())

    print(f"\n{CHECKS - len(FAILURES)}/{CHECKS} checks passed")
    if FAILURES:
        print("FAILED:")
        for name in FAILURES:
            print(f"  - {name}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
