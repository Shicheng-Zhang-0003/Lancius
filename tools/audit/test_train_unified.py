#!/usr/bin/env python3
"""
Regression tests for the UNIFIED judgement+creation trainer.

One shared trunk, two heads trained simultaneously:
  judge head  (smeared ordinal CE)  -- scores the sparse verdict row
  create head (MSE reconstruction)  -- recreates the input artifact
plus an on-policy loop: created vectors are relabeled by the exact
sparse-label oracle (in C) and judge/oracle disagreements become
hard negatives for the next epoch.

Run:  python3 tools/audit/test_train_unified.py
Exit 0 iff all checks pass (SKIP=0 if binary missing).
"""

from __future__ import annotations

import hashlib
import os
import random
import re
import struct
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
BIN = os.path.join(REPO, "build", "bin", "train_unified")

FAILURES: list[str] = []
CHECKS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
          + (f" — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


PAT = {4: (1, 1, 0, 0, 1, 0, 1), 3: (1, 1, 0, 1, 1, 0, 1),
       2: (0, 0, 1, 0, 1, 0, 1), 1: (1, 0, 0, 1, 1, 0, 1),
       0: (0, 0, 0, 1, 1, 0, 1)}


def oracle_label(r):
    if r[55] >= 0.5:
        return 2
    if r[50] < 0.5:
        return 0
    if r[59] >= 0.5:
        if r[53] < 0.5:
            return 1
        return 3 if r[57] > 0.5 else 4
    if r[53] < 0.5:
        return 1 if (r[60] >= 0.5 and r[61] < 0.5) else 4
    return 3 if (r[57] > 0.5 and r[61] < 0.5) else 4


def write_corpus(d: str) -> None:
    rng = random.Random(11)
    feat = 65

    def split(name: str, n: int) -> None:
        X, L, S, A = [], [], [], []
        for _ in range(n):
            lab = rng.randint(0, 4)
            r = [0.0] * feat
            for coord, val in zip([50, 53, 55, 57, 59, 60, 61], PAT[lab]):
                r[coord] = float(val)
            r[58] = float(rng.randint(0, 7))
            r[0] = lab - 2.0 + rng.gauss(0, 0.3)
            r[1] = rng.gauss(0, 0.3)
            assert oracle_label(r) == lab
            X += r
            L.append(lab)
            S.append(0 if rng.random() < 0.4 else 1)
            A.append(rng.randint(0, 9))
        for suf, vals, fmt in [("X", X, "d"), ("L", L, "i"),
                               ("S", S, "i"), ("A", A, "i")]:
            open(os.path.join(d, f"{name}.{suf}.bin"), "wb").write(
                struct.pack(f"<{len(vals)}{fmt}", *vals))

    split("train", 800)
    split("val", 200)
    split("test", 200)
    open(os.path.join(d, "corpus.hdr"), "w").write(
        f"FEAT {feat}\nNCLASS 5\nNTRAIN 800\nNVAL 200\nNTEST 200\n")


def run(corpus: str, save_dir: str, seed: int, epochs: str = "25",
        extra: list[str] | None = None) -> subprocess.CompletedProcess:
    os.makedirs(save_dir, exist_ok=True)
    cmd = [BIN, corpus, "64", "32", epochs, "32",
           "--seed", str(seed), "--lr", "0.02",
           "--save-dir", save_dir,
           "--export-judge", os.path.join(save_dir, "judge.lancius"),
           "--export-create", os.path.join(save_dir, "create.lancius"),
           "--verify-lancius"]
    if extra:
        cmd += extra
    return subprocess.run(cmd, capture_output=True, text=True, timeout=1200)


def digest(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main() -> int:
    if not os.path.exists(BIN):
        print(f"SKIP: {BIN} not built (run make build/bin/train_unified)")
        return 0
    with tempfile.TemporaryDirectory(prefix="train_unified_") as td:
        cd = os.path.join(td, "corpus")
        os.makedirs(cd)
        write_corpus(cd)
        od = os.path.join(td, "out")
        r = run(cd, od, seed=5)
        check("unified run exits 0", r.returncode == 0,
              (r.stderr or "")[-300:] if r.returncode else "")
        m = re.search(r"FINAL test judge overall MAE=([0-9.eE+-]+) MSE=([0-9.eE+-]+) exact=([0-9.]+)", r.stdout)
        check("judge head learned (exact=1.0 on synthetic rule)",
              bool(m) and float(m.group(3)) == 1.0,
              m.group(0) if m else "no FINAL judge line")
        mc = re.search(r"FINAL test creations: MSE=([0-9.eE+-]+)", r.stdout)
        check("create head learned (MSE << raw variance)",
              bool(mc) and float(mc.group(1)) < 0.05,
              mc.group(0) if mc else "no FINAL creations line")
        check("on-policy loop ran (oracle relabeling)",
              "on-policy:" in r.stdout)
        check("creations printed", "created[0] target:" in r.stdout)
        check("judge export verified", "verify-judge:" in r.stdout)
        check("create export verified", "verify-create:" in r.stdout)

        # determinism
        d1 = os.path.join(td, "det1")
        d2 = os.path.join(td, "det2")
        run(cd, d1, seed=77, epochs="6")
        run(cd, d2, seed=77, epochs="6")
        check("same seed byte-identical checkpoint",
              digest(os.path.join(d1, "best.bin"))
              == digest(os.path.join(d2, "best.bin")))

        # resume
        rd = os.path.join(td, "resume_out")
        rr = run(cd, rd, seed=8, epochs="27",
                 extra=["--resume", os.path.join(od, "best.bin")])
        check("resume continues", rr.returncode == 0
              and "resuming from" in rr.stdout)

        # on-policy off: no on-policy lines
        off = os.path.join(td, "off_out")
        ro = run(cd, off, seed=5, epochs="3",
                 extra=["--onpolicy-frac", "0"])
        check("on-policy disabled at frac=0",
              ro.returncode == 0 and "on-policy:" not in ro.stdout)

    print(f"\n{CHECKS - len(FAILURES)}/{CHECKS} checks passed")
    if FAILURES:
        print("FAILED:")
        for name in FAILURES:
            print(f"  - {name}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
