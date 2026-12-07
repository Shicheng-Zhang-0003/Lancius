#!/usr/bin/env python3
"""Prepare per-family creation corpora for 2M5 from the I7 corpus.

Stride-subsamples X rows (train 12000, val/test 3000) into
generation_2/2M/2M5/corpus_create/<family>/ with a train_create hdr
(FEAT 65, OUT 65).  Deterministic; the trainer shuffles per epoch.
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
SRC = os.path.join(REPO, "generation_1", "I7", "corpus")
DST = os.path.join(HERE, "..", "corpus_create")
FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
            "probability", "combinatorics", "geometry", "logic"]
TARGETS = {"train": 12000, "val": 3000, "test": 3000}


def subsample(x: np.ndarray, target: int) -> np.ndarray:
    if len(x) <= target:
        return x
    stride = len(x) // target
    return x[::stride][:target]


def main() -> int:
    for fam in FAMILIES:
        out = os.path.join(DST, fam)
        os.makedirs(out, exist_ok=True)
        counts = {}
        for split, target in TARGETS.items():
            X = np.fromfile(os.path.join(SRC, fam, f"{split}.X.bin"),
                            dtype=np.float64)
            X = X.reshape(-1, 65)
            Xs = subsample(X, target)
            Xs.tofile(os.path.join(out, f"{split}.X.bin"))
            counts[split] = len(Xs)
        with open(os.path.join(out, "corpus.hdr"), "w") as fh:
            fh.write(f"FEAT 65\nOUT 65\nNTRAIN {counts['train']}\n"
                     f"NVAL {counts['val']}\nNTEST {counts['test']}\n")
        print(f"{fam}: train={counts['train']} val={counts['val']} "
              f"test={counts['test']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
