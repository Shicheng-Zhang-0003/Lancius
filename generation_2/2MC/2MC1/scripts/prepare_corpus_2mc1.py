#!/usr/bin/env python3
"""Prepare the pooled single-model creation corpus for 2MC1.

Concatenates the per-family I7 X rows (all 8 families, canonical I7
order) per split into generation_2/2MC/2MC1/corpus_pooled/ with a
train_create header (FEAT 65, OUT 65).  No subsampling: the pooled
train split is the full I7 train rows (212,644).  Family identity is
already carried by coord 58 in every I7 row, so one unified creation
model can condition on family.  The trainer shuffles per epoch.

Labels (L/S/A/T side files) are not needed by train_create --inpaint
(it recreates X from masked X); they stay in the I7 source corpus for
evaluation scripts.
"""

from __future__ import annotations

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
SRC = os.path.join(REPO, "generation_1", "I7", "corpus")
DST = os.path.join(HERE, "..", "corpus_pooled")
FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
            "probability", "combinatorics", "geometry", "logic"]
SPLITS = ("train", "val", "test")


def main() -> int:
    os.makedirs(DST, exist_ok=True)
    counts = {}
    for split in SPLITS:
        parts = []
        for fam in FAMILIES:
            X = np.fromfile(os.path.join(SRC, fam, f"{split}.X.bin"),
                            dtype=np.float64)
            X = X.reshape(-1, 65)
            parts.append(X)
            print(f"{split}/{fam}: {len(X)} rows")
        pooled = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
        pooled.tofile(os.path.join(DST, f"{split}.X.bin"))
        counts[split] = len(pooled)
        print(f"{split}: pooled {len(pooled)} rows")
    with open(os.path.join(DST, "corpus.hdr"), "w") as fh:
        fh.write(f"FEAT 65\nOUT 65\nNTRAIN {counts['train']}\n"
                 f"NVAL {counts['val']}\nNTEST {counts['test']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
