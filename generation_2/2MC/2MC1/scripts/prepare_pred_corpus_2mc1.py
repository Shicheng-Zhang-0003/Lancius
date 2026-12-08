#!/usr/bin/env python3
"""Derive the predicate-only training corpus (FEAT 65 -> OUT 3).

The full-vector inpaint objective spends only 3 of 65 outputs on the
answer-bearing predicates and makes every content coordinate a
copyable target, so content reconstruction dominates the gradient.
This corpus keeps the augmented content rows as INPUT but trains only
on the three hidden predicates the label rule needs:

    Y = [coord 53 final_exact, coord 57 any_wrong, coord 61 local_exact]

X is the content row with 53/57/61 zeroed (masked inputs), and Y its
true predicate values.  train_create conditional mode (no --inpaint)
then optimizes MSE on exactly the three coordinates that decide the
verifier label.

Also writes corpus_create_pred_sparse/ with the content block
(coords 0-49, 62-64) zeroed, the sparse-context ablation.

Usage: python3 generation_2/2MC/2MC1/scripts/prepare_pred_corpus_2mc1.py
"""

from __future__ import annotations

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "corpus_content")
DST = os.path.join(HERE, "..", "corpus_create_pred")
DST_SPARSE = os.path.join(HERE, "..", "corpus_create_pred_sparse")
PRED = (53, 57, 61)
CONTENT = list(range(0, 50)) + [51, 52, 54, 56, 62, 63, 64]
SPLITS = ("train", "val", "test")


def main() -> int:
    os.makedirs(DST, exist_ok=True)
    os.makedirs(DST_SPARSE, exist_ok=True)
    counts = {}
    for split in SPLITS:
        X = np.fromfile(os.path.join(SRC, f"{split}.X.bin"),
                        dtype=np.float64).reshape(-1, 65)
        Y = X[:, list(PRED)].copy()
        Xp = X.copy()
        Xp[:, list(PRED)] = 0.0
        Xs = Xp.copy()
        Xs[:, CONTENT] = 0.0
        Xp.tofile(os.path.join(DST, f"{split}.X.bin"))
        Y.tofile(os.path.join(DST, f"{split}.Y.bin"))
        Xs.tofile(os.path.join(DST_SPARSE, f"{split}.X.bin"))
        Y.tofile(os.path.join(DST_SPARSE, f"{split}.Y.bin"))
        counts[split] = len(X)
    for outdir in (DST, DST_SPARSE):
        with open(os.path.join(outdir, "corpus.hdr"), "w") as fh:
            fh.write("FEAT 65\nOUT 3\n")
            fh.write(f"NTRAIN {counts['train']}\nNVAL {counts['val']}\n"
                     f"NTEST {counts['test']}\n")
    print(f"predicate corpus: {counts} -> {DST} (+ sparse ablation)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
