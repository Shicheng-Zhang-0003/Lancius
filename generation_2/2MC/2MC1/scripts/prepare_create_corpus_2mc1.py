#!/usr/bin/env python3
"""Derive the train_create-format corpus from corpus_content/.

Copies {train,val,test}.X.bin into corpus_create_content/ with a
FEAT 65 / OUT 65 header (the unmasked augmented rows; train_create
--inpaint masks 53/57/61 itself during training).
"""

from __future__ import annotations

import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "corpus_content")
DST = os.path.join(HERE, "..", "corpus_create_content")


def main() -> int:
    os.makedirs(DST, exist_ok=True)
    counts = {}
    for split in ("train", "val", "test"):
        shutil.copy(os.path.join(SRC, f"{split}.X.bin"),
                    os.path.join(DST, f"{split}.X.bin"))
        counts[split] = os.path.getsize(
            os.path.join(SRC, f"{split}.X.bin")) // (65 * 8)
    with open(os.path.join(DST, "corpus.hdr"), "w") as fh:
        fh.write(f"FEAT 65\nOUT 65\nNTRAIN {counts['train']}\n"
                 f"NVAL {counts['val']}\nNTEST {counts['test']}\n")
    print(counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
