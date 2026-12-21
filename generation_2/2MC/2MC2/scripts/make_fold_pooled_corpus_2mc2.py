#!/usr/bin/env python3
"""Build a pooled v2 corpus with one family fold reassigned (fair fold eval).

The pooled v2 corpus contains each small family's fold-0 partition, which
covers all of that family's rows.  For a fair leave-one-algorithm-out fold
evaluation of the pooled model we must train without the fold's test (and
validation) algorithm.  This script reassigns only the target family:

  test  = rows whose algorithm == fold test algorithm
  val   = rows whose algorithm == fold val algorithm
  train = the rest of the family's rows
  other families keep their pooled train/val/test rows unchanged

Usage:
  python3 generation_2/2MC/2MC2/scripts/make_fold_pooled_corpus_2mc2.py \
      --family probability \
      --fold generation_2/2MC/2MC2/corpus_v2_family_4_probability/folds/fold_1_172 \
      --out generation_2/2MC/2MC2/corpus_v2_pooled_fold_probability_1
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
POOLED = os.path.join(BASE, "corpus_v2_pooled")
FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
            "probability", "combinatorics", "geometry", "logic"]
SPLITS = ("train", "val", "test")
KINDS = ("X", "Y", "L", "A", "S")


def _load(d, name, kind):
    dt = np.int32 if kind in ("L", "A", "S") else np.float64
    return np.fromfile(os.path.join(d, f"{name}.{kind}.bin"), dtype=dt)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", required=True, choices=FAMILIES)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pooled", default=POOLED)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if os.path.isdir(args.out) and not args.force:
        raise SystemExit(f"{args.out} exists; pass --force")
    if os.path.isdir(args.out):
        shutil.rmtree(args.out)

    meta = json.load(open(os.path.join(REPO, "generation_2", "2MC", "2MC1",
                                      "corpus_content", "meta.json")))
    af = meta["algo_families"]
    fam_algos = {i for i, f in enumerate(af) if f == args.family}
    test_algo = int(np.unique(_load(args.fold, "test", "A"))[0])
    val_algos = {int(a) for a in np.unique(_load(args.fold, "val", "A"))}

    rows = {kind: np.concatenate([_load(args.pooled, s, kind)
                                  for s in SPLITS]) for kind in KINDS}
    orig = np.concatenate([np.full(len(_load(args.pooled, s, "A")), i)
                           for i, s in enumerate(SPLITS)])
    is_fam = np.array([int(a) in fam_algos for a in rows["A"]])
    is_test = rows["A"] == test_algo
    is_val = np.isin(rows["A"], list(val_algos))
    assigned = np.full(len(orig), -1)
    assigned[is_fam & is_test] = 2
    assigned[is_fam & is_val & ~is_test] = 1
    assigned[is_fam & ~is_test & ~is_val] = 0
    masks = {}
    for i, name in enumerate(SPLITS):
        masks[name] = np.where(assigned >= 0, assigned == i, orig == i)
    assert all(masks[k].sum() > 0 for k in SPLITS), \
        {k: int(v.sum()) for k, v in masks.items()}
    os.makedirs(args.out)
    width = {"X": 65, "Y": 3, "L": 1, "A": 1, "S": 1}
    for name, mask in masks.items():
        for kind in KINDS:
            m = np.repeat(mask, width[kind]) if width[kind] > 1 else mask
            rows[kind][m].tofile(os.path.join(args.out,
                                             f"{name}.{kind}.bin"))
    with open(os.path.join(args.out, "corpus.hdr"), "w") as fh:
        fh.write("FEAT 65\nOUT 3\n")
        for name in SPLITS:
            fh.write(f"N{name.upper()} {int(masks[name].sum())}\n")
    with open(os.path.join(args.out, "meta.json"), "w") as fh:
        json.dump({"family": args.family, "fold": os.path.abspath(args.fold),
                   "test_algo": test_algo,
                   "val_algos": sorted(val_algos),
                   "counts": {k: int(v.sum()) for k, v in masks.items()}},
                  fh, indent=1)
        fh.write("\n")
    print(f"{args.family} fold={os.path.basename(args.fold)} "
          f"train/val/test=" + "/".join(str(int(masks[k].sum()))
                                       for k in SPLITS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
