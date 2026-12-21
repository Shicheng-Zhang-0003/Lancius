#!/usr/bin/env python3
"""2MC3 M2: build a labeled candidate corpus for a value head.

For each wild prompt, take the first N pure expanded-coefficient candidates
in complexity order (the same order the M1 grid floor uses), label each with
the exact checker, and write an MLP corpus:

  FEAT 10 = 4 prompt features (signed log t0, signed log p, log1p q,
            distinct) + 6 candidate coefficients
  OUT  1  = exact-checker acceptance (0/1)

Splits follow the wild task splits: train tasks -> train, val tasks -> val,
test_wild tasks -> test.  Labels come only from the exact checker.

Usage:
  python3 generation_2/2MC/2MC3/scripts/gen_value_corpus.py \
      [--n-candidates 256] [--coef-range 2] \
      [--out generation_2/2MC/2MC3/corpus_value_wild]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from fractions import Fraction as F

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wild_common as W  # noqa: E402

SPLIT_MAP = {"train": "train", "val": "val", "test_wild": "test"}


def prompt_features(task):
    t0 = F(task["t0"])
    return W.C.features(t0.numerator, t0.denominator, task["distinct"])


def build_split(tasks, split, n_candidates, coef_range):
    cands = W.grid_candidates(coef_range)[:n_candidates]
    X, Y, meta = [], [], []
    for task in tasks:
        if task["split"] != split or not task.get("t0"):
            continue
        t0 = F(task["t0"])
        pf = prompt_features(task)
        for ci, (c0, c1) in enumerate(cands):
            coef = tuple(F(x) for x in c0) + tuple(F(x) for x in c1)
            text = W.C.format_candidate(coef)
            res = W.check_candidate(text, t0, task["distinct"])
            X.append(pf + [float(x) for x in coef])
            Y.append(1.0 if res["accepted"] else 0.0)
            meta.append({"task": task["id"], "cand": ci,
                         "accepted": bool(res["accepted"])})
    return (np.asarray(X, dtype=np.float64).reshape(-1, 10),
            np.asarray(Y, dtype=np.float64).reshape(-1, 1), meta)


def write_corpus(outdir, splits):
    os.makedirs(outdir, exist_ok=True)
    info = {}
    for name, (X, Y, meta) in splits.items():
        X.tofile(os.path.join(outdir, f"{name}.X.bin"))
        Y.tofile(os.path.join(outdir, f"{name}.Y.bin"))
        info[name] = {"rows": int(len(Y)),
                      "positives": int(Y.sum()),
                      "pos_rate": round(float(Y.mean()), 5) if len(Y) else 0.0}
    with open(os.path.join(outdir, "corpus.hdr"), "w") as fh:
        fh.write("FEAT 10\nOUT 1\n")
        for name, (X, _Y, _m) in splits.items():
            fh.write(f"N{name.upper()} {len(X)}\n")
    with open(os.path.join(outdir, "meta.json"), "w") as fh:
        json.dump(info, fh, indent=1)
        fh.write("\n")
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-candidates", type=int, default=256)
    ap.add_argument("--coef-range", type=int, default=2)
    ap.add_argument("--pos-repeat", type=int, default=1,
                    help="duplicate positive train rows to reduce imbalance")
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(HERE), "corpus_value_wild"))
    args = ap.parse_args()
    tasks = W.build_tasks()
    splits = {}
    for src, dst in SPLIT_MAP.items():
        X, Y, meta = build_split(tasks, src, args.n_candidates,
                                 args.coef_range)
        if dst == "train" and args.pos_repeat > 1:
            pos = Y[:, 0] > 0.5
            X = np.concatenate([X] + [X[pos]] * (args.pos_repeat - 1))
            Y = np.concatenate([Y] + [Y[pos]] * (args.pos_repeat - 1))
            meta = meta + [m for m, keep in zip(meta, pos) if keep] \
                * (args.pos_repeat - 1)
        splits[dst] = (X, Y, meta)
    info = write_corpus(args.out, splits)
    print(f"wrote {args.out}")
    for name, d in info.items():
        print(f"  {name:5s} rows={d['rows']:6d} positives={d['positives']:5d} "
              f"pos_rate={d['pos_rate']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
