#!/usr/bin/env python3
"""2MC2 rational content-creation corpus: exact rational grid splits.

Each example is a pure prompt-parameter creation task:
  input  X (FEAT=4): scale-aware features of (p, q, distinct)
  output Y_raw    (OUT=6): canonical expanded coefficients
  output Y_factor (OUT=4): canonical multiplier coefficients
with t0 = p/q (reduced, q > 0).

The two output views are written to sibling corpora so the same exact
checker measures a pure continuous-coefficient model and a scale-aware
factor-output model:

  p0(t) = (q*t - p)*(m0*t + n0)
  p1(t) = (q*t - p)*(m1*t + n1)
  canonical multipliers: (0, 1, distinct, 1)

Splits are held out by denominator and magnitude (never row-random):
  train        q in 1..6,   |p| <= 24   (reduced)
  val          q in {7,8},  |p| <= 24
  test_interp  q in 9..12,  |p| <= 24   (unseen denominators)
  test_extrap  q in 1..6,   25 <= |p| <= 60 (magnitude extrapolation)
  test_huge    q in {13,17,101,1000}, |p| ~ 1e3..1e6 (unseen denom +
               huge magnitude)
  test_zero    p = 0, q in {1,13,1000}
  test         = test_interp + test_extrap + test_huge + test_zero

Every row is audited at generation time: the prompt parses back to the
exact (t0, distinct), and both the expanded canonical witness and the
factor-expanded witness are accepted by the real exact checker
(feature_extractor parser + verifier5.check).

Usage:
  python3 generation_2/2MC/2MC2/creation/scripts/gen_corpus_polyvec_rational.py
       [--out-root DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from fractions import Fraction as F

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import polyvec_common as C  # noqa: E402

DEFAULT_ROOT = os.path.abspath(os.path.join(HERE, ".."))
RAW_NAME = "corpus_polyvec_rational_raw"
FACTOR_NAME = "corpus_polyvec_rational_factor"


def gcd(a: int, b: int) -> int:
    return math.gcd(abs(a), abs(b))


def reduced(p: int, q: int) -> bool:
    return q > 0 and gcd(p, q) == 1


def add_case(cases, group, p, q, distinct):
    if not reduced(p, q):
        return
    cases.append({"p": int(p), "q": int(q), "distinct": int(distinct),
                  "group": group})


def build_splits():
    splits = {"train": [], "val": [], "test_interp": [],
              "test_extrap": [], "test_huge": [], "test_zero": []}
    for q in range(1, 7):
        for p in range(-24, 25):
            for d in (0, 1):
                add_case(splits["train"], "train", p, q, d)
    for q in (7, 8):
        for p in range(-24, 25):
            for d in (0, 1):
                add_case(splits["val"], "val", p, q, d)
    for q in range(9, 13):
        for p in range(-24, 25):
            for d in (0, 1):
                add_case(splits["test_interp"], "test_interp", p, q, d)
    for q in range(1, 7):
        for p in list(range(-60, -24)) + list(range(25, 61)):
            for d in (0, 1):
                add_case(splits["test_extrap"], "test_extrap", p, q, d)
    huge_p = [1000, -1000, 12345, -54321, 100000, -250000, 999983,
              -1000000]
    for q in (13, 17, 101, 1000):
        for p0 in huge_p:
            p = p0
            while gcd(p, q) != 1:
                p += 1
            for d in (0, 1):
                add_case(splits["test_huge"], "test_huge", p, q, d)
    for q in (1, 13, 1000):
        for d in (0, 1):
            add_case(splits["test_zero"], "test_zero", 0, q, d)
    return splits


def audit_case(c):
    p, q, distinct = c["p"], c["q"], c["distinct"]
    t0 = F(p, q)
    prompt = C.prompt_for(t0, distinct)
    parsed = C.FE.parse_params_from_problem(prompt, "poly_vector_create")
    if (parsed is None or parsed.get("t0") != t0
            or int(parsed.get("distinct", -1)) != distinct):
        raise SystemExit(f"FAIL: prompt did not parse back: {prompt!r} -> "
                         f"{parsed!r}")
    raw = C.canonical_coeffs(p, q, distinct)
    res_raw = C.check_candidate(C.format_candidate(raw), t0, distinct)
    if not res_raw["accepted"]:
        raise SystemExit(f"FAIL: canonical raw witness rejected for {c}: "
                         f"{res_raw}")
    mult = C.canonical_multipliers(distinct)
    fac = C.expand_factor(p, q, mult)
    if fac != raw:
        raise SystemExit(f"FAIL: factor expansion != canonical for {c}")
    res_fac = C.check_candidate(C.format_candidate(fac), t0, distinct)
    if not res_fac["accepted"]:
        raise SystemExit(f"FAIL: canonical factor witness rejected for {c}: "
                         f"{res_fac}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-root", default=DEFAULT_ROOT)
    args = ap.parse_args()

    splits = build_splits()
    for name, cases in splits.items():
        if not cases:
            raise SystemExit(f"FAIL: empty split {name}")
        for c in cases:
            t0 = F(c["p"], c["q"])
            c["t0"] = C.frac_str(t0)
            c["features"] = C.features(c["p"], c["q"], c["distinct"])
            c["y_raw"] = [float(v) for v in
                          C.canonical_coeffs(c["p"], c["q"],
                                             c["distinct"])]
            c["y_factor"] = [float(v) for v in
                             C.canonical_multipliers(c["distinct"])]
            audit_case(c)

    test_cases = (splits["test_interp"] + splits["test_extrap"]
                  + splits["test_huge"] + splits["test_zero"])
    split_lists = {"train": splits["train"], "val": splits["val"],
                   "test": test_cases}
    counts = {k: len(v) for k, v in split_lists.items()}
    groups = {g: len(v) for g, v in splits.items() if g.startswith("test_")}

    base_meta = {
        "task": "poly_vector_create",
        "generator": ("generation_2/2MC/2MC2/creation/scripts/"
                      "gen_corpus_polyvec_rational.py"),
        "feat": 4,
        "x_cols": ["signed_log_t0", "signed_log_p", "log1p_q", "distinct"],
        "split_rule": ("train: q in 1..6, |p|<=24; val: q in {7,8}, "
                       "|p|<=24; test_interp: q in 9..12, |p|<=24; "
                       "test_extrap: q in 1..6, 25<=|p|<=60; "
                       "test_huge: q in {13,17,101,1000}, |p|~1e3..1e6; "
                       "test_zero: p=0, q in {1,13,1000}; all p/q reduced"),
        "counts": counts,
        "test_groups": groups,
        "meta_cases": {
            keep: [{k: c[k] for k in ("p", "q", "t0", "distinct", "group")}
                   for c in cs]
            for keep, cs in split_lists.items()
        },
    }

    for name, outkey in ((RAW_NAME, "raw"), (FACTOR_NAME, "factor")):
        outdir = os.path.join(args.out_root, name)
        os.makedirs(outdir, exist_ok=True)
        for split in ("train", "val", "test"):
            cs = split_lists[split]
            X = np.asarray([c["features"] for c in cs], dtype=np.float64)
            Y = np.asarray([c["y_raw" if outkey == "raw" else "y_factor"]
                            for c in cs], dtype=np.float64)
            outdim = 6 if outkey == "raw" else 4
            assert X.shape == (len(cs), 4), X.shape
            assert Y.shape == (len(cs), outdim), Y.shape
            X.tofile(os.path.join(outdir, f"{split}.X.bin"))
            Y.tofile(os.path.join(outdir, f"{split}.Y.bin"))
        with open(os.path.join(outdir, "corpus.hdr"), "w") as fh:
            fh.write(f"FEAT 4\nOUT {6 if outkey == 'raw' else 4}\n"
                     f"NTRAIN {counts['train']}\nNVAL {counts['val']}\n"
                     f"NTEST {counts['test']}\n")
        meta = dict(base_meta)
        meta["output"] = outkey
        meta["out"] = 6 if outkey == "raw" else 4
        meta["y_cols"] = (["p0_a", "p0_b", "p0_c", "p1_a", "p1_b", "p1_c"]
                          if outkey == "raw" else
                          ["m0", "n0", "m1", "n1"])
        meta["witness_rule"] = (
            "p0 = (q*t-p)*(m0*t+n0), p1 = (q*t-p)*(m1*t+n1); "
            "canonical multipliers (0,1,distinct,1)")
        with open(os.path.join(outdir, "meta.json"), "w") as fh:
            json.dump(meta, fh, indent=2)
        print(f"wrote {outdir}: train={counts['train']} "
              f"val={counts['val']} test={counts['test']} "
              f"({', '.join(f'{k}={v}' for k, v in groups.items())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
