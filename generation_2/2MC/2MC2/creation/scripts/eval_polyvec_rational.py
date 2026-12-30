#!/usr/bin/env python3
"""2MC2 rational creation evaluator: exact checker acceptance.

Loads a train_create checkpoint (CR8C) and evaluates the model's created
polynomial-vector text on the rational poly_vector_create corpus.

Two modes (read from corpus meta.json output field, or --mode):
  raw    model -> six continuous coefficients -> fixed-grid snap -> text.
  factor model -> four continuous multipliers -> snap -> exact expansion
         with the prompt's (p, q) -> text.

Every candidate is parsed and accepted/rejected by the real exact
checker (feature_extractor parser + verifier5.check), never by the
canonical witness.  Reported per split/group: checker acceptance, parse
rate, canonical-witness match (diagnostic), raw target MAE/max, and
acceptance split by distinct=0/1.  Controls:
  - train-mean prior output through the same decoder;
  - distinct-blinded input (distinct feature set to 0) on distinct=1
    rows, to show the model uses the prescribed distinctness.

Usage:
  python3 generation_2/2MC/2MC2/creation/scripts/eval_polyvec_rational.py
       [--ckpt .../training_polyvec_rational_factor/best.bin]
       [--corpus .../corpus_polyvec_rational_factor]
       [--mode raw|factor] [--snap-den N] [--show 6]
Exit 0 on successful evaluation; FAIL only on load/contract errors.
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
import polyvec_common as C  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "2MC1",
                                "scripts"))
from eval_creation_2mc1 import load_ckpt  # noqa: E402

CREATION = os.path.abspath(os.path.join(HERE, ".."))


def default_corpus(mode: str) -> str:
    return os.path.join(CREATION, f"corpus_polyvec_rational_{mode}")


def default_ckpt(mode: str) -> str:
    return os.path.join(CREATION, f"training_polyvec_rational_{mode}",
                        "best.bin")


def forward(model, X: np.ndarray) -> np.ndarray:
    muX, sdX, muY, sdY, W1, b1, W2, b2, W3, b3 = model
    Xn = (np.asarray(X, dtype=np.float64) - muX) / sdX
    h1 = np.tanh(Xn @ W1 + b1)
    h2 = np.tanh(h1 @ W2 + b2)
    return (h2 @ W3 + b3) * sdY + muY


def decode_case(raw, case, mode: str, snap_den: int):
    t0 = F(case["t0"])
    p, q = int(case["p"]), int(case["q"])
    distinct = int(case["distinct"])
    if mode == "raw":
        coeffs, cand = C.decode_raw(raw, snap_den)
        target = [float(x) for x in C.canonical_coeffs(p, q, distinct)]
    else:
        coeffs, cand, _mult = C.decode_factor(raw, p, q, snap_den)
        target = [float(x) for x in C.canonical_multipliers(distinct)]
    res = C.check_candidate(cand, t0, distinct)
    canonical = C.canonical_coeffs(p, q, distinct)
    raw_err = [abs(float(raw[i]) - target[i]) for i in range(len(target))]
    return {
        "candidate": cand,
        "coeffs": coeffs,
        "parse_ok": res["parse_ok"],
        "accepted": res["accepted"],
        "canonical_match": tuple(coeffs) == canonical,
        "raw_mae": sum(raw_err) / len(raw_err),
        "raw_max": max(raw_err),
        "target": target,
    }


def evaluate_split(cases, preds, mode: str, snap_den: int):
    rows = [decode_case(preds[i], cases[i], mode, snap_den)
            for i in range(len(cases))]
    n = len(rows)
    by_d = {}
    for d in (0, 1):
        sub = [rows[i] for i in range(n)
               if int(cases[i]["distinct"]) == d]
        by_d[d] = (sum(r["accepted"] for r in sub), len(sub))
    return {
        "rows": rows, "n": n,
        "accepted": sum(r["accepted"] for r in rows),
        "parse_ok": sum(r["parse_ok"] for r in rows),
        "canonical": sum(r["canonical_match"] for r in rows),
        "by_distinct": by_d,
        "raw_mae": float(np.mean([r["raw_mae"] for r in rows])) if n else 0.0,
        "raw_max": max((r["raw_max"] for r in rows), default=0.0),
    }


def print_row(name, r):
    d0a, d0n = r["by_distinct"][0]
    d1a, d1n = r["by_distinct"][1]
    print(f"{name:15s} {r['n']:4d} {r['accepted']:3d}/{r['n']:<3d} "
          f"{r['parse_ok']:3d}/{r['n']:<3d} "
          f"{r['canonical']:3d}/{r['n']:<3d} "
          f"{d0a:3d}/{d0n:<3d} {d1a:3d}/{d1n:<3d} "
          f"{r['raw_mae']:9.6f} {r['raw_max']:9.6f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default=None,
                    help="default: training_polyvec_rational_<mode>/best.bin")
    ap.add_argument("--corpus", default=None,
                    help="default: corpus_polyvec_rational_<mode>")
    ap.add_argument("--mode", choices=("raw", "factor"), default="factor")
    ap.add_argument("--snap-den", type=int, default=None)
    ap.add_argument("--show", type=int, default=6)
    args = ap.parse_args()
    mode = args.mode
    corpus = args.corpus or default_corpus(mode)
    ckpt = args.ckpt or default_ckpt(mode)
    if not os.path.exists(ckpt):
        print(f"FAIL: checkpoint not found: {ckpt}")
        return 1
    meta_path = os.path.join(corpus, "meta.json")
    if not os.path.exists(meta_path):
        print(f"FAIL: corpus meta not found: {meta_path}")
        return 1
    meta = json.load(open(meta_path))
    meta_mode = meta.get("output", "factor")
    if meta_mode != mode:
        print(f"FAIL: corpus {corpus} has output={meta_mode}, not {mode}")
        return 1
    snap_den = int(meta.get("snap_den", 1) if args.snap_den is None
                   else args.snap_den)

    def load_split(split):
        return np.fromfile(os.path.join(corpus, f"{split}.X.bin"),
                           dtype=np.float64).reshape(-1, 4)

    Xtr, Xva, Xte = load_split("train"), load_split("val"), load_split("test")
    mc = meta["meta_cases"]
    for name, X in (("train", Xtr), ("val", Xva), ("test", Xte)):
        if len(X) != len(mc[name]):
            print(f"FAIL: {name} X length {len(X)} != meta {len(mc[name])}")
            return 1

    # Prompt contract: every prompt must parse back exactly.
    all_cases = mc["train"] + mc["val"] + mc["test"]
    for c in all_cases:
        t0 = F(c["t0"])
        parsed = C.FE.parse_params_from_problem(
            C.prompt_for(t0, int(c["distinct"])), "poly_vector_create")
        if (parsed is None or parsed.get("t0") != t0
                or int(parsed.get("distinct", -1)) != int(c["distinct"])):
            print(f"FAIL: prompt contract mismatch for {c}")
            return 1
    print(f"prompt contract: parsed exactly for all {len(all_cases)} cases")

    model = load_ckpt(ckpt)
    print(f"ckpt: {os.path.abspath(ckpt)}")
    print(f"corpus: {corpus}  mode={mode} snap_den={snap_den}")
    if mode == "raw":
        print("decoder: snap six raw coefficients to fixed grid, render "
              "expanded vector; acceptance = exact checker")
    else:
        print("decoder: snap four multipliers, expand (q*t-p)*(m*t+n) with "
              "prompt (p,q), render expanded vector; acceptance = checker")

    Ptr = forward(model, Xtr)
    Pva = forward(model, Xva)
    Pte = forward(model, Xte)
    test_cases = mc["test"]
    groups = {}
    for g in ("test_interp", "test_extrap", "test_huge", "test_zero"):
        idx = [i for i, c in enumerate(test_cases) if c["group"] == g]
        if idx:
            groups[g] = ([test_cases[i] for i in idx],
                         Xte[idx], Pte[idx])
    splits = {
        "train": (mc["train"], Xtr, Ptr),
        "val": (mc["val"], Xva, Pva),
        **groups,
        "test_all": (test_cases, Xte, Pte),
    }
    print()
    print(f"{'split':15s} {'n':>4s} {'accept':>7s} {'parse':>6s} "
          f"{'canon':>6s} {'d0 acc':>8s} {'d1 acc':>8s} "
          f"{'rawMAE':>9s} {'rawMax':>9s}")
    results = {}
    for name, (cs, _X, P) in splits.items():
        r = evaluate_split(cs, P, mode, snap_den)
        results[name] = r
        print_row(name, r)

    te_cases, te_X, te_P = splits["test_all"]
    prior_mean = Ptr.mean(axis=0)
    prior = np.broadcast_to(prior_mean, (len(te_cases), Ptr.shape[1]))
    r_prior = evaluate_split(te_cases, prior, mode, snap_den)
    print(f"\ncontrol test_all prior(train mean): "
          f"accept {r_prior['accepted']}/{r_prior['n']} "
          f"canon {r_prior['canonical']}/{r_prior['n']}")

    # Distinct-blinded input control on distinct=1 test rows: the model
    # must lose the distinct=1 branches if it actually uses the flag.
    d1_idx = [i for i, c in enumerate(te_cases) if int(c["distinct"]) == 1]
    if d1_idx:
        Xb = te_X[d1_idx].copy()
        Xb[:, 3] = 0.0
        Pb = forward(model, Xb)
        cs_d1 = [te_cases[i] for i in d1_idx]
        r_d1 = evaluate_split(cs_d1, Pb, mode, snap_den)
        print(f"control distinct-blinded on distinct=1: "
              f"accept {r_d1['accepted']}/{r_d1['n']} "
              f"canon {r_d1['canonical']}/{r_d1['n']}")

    if args.show > 0:
        print(f"\nsample creations (test, up to {args.show}):")
        shown = 0
        for i, c in enumerate(te_cases):
            if shown >= args.show:
                break
            r = results["test_all"]["rows"][i]
            tag = "ACCEPT" if r["accepted"] else "REJECT"
            print(f"  [{tag}] t0={c['t0']} (p={c['p']}, q={c['q']}) "
                  f"distinct={c['distinct']} group={c['group']}")
            print(f"      {r['candidate']}  raw_max={r['raw_max']:.4f}")
            shown += 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
