#!/usr/bin/env python3
"""2MC2 live-instruction stress battery for rational poly_vector_create.

Each live instruction goes through the real pipeline:
  instruction -> feature_extractor.parse_params_from_problem(...)
              -> exact reduced (p, q), distinct
              -> model -> decoded polynomial vector text
              -> exact parser + verifier5.check against the instruction's
                 intended semantics.

Two numbers are reported:
  pipeline  instruction parses to the intended (t0, distinct) AND the
            decoded text is accepted by the exact checker.
  model_ok  model fed the intended (t0, distinct) directly; separates
            instruction-parser failures from model/decoder failures.

Categories cover unseen denominators, magnitude extrapolation, huge
rationals, decimals, parser-edge phrasings, and irrational prompts
(which must fail closed, not fabricate a rational witness).

Usage:
  python3 generation_2/2MC/2MC2/creation/scripts/stress_polyvec_rational.py
       [--mode factor|raw] [--ckpt ...] [--snap-den 1]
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
from eval_polyvec_rational import forward, CREATION  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "2MC1",
                                "scripts"))
from eval_creation_2mc1 import load_ckpt  # noqa: E402


def case(cat, inst, t0, distinct, expect="accept"):
    return {"cat": cat, "inst": inst,
            "t0": F(t0) if t0 is not None else None,
            "distinct": int(distinct), "expect": expect}


BATTERY = [
    # unseen denominators, varied live phrasing
    case("unseen_denom", "Create a new vector which zeroes at t = -23/9",
         "-23/9", 0),
    case("unseen_denom",
         "create two distinct polynomials vanishing at x = 23/9",
         "23/9", 1),
    case("unseen_denom",
         "make a vector whose components are different and zero at "
         "T = 17/11", "17/11", 1),
    case("unseen_denom",
         "construct a vector with two unequal polynomials that vanish at "
         "u = -12/7", "-12/7", 1),
    case("unseen_denom",
         "create a vector zero at t = 7/8; the components must not be "
         "identical", "7/8", 1),
    case("unseen_denom",
         "Create a vector zero at t = 5/2 with two separate polynomials",
         "5/2", 1),
    case("unseen_denom",
         "give me a vector <p(t), q(t)> zero at t = 1/3", "1/3", 0),
    case("unseen_denom",
         "create two polynomials which are not the same and zero at "
         "t = -1/5", "-1/5", 1),
    case("unseen_denom",
         "create a vector of two identical polynomials zero at t = 11/9",
         "11/9", 0),
    # magnitude extrapolation
    case("extrap_magnitude",
         "create a new vector which zeroes at t = 100", "100", 0),
    case("extrap_magnitude",
         "create two distinct polynomials zero at t = -13", "-13", 1),
    case("extrap_magnitude",
         "create a vector zero at t = 25/2", "25/2", 0),
    case("extrap_magnitude",
         "create two separate polynomials zero at t = -40", "-40", 1),
    # huge rationals
    case("huge_rational",
         "create a new vector which zeroes at t = 999983/1000",
         "999983/1000", 0),
    case("huge_rational",
         "create two distinct polynomials zero at t = -12345/17",
         "-12345/17", 1),
    case("huge_rational",
         "create two distinct polynomials zero at t = -1000000/101",
         "-1000000/101", 1),
    # decimal prompts must become exact rationals, not truncated
    case("decimal_prompt",
         "create a new vector zero at t = 2.5", "5/2", 0),
    case("decimal_prompt",
         "create a vector zero at t = -3.75; components not identical",
         "-15/4", 1),
    case("decimal_prompt",
         "create a vector zero at t = 0.25", "1/4", 0),
    case("decimal_prompt",
         "create two different polynomials zero at t = 1.5",
         "3/2", 1),
    # parser edge phrasings (previously failed)
    case("parser_edge",
         "create a new vector which zeroes at T = 5/2", "5/2", 0),
    case("parser_edge",
         "create a vector zero at u = 5", "5", 0),
    case("parser_edge",
         "create a vector zero at t = - 5/2", "-5/2", 0),
    case("parser_edge",
         "create a vector zero at t = 5 / 2", "5/2", 0),
    case("parser_edge",
         "create two separate polynomials zero at t = -7/8",
         "-7/8", 1),
    case("parser_edge",
         "create two unequal polynomials zero at t = 1/3", "1/3", 1),
    case("parser_edge",
         "create a vector zero at t = 0", "0", 0),
    case("parser_edge",
         "create a vector zero at t = 2", "2", 0),
    # corrected-contract wording: nonzero components, not scalar multiples
    case("contract_phrasing",
         "create a new vector of two distinct nonzero polynomials which "
         "zeroes at t = -23/9; the components must not be scalar multiples "
         "of each other", "-23/9", 1),
    case("contract_phrasing",
         "create two nonzero polynomials zero at t = 5/2, not scalar "
         "multiples of each other", "5/2", 1),
    case("contract_phrasing",
         "create a vector of two nonzero polynomials zero at t = 2.5",
         "5/2", 0),
    case("contract_phrasing",
         "create two nonzero polynomials which are zero at T = -1/5",
         "-1/5", 0),
    # irrational prompts: contract must fail closed (no rational witness)
    case("irrational_reject",
         "create a new vector zero at t = sqrt(2)", None, 0,
         expect="reject"),
    case("irrational_reject",
         "create a vector zero at t = pi", None, 0, expect="reject"),
    case("irrational_reject",
         "create a vector zero at t = 1/0", None, 0, expect="reject"),
]


def run_model(model, p, q, distinct, mode, snap_den):
    x = np.asarray([C.features(p, q, distinct)], dtype=np.float64)
    raw = forward(model, x)[0]
    if mode == "factor":
        coeffs, cand, _mult = C.decode_factor(raw, p, q, snap_den)
    else:
        coeffs, cand = C.decode_raw(raw, snap_den)
    return float(np.max(np.abs(raw))), coeffs, cand


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("factor", "raw"), default="factor")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--snap-den", type=int, default=1)
    args = ap.parse_args()
    if args.ckpt is None:
        args.ckpt = os.path.join(CREATION, f"training_polyvec_rational_"
                                 f"{args.mode}", "best.bin")
    if not os.path.exists(args.ckpt):
        print(f"FAIL: checkpoint not found: {args.ckpt}")
        return 1
    model = load_ckpt(args.ckpt)
    rows = []
    print(f"mode={args.mode} ckpt={os.path.abspath(args.ckpt)}")
    print(f"{'cat':18s} {'pipeline':8s} {'model_ok':8s} "
          f"{'parsed':24s} instruction")
    print("-" * 116)
    for cs in BATTERY:
        parsed = C.FE.parse_params_from_problem(
            cs["inst"], "poly_vector_create")
        if cs["expect"] == "reject":
            pipeline_ok = parsed is None
            model_ok = None
            parsed_s = "NONE" if parsed is None else str(parsed)
            cand = None
        else:
            if parsed is None:
                parsed_s = "NONE"
                pipeline_ok = False
                model_ok = False
                cand = None
            else:
                parsed_s = (f"t0={parsed['t0']},d="
                            f"{int(parsed['distinct'])}")
                p_p, q_p = parsed["t0"].numerator, parsed["t0"].denominator
                _mx, _co, cand = run_model(
                    model, p_p, q_p, int(parsed["distinct"]),
                    args.mode, args.snap_den)
                res = C.check_candidate(cand, cs["t0"], cs["distinct"])
                pipeline_ok = bool(parsed["t0"] == cs["t0"]
                                   and int(parsed["distinct"])
                                   == cs["distinct"]
                                   and res["accepted"])
                p_i = cs["t0"].numerator
                q_i = cs["t0"].denominator
                _mx2, _co2, cand2 = run_model(
                    model, p_i, q_i, cs["distinct"], args.mode,
                    args.snap_den)
                res2 = C.check_candidate(cand2, cs["t0"], cs["distinct"])
                model_ok = bool(res2["accepted"])
        rows.append({**cs, "parsed": parsed_s, "pipeline_ok": pipeline_ok,
                     "model_ok": model_ok, "candidate": cand})
        mo = "-" if model_ok is None else ("PASS" if model_ok else "fail")
        print(f"{cs['cat']:18s} {'PASS' if pipeline_ok else 'fail':8s} "
              f"{mo:8s} {parsed_s:24s} {cs['inst']}")
        if cs["expect"] == "accept" and not pipeline_ok:
            print(f"    parsed={parsed_s} candidate={cand}")

    print()
    print(f"{'category':18s} {'n':>3s} {'pipeline':>10s} "
          f"{'model_ok':>10s}")
    cats = []
    for r in rows:
        if r["cat"] not in cats:
            cats.append(r["cat"])
    for cat in cats:
        sub = [r for r in rows if r["cat"] == cat]
        po = sum(bool(r["pipeline_ok"]) for r in sub)
        mo = sum(bool(r["model_ok"]) for r in sub
                 if r["model_ok"] is not None)
        mn = sum(1 for r in sub if r["model_ok"] is not None)
        print(f"{cat:18s} {len(sub):3d} {po:5d}/{len(sub):<4d} "
              f"{mo:5d}/{mn:<4d}")
    po = sum(bool(r["pipeline_ok"]) for r in rows)
    mo = sum(bool(r["model_ok"]) for r in rows
             if r["model_ok"] is not None)
    mn = sum(1 for r in rows if r["model_ok"] is not None)
    print(f"{'TOTAL':18s} {len(rows):3d} {po:5d}/{len(rows):<4d} "
          f"{mo:5d}/{mn:<4d}")

    out_path = os.path.join(os.path.dirname(os.path.abspath(args.ckpt)),
                            f"stress_rational_{args.mode}.json")
    with open(out_path, "w") as fh:
        json.dump({
            "mode": args.mode,
            "checkpoint": os.path.abspath(args.ckpt),
            "total": len(rows),
            "pipeline_pass": po,
            "model_pass": mo,
            "model_n": mn,
            "categories": cats,
            "rows": [{
                "category": r["cat"],
                "instruction": r["inst"],
                "intended_t0": str(r["t0"]) if r["t0"] is not None else None,
                "intended_distinct": r["distinct"],
                "expect": r["expect"],
                "parsed": r["parsed"],
                "pipeline_ok": bool(r["pipeline_ok"]),
                "model_ok": r["model_ok"],
                "candidate": r["candidate"],
            } for r in rows],
        }, fh, indent=2)
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
