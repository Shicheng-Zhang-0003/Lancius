#!/usr/bin/env python3
"""2MC5 N0: error analysis of the 2MC3 M6 library policy on wild prompts.

Loads the recorded 2MC3 library policy (or a checkpoint trained with the
same config) and evaluates it task by task.  For every sample the rollout is
classified into one failure cause:

  accepted            exact checker accepted a nonzero component pair
  zero_component      a complete witness with p0 = 0 or p1 = 0
  proportional        complete witness with distinct = 1 and p1 = k*p0
  wrong_value         complete witness but p(t0) != 0 for some component
  invalid_or_overflow prefix did not close, slot count != 0, or rational
                      coefficient exceeded the 256-bit guard

For prompts not solved in 16 samples, 64 extra samples are drawn to separate
"rare" from "never" failures.  Output: a JSON artifact and a printed table.

Usage:
  python3 generation_2/2MC/2MC5/scripts/analyze_policy_misses.py \
      [--ckpt PATH] [--samples 16] [--extra 64] [--seed 20261223]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from fractions import Fraction as F

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
S23 = os.path.join(REPO, "generation_2", "2MC", "2MC3", "scripts")
sys.path.insert(0, S23)
import program_policy as pp  # noqa: E402
import wild_common as W  # noqa: E402

CATEGORIES = ("accepted", "zero_component", "proportional", "wrong_value",
              "invalid_or_overflow")


def load_policy(ckpt: str, seed: int):
    pp.set_library(True)
    pol = pp.Policy(pp.NIN, 64, len(pp.VOCAB), seed)
    data = np.load(ckpt)
    pol.params = {k: np.asarray(data["p_" + k]) for k in pol.params}
    return pol


def classify_trace(policy, task, rng):
    """One rollout classified by exact cause (no re-implementation of search)."""
    _r, ok, info = pp.build_trace(policy, task, rng)
    if ok:
        return "accepted", info[2] if info else None
    if not info or info[2] is None:
        return "invalid_or_overflow", None
    k0, k1 = info[2]
    if k0 == (F(0),) or k1 == (F(0),):
        return "zero_component", None
    if int(task["distinct"]) and k0 == k1:
        return "proportional", None
    return "wrong_value", None


def eval_task(policy, task, rng, samples):
    cats = {c: 0 for c in CATEGORIES}
    keys = set()
    first = None
    for i in range(samples):
        cat, key = classify_trace(policy, task, rng)
        cats[cat] += 1
        if cat == "accepted":
            if first is None:
                first = i + 1
            keys.add(key)
    return {
        "solved": first is not None,
        "first_accept": first,
        "unique": len(keys),
        "accept_rate": round(cats["accepted"] / samples, 4),
        "cats": cats,
    }


def split_report(rows):
    n = len(rows)
    solved = [r for r in rows if r["solved"]]
    firsts = [r["first_accept"] for r in solved]
    cats = {c: sum(r["cats"][c] for r in rows) for c in CATEGORIES}
    total = sum(cats.values())
    return {
        "n": n,
        "solved": len(solved),
        "solved_rate": round(len(solved) / n, 4) if n else 0.0,
        "mean_unique": round(float(np.mean([r["unique"] for r in rows])), 3)
        if n else 0.0,
        "mean_first_accept": round(float(np.mean(firsts)), 2) if firsts else None,
        "sample_categories": {c: round(cats[c] / total, 4) if total else 0.0
                              for c in CATEGORIES},
    }


def breakdown(rows, keyfn):
    out = {}
    for r in rows:
        k = keyfn(r)
        out.setdefault(k, []).append(r)
    return {str(k): {"n": len(v),
                     "solved": sum(1 for r in v if r["solved"]),
                     "rate": round(sum(1 for r in v if r["solved"]) / len(v), 3)}
            for k, v in sorted(out.items())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default=os.path.join(
        REPO, "generation_2", "2MC", "2MC3", "corpus_wild",
        "policy_library_seed1.npz"))
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--extra", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--out-json", default=os.path.join(
        REPO, "generation_2", "2MC", "2MC5", "corpus_5", "miss_analysis.json"))
    args = ap.parse_args()

    pol = load_policy(args.ckpt, 1)
    rng = np.random.default_rng(args.seed)
    tasks = [t for t in W.build_tasks() if t.get("t0")]
    out = {"ckpt": os.path.relpath(args.ckpt, REPO), "samples": args.samples,
           "extra_samples": args.extra, "rng_seed": args.seed, "splits": {},
           "wild": {}}
    by_split = {}
    for split in ("train", "val", "test_interp", "test_wild", "test_adversarial"):
        ts = [t for t in tasks if t["split"] == split]
        if not ts:
            continue
        rows = []
        for t in ts:
            r = eval_task(pol, t, rng, args.samples)
            r.update({"id": t["id"], "split": split, "template": t["template"],
                      "group": t["group"], "t0": t["t0"], "p": t["p"],
                      "q": t["q"], "distinct": t["distinct"]})
            rows.append(r)
        by_split[split] = rows
        out["splits"][split] = split_report(rows)
        s = out["splits"][split]
        print(f"{split:12s} n={s['n']:3d} solved={s['solved_rate']:.3f} "
              f"first={s['mean_first_accept']} unique={s['mean_unique']:.2f} "
              f"cats={s['sample_categories']}")

    wild = by_split["test_wild"]
    out["wild"]["by_group"] = breakdown(wild, lambda r: r["group"])
    out["wild"]["by_template"] = breakdown(wild, lambda r: r["template"])
    out["wild"]["by_distinct"] = breakdown(wild, lambda r: r["distinct"])
    out["wild"]["by_q"] = breakdown(wild, lambda r: r["q"])
    out["wild"]["by_zero_t0"] = breakdown(
        wild, lambda r: "t0=0" if F(r["t0"]) == 0 else "t0!=0")
    out["wild"]["by_sign"] = breakdown(
        wild, lambda r: "neg" if F(r["t0"]) < 0 else "pos_or_zero")

    # Extra samples on prompts not solved in the first window.
    misses = []
    for r in wild:
        if r["solved"]:
            continue
        t = next(x for x in tasks if x["id"] == r["id"])
        ex = eval_task(pol, t, rng, args.extra)
        rec = {"id": r["id"], "template": r["template"], "group": r["group"],
               "t0": r["t0"], "q": r["q"], "distinct": r["distinct"],
               "solved_extra": ex["solved"], "extra_accept_rate": ex["accept_rate"],
               "extra_cats": ex["cats"]}
        misses.append(rec)
    out["wild"]["missed_n"] = len(misses)
    out["wild"]["missed_solved_extra"] = sum(1 for m in misses
                                             if m["solved_extra"])
    out["wild"]["missed_never"] = sum(1 for m in misses
                                      if not m["solved_extra"])
    out["wild"]["misses"] = misses

    print("\ntest_wild breakdowns (solved rate):")
    for name in ("by_group", "by_template", "by_distinct", "by_zero_t0",
                 "by_sign", "by_q"):
        print(f"  {name}: {out['wild'][name]}")
    print(f"\nmissed in {args.samples} samples: {len(misses)}; "
          f"of those solved in +{args.extra}: {out['wild']['missed_solved_extra']}"
          f"; never: {out['wild']['missed_never']}")
    for m in misses[:40]:
        print(f"  id={m['id']:3d} t0={m['t0']:>7s} d={m['distinct']} "
              f"group={m['group']:6s} tmpl={m['template']:12s} "
              f"solved_extra={m['solved_extra']} rate_extra="
              f"{m['extra_accept_rate']:.3f} cats={m['extra_cats']}")
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    print(f"\nwrote {os.path.relpath(args.out_json, REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
