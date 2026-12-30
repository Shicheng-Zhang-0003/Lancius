#!/usr/bin/env python3
"""2MC5 N5: checker-in-the-loop propose -> verify -> revise round trip.

Solver-free harness on the two new 2MC5 grammars (`poly_vector_value`,
`matrix_spectrum`), same contract shape as 2MC4 P0:

  round 0   PROPOSE  n0 pure proposals -> exact checker
  round 1+  REVISE   take the draft with the smallest exact residual,
                     apply the declared exact symbolic repair below,
                     re-check (repeat up to --rounds)

Declared symbolic repair (uses `lang5.check_residual`, the exact residual
behind the G3/G4 checker, with exact Fractions):
  poly_vector_value: subtract r0 = p0(t0) - u and r1 = p1(t0) - v from the
    constant terms; replace a zero component by (t - t0) + value; when
    distinct = 1 and the components are proportional, add (t - t0) or
    (t^2 - t0^2) to component 1 (both vanish at t0 and keep its value).
  matrix_spectrum: set d = T - a; let K = a*d - D.  If K = 0, pick the
    first a in (0, 1, 2, 1/2, -1) with a*(T - a) - D != 0; then set
    b = b0 if b0 != 0 else 1 and c = K / b (nonzero).  This satisfies
    a + d = T, a*d - b*c = D and b, c != 0 exactly.

Acceptance is only the exact checker (`lang5.check_witness`).  False
accepts / false rejects are counted against independent oracles (direct
fraction equations for G3, Cayley-Hamilton M^2 - T*M + D*I = 0 for G4)
that never call the checker.  Both must be 0.

Proposers:
  grid         frozen small-coefficient grid (2MC4 style)
  transformer  pure samples from a trained transformer5 checkpoint
               (`--ckpt`); rejected parsed drafts are revised; a failed
               parse counts as the zero draft
  state        pure samples from a trained policy5 state-MLP checkpoint
               (`--ckpt`, npz); failed samples count as the zero draft

Usage:
  python3 generation_2/2MC/2MC5/scripts/roundtrip5.py \\
      --grammar poly_vector_value --proposer grid \\
      [--n0 16] [--rounds 3] [--out-json PATH]
  python3 generation_2/2MC/2MC5/scripts/roundtrip5.py \\
      --grammar matrix_spectrum --proposer transformer \\
      --ckpt generation_2/2MC/2MC5/corpus_5/transformer5_matrix_spectrum_seed1.pt
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from fractions import Fraction as F

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lang5 as L  # noqa: E402

SPLITS = ("train", "val", "test_interp", "test_wild")


def _prop(a, b):
    """True iff polynomials a and b are scalar multiples (both nonzero)."""
    for i in range(3):
        for j in range(i + 1, 3):
            if a[i] * b[j] != a[j] * b[i]:
                return False
    return True


def _zero(c):
    return all(F(x) == 0 for x in c)


def oracle_g3(spec, w):
    c0, c1 = w
    t0, u, v = F(spec["t0"]), F(spec["u"]), F(spec["v"])
    if _zero(c0) or _zero(c1):
        return False
    if L.poly_at(c0, t0) != u or L.poly_at(c1, t0) != v:
        return False
    if int(spec["distinct"]) and _prop(c0, c1):
        return False
    return True


def oracle_g4(spec, w):
    a, b, c, d = w
    if b == 0 or c == 0:
        return False
    T, D = F(spec["trace"]), F(spec["det"])
    m00 = a * a + b * c
    m01 = a * b + b * d
    m10 = c * a + d * c
    m11 = c * b + d * d
    return (m00 - T * a + D == 0 and m01 - T * b == 0 and
            m10 - T * c == 0 and m11 - T * d + D == 0)


def oracle(task, w):
    if task["grammar"] == "poly_vector_value":
        return oracle_g3(task["spec"], w)
    return oracle_g4(task["spec"], w)


def check(task, w):
    """(checker_ok, exact_penalty, oracle_ok).

    The residual part of the penalty comes from `lang5.check_residual`; the
    degeneracy penalties (zero component, proportional distinct pair, zero
    off-diagonal entry) mirror the structural part of the checker.
    """
    g = task["grammar"]
    spec = task["spec"]
    ok = bool(L.check_witness(task, w))
    res = L.check_residual(task, w)
    pen = abs(res[0]) + abs(res[1])
    if g == "poly_vector_value":
        c0, c1 = w
        if _zero(c0) or _zero(c1):
            pen += 1
        if int(spec["distinct"]) and not _zero(c0) and not _zero(c1) \
                and _prop(c0, c1):
            pen += 1
    else:
        if w[1] == 0 or w[2] == 0:
            pen += 1
    return ok, pen, oracle(task, w)


def repair_g3(task, w):
    spec = task["spec"]
    r0, r1 = L.check_residual(task, w)
    c0, c1 = [F(x) for x in w[0]], [F(x) for x in w[1]]
    t0, u, v = F(spec["t0"]), F(spec["u"]), F(spec["v"])
    c0[2] -= r0
    c1[2] -= r1
    if _zero(c0):
        c0 = [F(0), F(1), u - t0]
    if _zero(c1):
        c1 = [F(0), F(1), v - t0]
    if int(spec["distinct"]) and _prop(c0, c1):
        for basis in ([F(0), F(1), -t0], [F(1), F(0), -t0 * t0]):
            cand = [c1[i] + basis[i] for i in range(3)]
            if not _zero(cand) and not _prop(c0, cand):
                c1 = cand
                break
    return (tuple(c0), tuple(c1))


def repair_g4(task, w):
    spec = task["spec"]
    rT, _rD = L.check_residual(task, w)
    T, D = F(spec["trace"]), F(spec["det"])
    a0, b0 = F(w[0]), F(w[1])
    a = a0
    d = F(w[3]) - rT
    K = a * d - D
    if K == 0:
        for at in (F(0), F(1), F(2), F(1, 2), F(-1)):
            dt = T - at
            kt = at * dt - D
            if kt != 0:
                a, d, K = at, dt, kt
                break
    b = b0 if b0 != 0 else F(1)
    c = K / b
    return (a, b, c, d)


def repair(task, w):
    if task["grammar"] == "poly_vector_value":
        return repair_g3(task, w)
    return repair_g4(task, w)


def zero_witness(grammar):
    if grammar == "poly_vector_value":
        return ((F(0), F(0), F(0)), (F(0), F(0), F(0)))
    return (F(0), F(0), F(0), F(0))


def grid_candidates(grammar, n0):
    vals = (-1, 0, 1)
    if grammar == "poly_vector_value":
        polys = list(itertools.product(vals, repeat=3))
        pairs = [(p0, p1) for p0 in polys for p1 in polys]
        return [((F(a), F(b), F(c)), (F(d), F(e), F(f)))
                for (a, b, c), (d, e, f) in pairs[:n0]]
    mats = list(itertools.product(vals, repeat=4))
    return [tuple(F(x) for x in m) for m in mats[:n0]]


def run_task(task, drafts, n0, rounds):
    """drafts: list of exact witnesses (pure proposals, length n0)."""
    calls = 0
    accepted = set()
    round0 = False
    best = None
    false_accept = 0
    false_reject = 0
    for w in drafts[:n0]:
        ok, pen, orc = check(task, w)
        calls += 1
        if ok and not orc:
            false_accept += 1
        if orc and not ok:
            false_reject += 1
        if ok:
            round0 = True
            accepted.add(L.witness_key(task["grammar"], w))
        if best is None or pen < best[0]:
            best = (pen, w)
    used = 0
    if not round0 and best is not None:
        w = repair(task, best[1])
        for r in range(1, rounds + 1):
            used = r
            ok, _pen, orc = check(task, w)
            calls += 1
            if ok and not orc:
                false_accept += 1
            if orc and not ok:
                false_reject += 1
            if ok:
                accepted.add(L.witness_key(task["grammar"], w))
                break
            w = repair(task, w)
    return {"round0": round0, "final": bool(accepted), "rounds": used,
            "calls": calls, "unique": len(accepted),
            "false_accept": false_accept, "false_reject": false_reject}


def transformer_drafts(tasks, ckpt, n0, seed, threads):
    import torch
    import transformer5 as T

    torch.set_num_threads(max(1, threads))
    g = tasks[0]["grammar"]
    grs = [T.Grammar5(t) for t in tasks]
    vocab = grs[0].vocab
    maxlen = 1 + T.NCOMP[g] * T.MAXTOK + 2
    model = T.ProgTransformer(len(vocab), maxlen=maxlen)
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    model.eval()
    rng = np.random.default_rng(seed)
    res = T.generate(model, grs, rng, samples=n0)
    drafts = []
    for i in range(len(grs)):
        chunk = res[i * n0:(i + 1) * n0]
        drafts.append([r["witness"] if r["witness"] is not None
                       else zero_witness(g) for r in chunk])
    return drafts


def state_drafts(tasks, ckpt, n0, seed):
    """Pure state-MLP proposals (policy5 checkpoint); None -> zero draft."""
    import policy5 as P

    g = tasks[0]["grammar"]
    grs = [P.Grammar(t) for t in tasks]
    gr0 = grs[0]
    pol = P.PP.Policy(gr0.nin, 64, len(gr0.vocab), 0)
    data = np.load(ckpt)
    pol.params = {k: np.asarray(data["p_" + k]) for k in pol.params}
    rng = np.random.default_rng(seed)
    out = []
    for gr in grs:
        ds = []
        for _ in range(n0):
            w, _st = P.sample_program(pol, gr, rng)
            ds.append(w if w is not None else zero_witness(g))
        out.append(ds)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grammar", default="poly_vector_value",
                    choices=("poly_vector_value", "matrix_spectrum"))
    ap.add_argument("--proposer", default="grid",
                    choices=("grid", "transformer", "state"))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--n0", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()
    if args.proposer in ("transformer", "state") and not args.ckpt:
        raise SystemExit(f"--proposer {args.proposer} needs --ckpt")
    tasks = [t for t in L.build_all() if t["grammar"] == args.grammar]
    out = {"grammar": args.grammar, "proposer": args.proposer,
           "n0": args.n0, "rounds": args.rounds, "splits": {}}
    for split in SPLITS:
        rows = [t for t in tasks if t["split"] == split]
        t0 = time.time()
        if args.proposer == "grid":
            cands = grid_candidates(args.grammar, args.n0)
            drafts = [cands for _ in rows]
        elif args.proposer == "state":
            drafts = state_drafts(rows, args.ckpt, args.n0, args.seed)
        else:
            drafts = transformer_drafts(rows, args.ckpt, args.n0,
                                        args.seed, args.threads)
        recs = [run_task(t, ds, args.n0, args.rounds)
                for t, ds in zip(rows, drafts)]
        dt = time.time() - t0
        fa = sum(r["false_accept"] for r in recs)
        fr = sum(r["false_reject"] for r in recs)
        assert fa == 0, f"false accepts on {split}: {fa}"
        assert fr == 0, f"false rejects on {split}: {fr}"
        revised = [r for r in recs if not r["round0"]]
        s = {
            "n": len(recs),
            "round0_accept": round(float(np.mean([r["round0"] for r in recs])), 4),
            "final_accept": round(float(np.mean([r["final"] for r in recs])), 4),
            "mean_rounds_when_revised": round(float(np.mean(
                [r["rounds"] for r in revised])), 3) if revised else 0.0,
            "mean_calls": round(float(np.mean([r["calls"] for r in recs])), 2),
            "mean_unique": round(float(np.mean([r["unique"] for r in recs])), 3),
            "false_accepts": fa, "false_rejects": fr,
            "wall_s": round(dt, 2),
        }
        out["splits"][split] = s
        print(f"{split:12s} n={s['n']:4d} round0={s['round0_accept']:.3f} "
              f"final={s['final_accept']:.3f} "
              f"rounds(revised)={s['mean_rounds_when_revised']} "
              f"calls={s['mean_calls']} unique={s['mean_unique']} "
              f"false_accepts={fa} false_rejects={fr} wall={s['wall_s']}s",
              flush=True)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)),
                    exist_ok=True)
        with open(args.out_json, "w") as fh:
            json.dump(out, fh, indent=1)
            fh.write("\n")
        print(f"wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
