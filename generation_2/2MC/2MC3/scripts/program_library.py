#!/usr/bin/env python3
"""2MC3 M5: program representation + MDL library learning (mini DreamCoder).

Witnesses are small polynomial programs instead of coefficient vectors:

  t, rational constants, add, mul, pow2

For a `poly_vector_create` task with t0 = p/q and distinct d, the canonical
witness is the program

  p0 = q*t - p
  p1 = p0 * (1 + d*t)

The library learner repeatedly anti-unifies pairs of subterms across a
training corpus and adds an abstraction when it lowers the total description
length (MDL):

  DL = sum_programs size(rewrite(prog, library))
       + lambda * sum_defs size(definition)

Held-out programs are then compressed with the learned library and the
reduction in DL is reported.  This is the operational notion of "inventing
a reusable concept": an abstraction is kept only if it pays for itself.

Usage:
  python3 generation_2/2MC/2MC3/scripts/program_library.py \
      [--max-abstractions 4] [--pairs 400] [--seed 1]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wild_common as W  # noqa: E402

FE = W.C.FE


# ---- terms -----------------------------------------------------------------
# ('v',)            the variable t
# ('c', Fraction)   constant
# ('add', a, b) ('mul', a, b) ('pow2', a)
# ('lib', name, arg...) after rewriting

def size(t):
    if t[0] in ("v", "c", "h"):
        return 1
    if t[0] == "lib":
        return 1 + sum(size(a) for a in t[2:])
    return 1 + sum(size(a) for a in t[1:])


def subterms(t):
    yield t
    if t[0] == "lib":
        for a in t[2:]:
            yield from subterms(a)
    elif t[0] not in ("v", "c", "h"):
        for a in t[1:]:
            yield from subterms(a)


def render(t):
    if t[0] == "v":
        return "t"
    if t[0] == "h":
        return f"${t[1]}"
    if t[0] == "c":
        return str(t[1])
    if t[0] == "add":
        return f"({render(t[1])} + {render(t[2])})"
    if t[0] == "mul":
        return f"({render(t[1])} * {render(t[2])})"
    if t[0] == "pow2":
        return f"({render(t[1])})^2"
    if t[0] == "sqrt":
        return f"sqrt({render(t[1])})"
    if t[0] == "neg":
        return f"(-{render(t[1])})"
    if t[0] == "sub":
        return f"({render(t[1])} - {render(t[2])})"
    if t[0] == "div":
        return f"({render(t[1])} / {render(t[2])})"
    if t[0] == "lib":
        return f"{t[1]}({', '.join(render(a) for a in t[2:])})"
    raise ValueError(t)


def polyzero_program(task):
    """Program for a common root via the quadratic formula on component 0."""
    params, acc = None, None
    prompt = task["prompt"]
    params = FE.parse_params_from_problem(prompt, "poly_vector_zero")
    steps = FE._steps_polyvec(params)
    acc = FE.acceptable_final_values("poly_vector_zero", steps, prompt)
    a, b, c = params["comps"][0]
    disc = b * b - 4 * a * c
    sq = FE._sqrtq(disc) if disc >= 0 else None
    if sq is None:
        return None
    r_plus = (-b + sq) / (2 * a)
    sign = 1 if r_plus in acc else -1
    A, B, C = ("c", F(a)), ("c", F(b)), ("c", F(c))
    four = ("c", F(4))
    disc_t = ("sub", ("pow2", B), ("mul", four, ("mul", A, C)))
    root = ("div", ("add", ("neg", B),
                    ("mul", ("c", F(sign)), ("sqrt", disc_t))),
            ("mul", ("c", F(2)), A))
    return root


def task_program(task):
    p, q, d = task["p"], task["q"], task["distinct"]
    p0 = ("add", ("mul", ("c", F(q)), ("v",)), ("c", F(-p)))
    if not d:
        return p0, p0
    p1 = ("mul", p0, ("add", ("c", F(1)), ("v",)))
    return p0, p1


def anti_unify(a, b, memo=None):
    """Least general generalization; identical pairs share one hole."""
    if memo is None:
        memo = {}
    key = (a, b)
    if key in memo:
        return memo[key]
    if a == b:
        memo[key] = a
        return a
    if (a[0] == b[0] and a[0] not in ("v", "c", "h")
            and len(a) == len(b) and a[0] != "lib"):
        res = (a[0],) + tuple(anti_unify(x, y, memo)
                             for x, y in zip(a[1:], b[1:]))
    elif a[0] == "lib" and b[0] == "lib" and a[1] == b[1] \
            and len(a) == len(b):
        res = (a[0], a[1]) + tuple(anti_unify(x, y, memo)
                                  for x, y in zip(a[2:], b[2:]))
    else:
        # a hole; holes are numbered on first use and reused for equal pairs
        hole = ("h", len({k for k in memo.values() if k[0] == "h"}))
        res = hole
    memo[key] = res
    return res


def holes(t):
    out = []
    for s in subterms(t):
        if s[0] == "h" and s not in out:
            out.append(s)
    return out


def match(template, term, bind=None):
    if bind is None:
        bind = {}
    if template[0] == "h":
        if template in bind:
            return bind if bind[template] == term else None
        bind = dict(bind)
        bind[template] = term
        return bind
    if template[0] != term[0]:
        return None
    if template[0] in ("v",):
        return bind
    if template[0] == "c":
        return bind if template[1] == term[1] else None
    if template[0] == "lib":
        if template[1] != term[1] or len(template) != len(term):
            return None
        for x, y in zip(template[2:], term[2:]):
            bind = match(x, y, bind)
            if bind is None:
                return None
        return bind
    if len(template) != len(term):
        return None
    for x, y in zip(template[1:], term[1:]):
        bind = match(x, y, bind)
        if bind is None:
            return None
    return bind


def rewrite(term, template, name):
    b = match(template, term)
    if b is not None:
        return ("lib", name) + tuple(b[h] for h in holes(template))
    if term[0] == "lib":
        return (term[0], term[1]) + tuple(rewrite(a, template, name)
                                         for a in term[2:])
    if term[0] not in ("v", "c", "h"):
        return (term[0],) + tuple(rewrite(a, template, name)
                                 for a in term[1:])
    return term


def rewrite_all(progs, template, name):
    return [rewrite(p, template, name) for p in progs]


def dl(progs, lib, lam):
    return (sum(size(p) for p in progs)
            + lam * sum(size(d) for _n, _t, d in lib))


def learn_library(train_progs, max_abs, n_pairs, lam, seed):
    rng = random.Random(seed)
    lib = []
    progs = list(train_progs)
    cur = dl(progs, lib, lam)
    for step in range(max_abs):
        subs = []
        for pi, p in enumerate(progs):
            for s in subterms(p):
                if s[0] in ("add", "mul") or (s[0] == "lib" and s[1]):
                    subs.append((pi, s))
        if len(subs) < 2:
            break
        best = None
        for _ in range(n_pairs):
            (_, a), (_, b) = rng.sample(subs, 2)
            tpl = anti_unify(a, b)
            if tpl[0] == "h" or not holes(tpl):
                continue
            name = f"A{len(lib)}"
            new = rewrite_all(progs, tpl, name)
            if new == progs:
                continue
            newlib = lib + [(name, tpl, tpl)]
            val = dl(new, newlib, lam)
            if best is None or val < best[0]:
                best = (val, tpl, name, new)
        if best is None or best[0] >= cur - 1e-9:
            break
        cur, tpl, name, progs = best
        lib.append((name, tpl, tpl))
        print(f"  + {name} := {render(tpl)}   DL={cur:.1f}")
    return lib, progs, cur


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-abstractions", type=int, default=4)
    ap.add_argument("--pairs", type=int, default=400)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--grammar", default="polyvec",
                    choices=("polyvec", "polyzero"))
    ap.add_argument("--transfer-from", default=None,
                    choices=("polyvec", "polyzero"),
                    help="learn the library on the other grammar's train "
                         "programs and apply it to this grammar's held-out "
                         "programs")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()
    if args.grammar == "polyzero":
        import wild_polyzero as PZ
        tasks = [t for t in PZ.build_tasks()
                 if t["split"] in ("train", "val", "test_interp",
                                   "test_wild")]
        prog = polyzero_program
        train_progs = [p for t in tasks if t["split"] == "train"
                       for p in [prog(t)] if p is not None]
        hold_progs = [p for t in tasks if t["split"] in
                      ("test_interp", "test_wild")
                      for p in [prog(t)] if p is not None]
    else:
        tasks = [t for t in W.build_tasks() if t["split"] in
                 ("train", "val", "test_interp", "test_wild") and t.get("t0")]
        train_tasks = [t for t in tasks if t["split"] == "train"]
        hold_tasks = [t for t in tasks if t["split"] in
                      ("test_interp", "test_wild")]
        train_progs = [task_program(t)[0] for t in train_tasks] + \
                      [task_program(t)[1] for t in train_tasks]
        hold_progs = [task_program(t)[0] for t in hold_tasks] + \
                     [task_program(t)[1] for t in hold_tasks]
    base_train = dl(train_progs, [], args.lam)
    base_hold = dl(hold_progs, [], args.lam)
    print(f"train programs={len(train_progs)} DL={base_train:.1f} | "
          f"held-out programs={len(hold_progs)} DL={base_hold:.1f}")
    if args.transfer_from:
        if args.transfer_from == "polyzero":
            import wild_polyzero as PZ2
            src_tasks = [t for t in PZ2.build_tasks()
                         if t["split"] == "train"]
            src_progs = [p for t in src_tasks
                         for p in [polyzero_program(t)] if p is not None]
        else:
            src_tasks = [t for t in W.build_tasks()
                         if t["split"] == "train" and t.get("t0")]
            src_progs = [task_program(t)[0] for t in src_tasks] + \
                        [task_program(t)[1] for t in src_tasks]
        src_lib, _sp, _sd = learn_library(
            src_progs, args.max_abstractions, args.pairs, args.lam, args.seed)
        hold = list(hold_progs)
        for name, tpl, _d in src_lib:
            hold = rewrite_all(hold, tpl, name)
        use = {}
        for prog in hold:
            for s_ in subterms(prog):
                if s_[0] == "lib":
                    use[s_[1]] = use.get(s_[1], 0) + 1
        transferred = dl(hold, [], args.lam)
        print(f"cross-grammar transfer {args.transfer_from} -> "
              f"{args.grammar}: library={len(src_lib)} "
              f"held-out DL {base_hold:.1f} -> {transferred:.1f} "
              f"uses={use}")
        return 0
    lib, rewritten, cur_train = learn_library(
        train_progs, args.max_abstractions, args.pairs, args.lam, args.seed)
    # apply the learned library to held-out programs in order
    hold = list(hold_progs)
    for name, tpl, _d in lib:
        hold = rewrite_all(hold, tpl, name)
    cur_hold = dl(hold, lib, args.lam) - args.lam * sum(
        size(d) for _n, _t, d in lib)
    use = {}
    for prog in hold:
        for s_ in subterms(prog):
            if s_[0] == "lib":
                use[s_[1]] = use.get(s_[1], 0) + 1
    print(f"held-out abstraction uses: {use}")
    print(f"library size={len(lib)}  train DL {base_train:.1f} -> {cur_train:.1f}"
          f"  held-out program DL {base_hold:.1f} -> {cur_hold:.1f}"
          f"  ({100.0*(base_hold-cur_hold)/base_hold:.1f}% reduction)")
    out = {"library": [{"name": n, "template": render(t)} for n, t, _d in lib],
           "train_dl_before": base_train, "train_dl_after": cur_train,
           "holdout_dl_before": base_hold, "holdout_dl_after": cur_hold,
           "holdout_uses": use}
    if args.out_json:
        with open(args.out_json, "w") as fh:
            json.dump(out, fh, indent=1)
            fh.write("\n")
        print(f"wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
