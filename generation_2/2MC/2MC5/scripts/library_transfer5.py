#!/usr/bin/env python3
"""2MC5 N4: MDL library learning and cross-grammar transfer.

Uses one symbolic typed term language over the shared 2MC5 tokens:

  terms  ('v',) variable t | ('leaf', name) env leaf | ('c', Fraction)
         ('add', a, b) ('sub', a, b) ('mul', a, b) ('pow2', a)
         ('lib', name, args...) after rewriting

A library learner (mini DreamCoder, same algorithm as 2MC3 M5) anti-unifies
pairs of subterms over the source grammar's training programs and keeps an
abstraction only when it lowers the total description length (MDL):

  DL = sum_program size(rewrite(prog, library))
       + lam * sum_definition size(definition)

The learned tokens are then applied to held-out programs of a target
grammar.  Reported per direction: source library, source DL change, target
held-out DL before/after, percent reduction and abstraction uses.  A
direction with zero uses and 0.0% reduction is an explicit negative result.

Directions:
  g1 -> g3   poly_vector_create train -> poly_vector_value held-out
  g3 -> g1   poly_vector_value train  -> poly_vector_create held-out
  g1 -> g4   poly_vector_create train -> matrix_spectrum held-out (scalar)

Usage:
  python3 generation_2/2MC/2MC5/scripts/library_transfer5.py \\
      [--max-abstractions 4] [--pairs 400] [--lam 1.0] [--seed 1] \\
      [--out-json PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "generation_2", "2MC", "2MC3",
                                "scripts"))
import lang5 as L  # noqa: E402
import wild_common as W  # noqa: E402

ATOMIC = ("v", "c", "leaf", "h")


# ---------------------------------------------------------------- terms
def t_size(t):
    if t[0] in ATOMIC:
        return 1
    if t[0] == "lib":
        return 1 + sum(t_size(a) for a in t[2:])
    return 1 + sum(t_size(a) for a in t[1:])


def subterms(t):
    yield t
    if t[0] == "lib":
        for a in t[2:]:
            yield from subterms(a)
    elif t[0] not in ATOMIC:
        for a in t[1:]:
            yield from subterms(a)


def render(t):
    if t[0] == "v":
        return "t"
    if t[0] == "leaf":
        return str(t[1])
    if t[0] == "c":
        return str(t[1])
    if t[0] == "h":
        return f"${t[1]}"
    if t[0] == "lib":
        return f"{t[1]}({', '.join(render(a) for a in t[2:])})"
    if t[0] == "pow2":
        return f"({render(t[1])})^2"
    if t[0] == "add":
        return f"({render(t[1])} + {render(t[2])})"
    if t[0] == "sub":
        return f"({render(t[1])} - {render(t[2])})"
    if t[0] == "mul":
        return f"({render(t[1])} * {render(t[2])})"
    if t[0] == "div":
        return f"({render(t[1])} / {render(t[2])})"
    if t[0] == "sqrt":
        return f"sqrt({render(t[1])})"
    raise ValueError(t)


def anti_unify(a, b, memo=None):
    if memo is None:
        memo = {}
    key = (a, b)
    if key in memo:
        return memo[key]
    if a == b:
        memo[key] = a
        return a
    if (a[0] == b[0] and a[0] not in ATOMIC and len(a) == len(b)):
        if a[0] == "lib":
            if a[1] != b[1]:
                res = ("h", len({k for k in memo.values() if k[0] == "h"}))
            else:
                res = ("lib", a[1]) + tuple(
                    anti_unify(x, y, memo) for x, y in zip(a[2:], b[2:]))
        else:
            res = (a[0],) + tuple(anti_unify(x, y, memo)
                                  for x, y in zip(a[1:], b[1:]))
    else:
        res = ("h", len({k for k in memo.values() if k[0] == "h"}))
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
    if template[0] == "v":
        return bind
    if template[0] == "c":
        return bind if template[1] == term[1] else None
    if template[0] == "leaf":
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
    if term[0] not in ATOMIC:
        return (term[0],) + tuple(rewrite(a, template, name)
                                 for a in term[1:])
    return term


def rewrite_all(progs, template, name):
    return [rewrite(p, template, name) for p in progs]


def dl(progs, lib, lam):
    return (sum(t_size(p) for p in progs)
            + lam * sum(t_size(d) for _n, _t, d in lib))


def learn_library(train_progs, max_abs, n_pairs, lam, seed):
    rng = random.Random(seed)
    lib = []
    progs = list(train_progs)
    cur = dl(progs, lib, lam)
    trace = []
    for _step in range(max_abs):
        subs = []
        for pi, p in enumerate(progs):
            for s in subterms(p):
                if s[0] in ("add", "mul", "sub") or \
                        (s[0] == "lib" and s[1]):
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
        trace.append({"name": name,
                      "template": render(tpl), "dl_after": round(cur, 2)})
    return lib, progs, cur, trace


# ---------------------------------------------------------------- grammars
def a0_term():
    return ("add", ("mul", ("leaf", "q"), ("v",)), ("leaf", "np"))


def a1_term(a0):
    return ("mul", a0, ("add", ("c", 1), ("v",)))


def g1_programs(split):
    """poly_vector_create programs with their numeric constants (2MC3 M5)."""
    out = []
    for t in W.build_tasks():
        if t["split"] != split or t.get("t0") is None or \
                t.get("expect_reject"):
            continue
        p, q = t["p"], t["q"]
        p0 = ("add", ("mul", ("c", F(q)), ("v",)), ("c", F(-p)))
        p1 = ("mul", p0, ("add", ("c", F(1)), ("v",))) \
            if int(t["distinct"]) else p0
        out += [p0, p1]
    return out


def g3_programs(split):
    out = []
    for t in L.build_all():
        if t["grammar"] != "poly_vector_value" or t["split"] != split:
            continue
        p0 = ("add", a0_term(), ("leaf", "u"))
        p1 = ("add", a1_term(a0_term()) if int(t["spec"]["distinct"])
              else a0_term(), ("leaf", "v"))
        out += [p0, p1]
    return out


def g4_programs(split):
    out = []
    for t in L.build_all():
        if t["grammar"] != "matrix_spectrum" or t["split"] != split:
            continue
        out += [("c", 0), ("c", 1),
                ("sub", ("c", 0), ("leaf", "det")), ("leaf", "tr")]
    return out


SOURCES = {
    "g1": (g1_programs, ("train",), ("test_interp", "test_wild")),
    "g3": (g3_programs, ("train",), ("test_interp", "test_wild")),
    "g4": (g4_programs, ("train",), ("test_interp", "test_wild")),
}


def _load(key):
    fn, src_splits, hold_splits = SOURCES[key]
    src = [p for s in src_splits for p in fn(s)]
    hold = [p for s in hold_splits for p in fn(s)]
    return src, hold


def run_direction(src_key, tgt_key, args):
    src_progs, _ = _load(src_key)
    _, tgt_hold = _load(tgt_key)
    lib, _rp, cur_train, trace = learn_library(
        src_progs, args.max_abstractions, args.pairs, args.lam, args.seed)
    base_src = dl(src_progs, [], args.lam)
    base_hold = sum(t_size(p) for p in tgt_hold)
    hold = list(tgt_hold)
    for name, tpl, _d in lib:
        hold = rewrite_all(hold, tpl, name)
    after_hold = sum(t_size(p) for p in hold)
    uses = {}
    for prog in hold:
        for s in subterms(prog):
            if s[0] == "lib":
                uses[s[1]] = uses.get(s[1], 0) + 1
    red = (100.0 * (base_hold - after_hold) / base_hold) if base_hold else 0.0
    row = {
        "source": src_key, "target": tgt_key,
        "source_train_programs": len(src_progs),
        "source_dl_before": round(base_src, 2),
        "source_dl_after": round(cur_train, 2),
        "library": [{"name": n, "template": render(t)} for n, t, _d in lib],
        "library_trace": trace,
        "target_holdout_programs": len(tgt_hold),
        "target_dl_before": round(base_hold, 2),
        "target_dl_after": round(after_hold, 2),
        "target_dl_reduction_pct": round(red, 2),
        "target_uses": uses,
    }
    print(f"{src_key} -> {tgt_key}: lib={len(lib)} "
          f"({', '.join(n + ':=' + render(t) for n, t, _ in lib) or '-'}) "
          f"source DL {base_src:.1f}->{cur_train:.1f} | "
          f"target held-out DL {base_hold:.1f}->{after_hold:.1f} "
          f"({red:.1f}%) uses={uses}")
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-abstractions", type=int, default=4)
    ap.add_argument("--pairs", type=int, default=400)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()
    out = {"lam": args.lam, "seed": args.seed,
           "max_abstractions": args.max_abstractions,
           "directions": []}
    for src_key, tgt_key in (("g1", "g3"), ("g3", "g1"), ("g1", "g4"),
                             ("g1", "g1"), ("g3", "g3")):
        out["directions"].append(run_direction(src_key, tgt_key, args))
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
