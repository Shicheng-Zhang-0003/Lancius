#!/usr/bin/env python3
"""2MC5 contract gate: shared exact language, task audit and 4 exact checkers.

Runs without compiled helpers beyond the existing feature extractor.  Exit 0
iff every check passes.  Part of `make check-2mc` (and therefore CI).
"""

from __future__ import annotations

import os
import sys
from fractions import Fraction as F

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", ".."))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2MC", "2MC5",
                                "scripts"))
import lang5 as L  # noqa: E402

CHECKS = 0
FAILS = 0


def check(cond, what: str) -> None:
    global CHECKS, FAILS
    CHECKS += 1
    if not cond:
        FAILS += 1
        print(f"  FAIL: {what}")


EXPECTED_COUNTS = {
    ("poly_vector_create", "train"): 100,
    ("poly_vector_create", "val"): 50,
    ("poly_vector_create", "test_interp"): 160,
    ("poly_vector_create", "test_wild"): 204,
    ("poly_vector_create", "test_adversarial"): 31,
    ("poly_vector_zero", "train"): 32,
    ("poly_vector_zero", "val"): 16,
    ("poly_vector_zero", "test_interp"): 16,
    ("poly_vector_zero", "test_wild"): 32,
    ("poly_vector_value", "train"): 40,
    ("poly_vector_value", "val"): 18,
    ("poly_vector_value", "test_interp"): 24,
    ("poly_vector_value", "test_wild"): 40,
    ("matrix_spectrum", "train"): 20,
    ("matrix_spectrum", "val"): 9,
    ("matrix_spectrum", "test_interp"): 9,
    ("matrix_spectrum", "test_wild"): 20,
}


def language_and_tasks():
    print("[1/6] shared language: exact prefix evaluator")
    env = {"p": F(5), "q": F(2), "np": F(-5), "u": F(3, 4), "v": F(-2)}
    c = L.eval_prefix(["A0", "q", "np"], env, "poly")
    check(c == (F(0), F(2), F(-5)), f"A0(q,np) = 2t-5, got {c}")
    c = L.eval_prefix(["A1", "q", "np"], env, "poly")
    check(c == (F(2), F(-3), F(-5)), f"A1(q,np) = (2t-5)(1+t), got {c}")
    check(L.poly_at(c, F(5, 2)) == 0, "A1(q,np) vanishes at t0 = 5/2")
    check(L.eval_prefix(["add", "A0", "q", "np", "u"], env, "poly") ==
          (F(0), F(2), F(-17, 4)), "A0 + u exact constant")
    check(L.eval_prefix(["div", "1", "2"], env, "frac") == F(1, 2),
          "exact division")
    check(L.eval_prefix(["sqrt", "pow2", "add", "1", "2"], env,
                        "frac") == F(3), "exact square root 9 -> 3")
    check(L.eval_prefix(["sqrt", "div", "pow2", "add", "1", "2",
                         "pow2", "2"], env, "frac") == F(3, 2),
          "exact square root 9/4 -> 3/2")
    for bad, name in ((["div", "1", "0"], "division by zero"),
                      (["sqrt", "2"], "non-exact sqrt"),
                      (["sqrt", "sub", "0", "1"], "negative sqrt"),
                      (["add", "1"], "truncated"),
                      (["1", "2"], "trailing tokens"),
                      (["nope"], "unknown token"),
                      (["A0", "q", "np"], "A0 not allowed in frac mode")):
        try:
            L.eval_prefix(bad, env, "frac")
            ok = False
        except ValueError:
            ok = True
        check(ok, f"evaluator rejects: {name}")
    # Size guard: repeated squaring overflows 512 bits.
    big = ["2"]
    for _ in range(12):
        big = ["pow2"] + big
    try:
        L.eval_prefix(big, env, "frac")
        overflow_ok = False
    except ValueError:
        overflow_ok = True
    check(overflow_ok, "evaluator rejects oversized rationals")
    # Prefix splitter.
    check(L.split_prefix(["add", "1", "2", "mul", "0", "1"], 2, env, "frac") ==
          [["add", "1", "2"], ["mul", "0", "1"]], "prefix splitter two exprs")
    check(L.split_prefix(["add", "1"], 2, env, "frac") is None,
          "prefix splitter rejects short stream")
    check(L.split_prefix(["add", "1", "2", "3"], 2, env, "frac") is None,
          "prefix splitter rejects trailing token")

    print("[2/6] task registry: counts, prompts, splits, experts")
    tasks = L.build_all()
    counts = {}
    for t in tasks:
        counts[(t["grammar"], t["split"])] = \
            counts.get((t["grammar"], t["split"]), 0) + 1
    check(counts == EXPECTED_COUNTS, f"frozen task counts {counts}")
    bad_parse = [t["id"] for t in tasks if not t["parse_audit"]]
    check(not bad_parse, f"every task prompt parses back exactly ({bad_parse[:4]})")
    # No prompt text crosses a split within a grammar.
    leak = []
    for g in L.GRAMMARS:
        seen = {}
        for t in tasks:
            if t["grammar"] != g:
                continue
            seen.setdefault(t["prompt"], set()).add(t["split"])
        for p, sp in seen.items():
            if len(sp) > 1:
                leak.append((g, p, sorted(sp)))
    check(not leak, f"no prompt text crosses splits ({leak[:2]})")
    # G3/G4: strict spec-level disjointness and uniqueness (held-out groups,
    # unseen templates).  Inherited G1/G2 tasks keep the 2MC3 template x
    # parameter-group split (see README); they are not checked here.
    g34_specs, spec_cross, spec_dup = {}, [], []
    for t in tasks:
        if t["grammar"] not in ("poly_vector_value", "matrix_spectrum") \
                or t["spec"] is None:
            continue
        key = (t["grammar"],) + tuple(sorted(
            (k, str(v)) for k, v in t["spec"].items()))
        if key in g34_specs:
            if g34_specs[key] != t["split"]:
                spec_cross.append(key)
            else:
                spec_dup.append(key)
        else:
            g34_specs[key] = t["split"]
    check(not spec_cross, f"no G3/G4 spec in two splits ({spec_cross[:2]})")
    check(not spec_dup, f"each G3/G4 spec used by one task ({spec_dup[:2]})")
    check(all(t["group"] == "extrap" for t in tasks
              if t["grammar"] in ("poly_vector_value", "matrix_spectrum")
              and t["split"] == "test_wild"),
          "G3/G4 wild uses only the held-out extrap group")
    # Reject prompts fail closed on both new parsers.
    for g, prompts in L.REJECT_PROMPTS.items():
        parser = L.parse_prompt_g3 if g == "poly_vector_value" \
            else L.parse_prompt_g4
        for p in prompts:
            check(parser(p) is None, f"{g} rejects unsupported prompt: {p[:40]}")
    # Adversarial G1 tasks are marked expect_reject and have no t0/expert.
    adv = [t for t in tasks if t["grammar"] == "poly_vector_create" and
           t["split"] == "test_adversarial" and t.get("expect_reject")]
    check(len(adv) == 3 and all(t["spec"] is None and t["expert"] is None
                                for t in adv),
          "three fail-closed adversarial prompts have no spec or expert")
    # G2: spec stores only t0; the acceptable set is recomputed from the
    # prompt through the real extractor and must be exactly {t0}.
    bad_g2 = []
    for t in tasks:
        if t["grammar"] != "poly_vector_zero":
            continue
        params, acc = L.PZ.acceptable(t["prompt"])
        if params is None or set(acc or []) != {F(t["spec"]["t0"])}:
            bad_g2.append(t["id"])
    check(not bad_g2, f"G2 recomputed acceptable set is exactly {{t0}} ({bad_g2[:4]})")
    check(all(set(t["spec"].keys()) == {"t0"} for t in tasks
              if t["grammar"] == "poly_vector_zero"),
          "G2 spec stores only t0 (no cached acceptable set)")
    # Every declared expert program is accepted by its exact checker.
    n_exp, exp_bad = 0, []
    for t in tasks:
        if t.get("expert") is None:
            continue
        n_exp += 1
        ok, err = L.run_expert(t)
        if not ok:
            exp_bad.append((t["grammar"], t["id"], err))
    check(n_exp == 722, f"722 declared expert programs ({n_exp})")
    check(not exp_bad, f"every expert program is checker-accepted ({exp_bad[:4]})")


def checker_semantics():
    print("[3/6] exact checker semantics and independent oracles")
    # G1 uses the real 2MC contract checker.
    t0 = F(5, 2)
    base = {"grammar": "poly_vector_create",
            "spec": {"t0": "5/2", "distinct": 1}}
    d0 = {"grammar": "poly_vector_create",
          "spec": {"t0": "5/2", "distinct": 0}}
    c0 = (F(0), F(2), F(-5))
    c1 = (F(0), F(4), F(-10))
    c2 = (F(2), F(-3), F(-5))
    check(L.check_witness(base, (c0, c2)), "G1 valid non-proportional pair")
    check(not L.check_witness(base, (c0, c1)), "G1 proportional pair rejected d=1")
    check(L.check_witness(d0, (c0, c1)), "G1 proportional pair allowed d=0")
    check(not L.check_witness(base, ((F(0),) * 3, c2)), "G1 zero component rejected")
    check(not L.check_witness(base, ((F(0), F(1), F(0)), c2)),
          "G1 nonzero residual rejected")
    # G2 membership on a real task.
    tasks = L.build_all()
    g2 = next(t for t in tasks if t["grammar"] == "poly_vector_zero")
    _gp, g2_acc = L.PZ.acceptable(g2["prompt"])
    acc = next(iter(g2_acc))
    check(L.check_witness(g2, acc), "G2 acceptable root accepted")
    check(not L.check_witness(g2, acc + 1), "G2 non-root value rejected")

    # G3: direct spec oracle vs check_witness over a deterministic sweep.
    def oracle_g3(spec, w):
        a0, a1, a2, b0, b1, b2 = w[0] + w[1]
        tt = F(spec["t0"])
        if a0 == 0 and a1 == 0 and a2 == 0:
            return False
        if b0 == 0 and b1 == 0 and b2 == 0:
            return False
        if a0 * tt * tt + a1 * tt + a2 != F(spec["u"]):
            return False
        if b0 * tt * tt + b1 * tt + b2 != F(spec["v"]):
            return False
        if spec["distinct"]:
            nz0 = next((x for x in w[0] if x != 0), F(0))
            k = w[1][[i for i, x in enumerate(w[0]) if x != 0][0]] / nz0
            if all(y == k * x for x, y in zip(w[0], w[1])):
                return False
        return True

    ts = [F(1, 2), F(-3, 2), F(2)]
    us = [F(0), F(1), F(-2, 3)]
    coeffs = [(F(0), F(1), F(-1, 2)), (F(0), F(2), F(-1)),
              (F(1), F(0), F(-1)), (F(0), F(1), F(1)),
              (F(0), F(0), F(0)), (F(2), F(-1), F(-1))]
    # Build witnesses that hit the constraints: (a,b,c) -> c = value - a t^2 - b t.
    n_g3 = 0
    bad_g3 = 0
    for tt in ts:
        for u in us:
            for d in (0, 1):
                spec = {"t0": str(tt), "u": str(u), "v": str(u + 1),
                        "distinct": d}
                for a, b, _c in coeffs[:4]:
                    p0 = (a, b, u - a * tt * tt - b * tt)
                    for a2, b2, _c2 in coeffs[:4]:
                        p1 = (a2, b2, (u + 1) - a2 * tt * tt - b2 * tt)
                        w = (p0, p1)
                        n_g3 += 1
                        p0z = all(x == 0 for x in p0)
                        p1z = all(x == 0 for x in p1)
                        if not p0z and not p1z:
                            i = next(k for k, x in enumerate(p0) if x != 0)
                            k = p1[i] / p0[i]
                            prop = all(y == k * x for x, y in zip(p0, p1))
                        else:
                            prop = p0z and p1z
                        want = (not p0z and not p1z and
                                not (d and prop))
                        got = L.check_witness({"grammar": "poly_vector_value",
                                               "spec": spec}, w)
                        if got != want or got != oracle_g3(spec, w):
                            bad_g3 += 1
    check(n_g3 >= 100 and bad_g3 == 0,
          f"G3 checker agrees with direct oracle on {n_g3} witnesses")
    # G3 semantic rejects.
    g3 = {"grammar": "poly_vector_value",
          "spec": {"t0": "5/2", "u": "1", "v": "1", "distinct": 1}}
    good0 = (F(0), F(2), F(-4))
    good1 = (F(1), F(0), F(-21, 4))
    check(L.check_witness(g3, (good0, good1)), "G3 valid witness accepted")
    check(not L.check_witness(g3, ((F(0), F(0), F(0)), good1)),
          "G3 zero component rejected")
    check(not L.check_witness(g3, (good0, (F(0), F(2), F(-5)))),
          "G3 wrong q value rejected")
    check(not L.check_witness(g3, (good0, good0)),
          "G3 equal (proportional) components rejected d=1")
    g3d0 = {"grammar": "poly_vector_value",
            "spec": {"t0": "5/2", "u": "1", "v": "1", "distinct": 0}}
    check(L.check_witness(g3d0, (good0, good0)),
          "G3 equal components allowed d=0")

    # G4: direct oracle sweep + semantic rejects.
    def oracle_g4(spec, w):
        # Independent criterion: Cayley-Hamilton M*M - T*M + D*I == 0,
        # written out per entry (no direct trace/determinant comparison).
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

    vals = [F(-2), F(-1), F(1, 2), F(2), F(3)]
    n_g4, bad_g4 = 0, 0
    for tr in (F(0), F(1), F(5, 2)):
        for det in (F(1), F(-2), F(3, 4)):
            spec = {"trace": str(tr), "det": str(det)}
            for a in vals:
                for b in vals:
                    for c in vals:
                        d = tr - a
                        w = (a, b, c, d)
                        n_g4 += 1
                        if L.check_witness({"grammar": "matrix_spectrum",
                                            "spec": spec}, w) != \
                                oracle_g4(spec, w):
                            bad_g4 += 1
    check(n_g4 >= 100 and bad_g4 == 0,
          f"G4 checker agrees with direct oracle on {n_g4} witnesses")
    g4 = {"grammar": "matrix_spectrum", "spec": {"trace": "5", "det": "6"}}
    check(L.check_witness(g4, (F(0), F(1), F(-6), F(5))),
          "G4 companion matrix accepted")
    check(L.check_witness(g4, (F(1), F(1), F(-2), F(4))),
          "G4 general matrix with trace 5, det 6 accepted")
    check(not L.check_witness(g4, (F(0), F(0), F(-6), F(5))),
          "G4 zero off-diagonal entry rejected")
    check(not L.check_witness(g4, (F(2), F(1), F(-2), F(4))),
          "G4 wrong trace rejected")
    check(not L.check_witness(g4, (F(2), F(2), F(-2), F(3))),
          "G4 wrong determinant rejected")


def evaluate_program_paths():
    print("[4/6] program evaluation into witnesses")
    tasks = L.build_all()
    for g in ("poly_vector_create", "poly_vector_value", "matrix_spectrum"):
        t = next(x for x in tasks if x["grammar"] == g and
                 x.get("expert") is not None and x["split"] == "train")
        ok, w, err = L.evaluate_program(t, t["expert"])
        check(ok and w is not None and err is None,
              f"{g} expert evaluates to an accepted witness")
    # A syntactically valid but mathematically wrong program is rejected.
    g4 = next(x for x in tasks if x["grammar"] == "matrix_spectrum")
    ok, _w, _err = L.evaluate_program(g4, [["0"], ["1"], ["0"], ["tr"]])
    check(not ok, "G4 program with zero off-diagonal entry rejected")
    g3 = next(x for x in tasks if x["grammar"] == "poly_vector_value" and
              x["split"] == "train")
    env = {k: F(v) for k, v in g3["env"].items()}
    parts = L.split_prefix(["A0", "q", "np", "A0", "q", "np"], 2, env, "poly")
    ok, _w, _err = L.evaluate_program(g3, parts)
    check(not ok, "G3 program pair with zero-value components rejected "
          "(u,v nonzero task)")
    # Division by zero / non-exact sqrt inside a program fail closed.
    ok, _w, err = L.evaluate_program(
        {"grammar": "matrix_spectrum", "spec": g4["spec"],
         "env": g4["env"]}, [["0"], ["1"], ["div", "1", "0"], ["tr"]])
    check(not ok and err == "division by zero",
          "G4 program division by zero fails closed")


def policy5_plumbing():
    print("[5/6] policy5 state-MLP plumbing (teacher forcing, masks, rollout)")
    import policy5 as P
    tasks = L.build_all()
    rng = np.random.default_rng(0)
    for g in ("poly_vector_value", "matrix_spectrum"):
        t = next(x for x in tasks if x["grammar"] == g and
                 x["split"] == "train")
        gr = P.Grammar(t)
        st = P.teacher_states(gr, t["expert"])
        n_tok = sum(len(c) for c in t["expert"])
        check(st is not None and len(st) == n_tok,
              f"{g} teacher states cover every expert token ({n_tok})")
        ok_states = st is not None and all(
            len(x) == gr.nin and 0 <= a < len(gr.vocab) and bool(mask[a])
            for x, mask, a in st)
        check(ok_states,
              f"{g} teacher states have shape NIN={gr.nin} and target in mask")
        pol = P.PP.Policy(gr.nin, 64, len(gr.vocab), 3)
        res = P.rollout(pol, gr, rng)
        check(isinstance(res, tuple) and len(res) == 3 and
              isinstance(res[0], bool),
              f"{g} rollout returns (accepted, key, states)")
        ok_exp, err = L.run_expert(t)
        check(ok_exp and err is None, f"{g} expert accepted before teacher forcing")
    for g, tmpl in (("poly_vector_value", ("eval", "construct")),
                    ("matrix_spectrum", ("entries", "construct"))):
        w = [x for x in tasks if x["grammar"] == g and
             x["split"] == "test_wild"]
        check(len(w) > 0 and all(x["template"] in tmpl and
                                 x["group"] == "extrap" for x in w),
              f"{g} wild = unseen templates on held-out extrap group")
        tr_t = {x["template"] for x in tasks if x["grammar"] == g and
                x["split"] == "train"}
        check(not (set(tmpl) & tr_t), f"{g} wild templates unseen in train")


def n3_n4_n5_scripts():
    print("[6/6] N3 transformer, N4 library transfer, N5 round trip")
    import torch
    import transformer5 as T
    import library_transfer5 as LT
    import roundtrip5 as RT

    tasks = L.build_all()
    g34 = [t for t in tasks if t["grammar"] in
           ("poly_vector_value", "matrix_spectrum")]
    bad = [t["id"] for t in g34 if not T.verify_experts(t)]
    check(not bad, f"all declared expert forms (incl. two-seed) accepted ({bad[:4]})")
    torch.manual_seed(0)
    for g in ("poly_vector_value", "matrix_spectrum"):
        t = next(x for x in tasks if x["grammar"] == g and
                 x["split"] == "train")
        gr = T.Grammar5(t)
        maxlen = 1 + T.NCOMP[g] * T.MAXTOK + 2
        model = T.ProgTransformer(len(gr.vocab), maxlen=maxlen)
        model.eval()
        npar = T.count_params(model)
        check(300_000 <= npar <= 1_000_000,
              f"{g} transformer params in 0.3M-1.0M ({npar})")
        check(T.context_id(t) in (1, 2, 3),
              f"{g} context token id is a special prompt token")
        res = T.generate(model, [gr], np.random.default_rng(0), samples=2,
                         want_tokens=True)
        check(len(res) == 2 and all(r["task_idx"] == 0 for r in res),
              f"{g} generate returns the requested samples")
        xs, ys = T.teacher_batch([gr], np.random.default_rng(0), 1, False)
        check(len(xs) == 1 and len(xs[0]) == len(ys[0]) and
              all(0 <= y < len(gr.vocab) for y in ys[0]),
              f"{g} teacher batch targets are program token ids")
        check(all(0 <= v < T.NCTX + len(gr.vocab) for v in xs[0]),
              f"{g} teacher input ids are in the total vocabulary")
        resu = T.generate(model, [gr], np.random.default_rng(1), samples=8,
                          uniform=True)
        badw = [r for r in resu if r["accepted"] and (
            r["witness"] is None or not L.check_witness(t, r["witness"])
            or r["key"] != L.witness_key(g, r["witness"]))]
        check(not badw,
              f"{g} uniform samples: accepted implies checker witness and key")
        check(len(resu) == 8 and all(r["task_idx"] == 0 for r in resu),
              f"{g} uniform sampler returns 8 result records")
        st = T._init_state()
        al = T.allowed_indices(gr, st)
        check(bool(al) and all(
            T._step(st, gr.arity[gr.vocab[a]], gr.ncomp) is not None
            for a in al),
              f"{g} every initially allowed token gives a valid next state")
        done_st = [gr.ncomp, 0, 0, True, False]
        check(T.allowed_indices(gr, done_st) == [],
              f"{g} completed stream allows no further tokens")
    # N4 library engine: anti-unify, rewrite, description length.
    a = ("add", ("mul", ("c", F(2)), ("v",)), ("c", F(-3)))
    b = ("add", ("mul", ("c", F(5)), ("v",)), ("c", F(7)))
    tpl = LT.anti_unify(a, b)
    check(len(LT.holes(tpl)) == 2,
          "anti-unify finds two holes for A0(a,b)=a*t+b")
    cand = ("add", ("mul", ("c", F(11)), ("v",)), ("c", F(-13)))
    rw = LT.rewrite(cand, tpl, "A0")
    check(LT.t_size(rw) < LT.t_size(cand),
          "library rewrite reduces term size")
    check(LT.rewrite(rw, tpl, "A0") == rw,
          "library rewrite is idempotent (does not re-enter lib args)")
    # N5: checker and independent oracles agree; repair fixes wrong drafts.
    g3 = next(x for x in tasks if x["grammar"] == "poly_vector_value" and
              x["split"] == "test_wild")
    g4 = next(x for x in tasks if x["grammar"] == "matrix_spectrum" and
              x["split"] == "test_wild")
    for task in (g3, g4):
        g = task["grammar"]
        z = RT.zero_witness(g)
        ok, pen, orc = RT.check(task, z)
        check(not ok and not orc and pen > 0,
              f"{g} zero draft rejected by checker and oracle")
        fixed = RT.repair(task, z)
        check(bool(L.check_witness(task, fixed)) and RT.oracle(task, fixed),
              f"{g} declared symbolic repair of zero draft accepted by both")
        okk, wit, _ = L.evaluate_program(task, task["expert"])
        check(okk and RT.oracle(task, wit),
              f"{g} independent oracle accepts the declared expert witness")
    r3 = L.check_residual(g3, RT.zero_witness("poly_vector_value"))
    check(r3 == (-F(g3["spec"]["u"]), -F(g3["spec"]["v"])),
          "G3 check_residual returns (p0(t0)-u, p1(t0)-v)")
    r4 = L.check_residual(g4, RT.zero_witness("matrix_spectrum"))
    check(r4 == (-F(g4["spec"]["trace"]), -F(g4["spec"]["det"])),
          "G4 check_residual returns (a+d-T, ad-bc-D)")
    # Proportional distinct draft: residual 0, structural rejection, repaired.
    g3d = next(x for x in tasks if x["grammar"] == "poly_vector_value" and
               int(x["spec"]["distinct"]) == 1 and F(x["spec"]["u"]) != 0)
    sd = g3d["spec"]
    t0, u, v = F(sd["t0"]), F(sd["u"]), F(sd["v"])
    p0 = (F(0), F(1), u - t0)
    lam = v / u
    prop_draft = (p0, tuple(lam * x for x in p0))
    okp, penp, orcp = RT.check(g3d, prop_draft)
    check(not okp and not orcp and penp >= 1,
          "G3 proportional distinct draft rejected with structural penalty")
    fixedp = RT.repair(g3d, prop_draft)
    check(bool(L.check_witness(g3d, fixedp)) and RT.oracle(g3d, fixedp),
          "G3 proportional distinct draft repaired to an accepted witness")
    # G4 repair branch where a*(T-a)-D = 0 for the draft's a.
    g4k = next(x for x in tasks if x["grammar"] == "matrix_spectrum" and
               x["spec"]["trace"] == "-2" and x["spec"]["det"] == "1")
    kdraft = (F(-1), F(1), F(1), F(1))
    okk2, penk, orck = RT.check(g4k, kdraft)
    check(not okk2 and not orck and penk > 0, "G4 K=0 draft rejected")
    fixedk = RT.repair(g4k, kdraft)
    check(bool(L.check_witness(g4k, fixedk)) and RT.oracle(g4k, fixedk),
          "G4 K=0 branch repaired to an accepted witness")
    # Two-seed G4 forms stay distinct and accepted when D = -1 or -2.
    for det_s, expect_n in (("-1", 3), ("-2", 2)):
        fake = {"id": -1, "grammar": "matrix_spectrum", "split": "train",
                "template": "matrix", "group": "seen", "prompt": "synthetic",
                "spec": {"trace": "5", "det": det_s},
                "env": {"tr": "5", "det": det_s},
                "vocab": list(L.G4_VOCAB),
                "expert": [["0"], ["1"], ["sub", "0", "det"], ["tr"]],
                "expect_reject": False, "parse_audit": True}
        vs = T.expert_variants(fake)
        uniq = {tuple(tuple(c) for c in v) for v in vs}
        check(len(vs) == expect_n and len(uniq) == expect_n and
              T.verify_experts(fake),
              f"G4 expert forms distinct and accepted at det={det_s} ({expect_n})")
    cands3 = RT.grid_candidates("poly_vector_value", 16)
    rec = RT.run_task(g3, cands3, 16, 3)
    check(rec["final"] and rec["false_accept"] == 0 and
          rec["false_reject"] == 0,
          "N5 grid round trip on G3 wild: repair accepted, 0 oracle disagreements")


def main() -> int:
    language_and_tasks()
    checker_semantics()
    evaluate_program_paths()
    policy5_plumbing()
    n3_n4_n5_scripts()
    print(f"\n2MC5 CONTRACT GATE: {CHECKS} checks, {FAILS} failures")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
