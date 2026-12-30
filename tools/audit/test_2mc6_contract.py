#!/usr/bin/env python3
"""2MC6 contract gate: exact primitives, procedural case splits, models.

Checks the 2MC6 phase package (generation_2/2MC/2MC6): the Python mirror of
the central C exact-structure primitives against independent exact oracles,
the four procedural task families (strict group splits, huge-value wild,
label balance, spec disjointness), the residual games against the 2MC5
checkers, normal-form rank/unrank, and the trainer: it imports `train6`,
runs the deterministic seed-1 training once, and requires every threshold to
pass.  If `corpus_6/results.json` exists, every recorded field except
`wall_s` must match the fresh run (and the same for seed-2..5 artifacts).

Runs without compiled helpers.  Exit 0 iff every check passes.  Part of
`make check-2mc` and `make check`.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from fractions import Fraction as F

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", ".."))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2MC", "2MC6",
                                "scripts"))
import exact6 as E  # noqa: E402
import lang5 as L  # noqa: E402
import train6 as T  # noqa: E402

CHECKS = 0
FAILS = 0


def check(cond, what: str) -> None:
    global CHECKS, FAILS
    CHECKS += 1
    if not cond:
        FAILS += 1
        print(f"  FAIL: {what}")


def _is_sq(x: F) -> bool:
    if x < 0:
        return False
    return math.isqrt(x.numerator) ** 2 == x.numerator and \
        math.isqrt(x.denominator) ** 2 == x.denominator


# ------------------------------------------------------------ [1] quad
def quad_gates():
    print("[1/8] quadratic root cases: predicates, cases, certificates")
    mism = 0
    n = 0
    for a in (F(1), F(2), F(-1), F(1, 2), F(-3, 5)):
        for b in range(-3, 4):
            for c in range(-3, 4):
                n += 1
                bb, cc = F(b), F(c)
                D = bb * bb - 4 * a * cc
                want = 3 if D < 0 else (1 if D == 0 else
                                        (0 if _is_sq(D) else 2))
                pr = E.quad_predicates(a, bb, cc)
                wpr = [1 if D < 0 else 0, 1 if D == 0 else 0,
                       1 if (D > 0 and _is_sq(D)) else 0]
                if E.quad_case(a, bb, cc) != want or pr != wpr:
                    mism += 1
                cs, c1, c2 = E.quad_solve(a, bb, cc)
                if cs != want or not E.quad_check_cert(a, bb, cc, want, c1, c2):
                    mism += 1
    check(n >= 200 and mism == 0,
          f"quad case/solve/cert agree with independent oracle ({n} cases)")
    check(E.quad_predicates(F(1), F(0), F(1)) == [1, 0, 0],
          "Delta < 0 predicate row")
    check(E.quad_predicates(F(1), F(2), F(1)) == [0, 1, 0],
          "Delta == 0 predicate row")
    check(E.quad_predicates(F(1), F(3), F(2)) == [0, 0, 1],
          "square positive Delta predicate row")
    check(E.quad_predicates(F(1), F(0), F(-2)) == [0, 0, 0],
          "non-square positive Delta predicate row")
    try:
        E.quad_case(F(0), F(1), F(1))
        ok = False
    except ValueError:
        ok = True
    check(ok, "quad_case rejects a == 0")
    # certificate rejects
    a, b, c = F(1), F(-5), F(6)  # roots 2, 3
    cs, c1, c2 = E.quad_solve(a, b, c)
    check(cs == 0 and c1 == 2 and c2 == 3, "roots 2,3 ordered")
    check(not E.quad_check_cert(a, b, c, 1, c1, c2),
          "certificate rejects wrong case label")
    check(not E.quad_check_cert(a, b, c, 0, c1 + 1, c2),
          "certificate rejects wrong root")
    check(not E.quad_check_cert(a, b, c, 0, c1, c1),
          "certificate rejects equal root pair")
    # gate tree on all predicate patterns
    tasks = E.build_quad_tasks()
    by = T._split(tasks)
    tree = E.gate_fit([E.quad_predicates(t["spec"]["a"], t["spec"]["b"],
                                         t["spec"]["c"])
                       for t in by["train"]],
                      [t["label"] for t in by["train"]], 3, 4)
    check(E.gate_depth(tree) <= 4, "quad gate tree depth <= 4")
    check(E.gate_eval(tree, [1, 0, 0]) == E.QUAD_CASE_NONE and
          E.gate_eval(tree, [0, 1, 0]) == E.QUAD_CASE_DOUBLE and
          E.gate_eval(tree, [0, 0, 1]) == E.QUAD_CASE_RATIONAL and
          E.gate_eval(tree, [0, 0, 0]) == E.QUAD_CASE_IRRATIONAL,
          "fitted tree maps all four exact predicate patterns")
    acc = sum(1 for t in by["train"]
              if E.gate_eval(tree, E.quad_predicates(
                  t["spec"]["a"], t["spec"]["b"], t["spec"]["c"]))
              == t["label"])
    check(acc == len(by["train"]), f"tree exact on quad train ({acc})")


# -------------------------------------------------------- [2] support
def hermite_support():
    print("[2/8] Hermite support menu: predicates, mask, exact solve")
    check(E.hermite_predicates(F(0), F(3)) == [1, 0], "predicates t0 == 0")
    check(E.hermite_predicates(F(3), F(0)) == [1, 0], "predicates t1 == 0")
    check(E.hermite_predicates(F(2), F(-2)) == [0, 1],
          "predicates t0 + t1 == 0")
    check(E.hermite_predicates(F(2), F(3)) == [0, 0],
          "predicates generic")
    check(E.support_mask(F(0), F(3)) == 2, "zero edge: only T2_1 valid")
    check(E.support_mask(F(2), F(-2)) == 1, "opposite edge: only T2T valid")
    check(E.support_mask(F(2), F(3)) == 3, "generic: both supports valid")
    check(E.support_mask(F(2), F(2)) == 0, "equal points: no support")
    p = E.support_solve(F(2), F(3), F(1), F(5), E.SUPPORT_T2T)
    q = E.support_solve(F(2), F(3), F(1), F(5), E.SUPPORT_T2_1)
    check(p is not None and p[0] == 0 and
          E.poly_eval(p, F(2)) == 1 and E.poly_eval(p, F(3)) == 5,
          "T2T solve interpolates with c0 == 0")
    check(q is not None and q[1] == 0 and
          E.poly_eval(q, F(2)) == 1 and E.poly_eval(q, F(3)) == 5,
          "T2_1 solve interpolates with c1 == 0")
    check(E.support_solve(F(0), F(3), F(1), F(5), E.SUPPORT_T2T) is None,
          "invalid support T2T rejected at t0 == 0")
    check(E.support_solve(F(2), F(-2), F(1), F(5), E.SUPPORT_T2_1) is None,
          "invalid support T2_1 rejected at t0 + t1 == 0")
    check(E.support_solve(F(2), F(3), F(0), F(0), E.SUPPORT_T2T) is None,
          "zero interpolant rejected")
    # every task label picks a valid support with nonzero interpolant
    tasks = E.build_support_tasks()
    bad = 0
    masks = {}
    for t in tasks:
        sp = t["spec"]
        masks.setdefault(t["split"], set()).add(t["mask"])
        lab = t["label"]
        if not (t["mask"] & (1 << lab)) or E.support_solve(
                sp["t0"], sp["t1"], sp["u"], sp["v"], lab) is None:
            bad += 1
    check(bad == 0, "every support task has an exact valid preferred support")
    check(all({1, 2, 3} <= masks[s] for s in E.SPLIT_NAMES),
          "every split covers T2T-only, T2_1-only and both supports")


# ------------------------------------------------------ [3] generators
def generators():
    print("[3/8] generator-first: exact generators, symbolic verification")
    for kind in range(E.QUAD_GEN_KINDS):
        for r1, r2 in ((F(1, 2), F(-3)), (F(1), F(-1)), (F(0), F(3))):
            check(E.quad_gen_symbolic_verify(r1, r2, kind),
                  f"quad generator kind {kind} symbolic verify {r1},{r2}")
    check(E.quad_gen_expand(E.QUAD_GEN_SCALE, F(1), F(2), F(0)) is None,
          "scale generator excludes z == 0")
    check(E.quad_gen_expand(E.QUAD_GEN_MONIC, F(1), F(2)) ==
          (F(1), F(-3), F(2)), "monic generator coefficients")
    check(E.quad_gen_expand(E.QUAD_GEN_PRIMITIVE_INT, F(1, 2), F(-3)) ==
          (F(2), F(5), F(-3)), "primitive integer generator")
    for form in range(E.MAT_GEN_FORMS):
        check(E.mat_gen_valid(form, F(5), F(6)),
              f"matrix form {form} valid at D != 0")
    d0 = [f for f in range(E.MAT_GEN_FORMS)
          if E.mat_gen_valid(f, F(3), F(0))]
    check(d0 == [E.MAT_GEN_AFFINE, E.MAT_GEN_CONJ],
          "only affine/conj valid at D == 0")
    check(E.mat_gen_expand(E.MAT_GEN_COMPANION, F(5), F(6)) ==
          (F(0), F(-6), F(1), F(5)), "companion expansion")
    check(E.mat_gen_expand(E.MAT_GEN_TRANSPOSE, F(5), F(6)) ==
          (F(0), F(1), F(-6), F(5)), "transpose expansion")
    check(E.mat_gen_expand(E.MAT_GEN_SCALED, F(5), F(6)) ==
          (F(0), F(2), F(-3), F(5)), "scaled expansion")
    check(E.mat_gen_expand(E.MAT_GEN_COMPANION, F(5), F(0)) is None,
          "companion expansion fails closed at D == 0")
    check(E.mat_gen_expand(E.MAT_GEN_AFFINE, F(5), F(6),
                           (F(2), F(0))) is None,
          "affine generator excludes b == 0")
    check(E.mat_gen_expand(E.MAT_GEN_AFFINE, F(5), F(6),
                           (F(2), F(1))) is None,
          "affine generator excludes K == 0 (a(T-a) == D)")
    check(E.mat_accept(F(5), F(6), (F(0), F(1), F(-6), F(5))) and
          E.mat_accept(F(5), F(6), (F(1), F(1), F(-2), F(4))) and
          not E.mat_accept(F(5), F(6), (F(0), F(0), F(-6), F(5))) and
          not E.mat_accept(F(5), F(6), (F(2), F(1), F(-2), F(4))),
          "matrix acceptance exact semantics")
    samples = 0
    for form in range(E.MAT_GEN_FORMS):
        import random
        rng = random.Random(0x900 + form)
        for _ in range(8):
            m = E.mat_gen_sample(form, F(5), F(6), rng, max_tries=64)
            if m is None or not E.mat_accept(F(5), F(6), m):
                samples += 1
    check(samples == 0, "all five matrix generator forms sample accepted")


# ------------------------------------------------------ [4] projection
def projections():
    print("[4/8] exact projection layers: residual, fixed point, matrix")
    r1, r2 = F(1), F(2)
    monic = E.quad_from_roots(r1, r2)
    check(E.quad_scaled_badness(r1, r2, monic) == 0,
          "monic polynomial residual is 0")
    check(E.quad_scaled_badness(r1, r2, (F(1), F(0), F(0))) == 2,
          "wrong polynomial residual counts both violated coefficients")
    check(E.quad_scaled_badness(r1, r2, (F(0), F(5), F(5))) == 3,
          "zero leading coefficient adds the A == 0 violation")
    x = (F(2), F(0), F(0))
    p = E.quad_project(r1, r2, x)
    check(p == (F(2), F(-6), F(4)) and
          E.quad_scaled_badness(r1, r2, p) == 0,
          "projection lands on A*(1, -sum, prod); A preserved")
    check(E.quad_project(r1, r2, (F(0), F(5), F(5)))[0] == 1,
          "zero leading coefficient is projected to A == 1")
    import random
    rng = random.Random(5)

    def draft(t):
        return tuple(F(rng.randrange(-9, 10), 1 + rng.randrange(0, 3))
                     for _ in range(3))
    checked, ok = E.projection_check_idempotent(
        lambda y: E.quad_project(r1, r2, y), draft, 200,
        residual=lambda y: E.quad_scaled_badness(r1, r2, y))
    check(checked == 200 and ok,
          "quad projection residual 0 and P(P(x)) == P(x) on 200 drafts")
    bad_checked, bad_ok = E.projection_check_idempotent(
        lambda y: (F(9), F(9), F(9)), draft, 5,
        residual=lambda y: E.quad_scaled_badness(r1, r2, y))
    check(bad_checked == 0 and not bad_ok,
          "idempotence check rejects a fixed point with nonzero residual")
    # matrix projection: exact repair, K == 0 branch, idempotence
    T, D = F(5), F(6)
    m = E.mat_project(T, D, (F(2), F(0), F(0), F(0)))
    check(E.mat_spectrum_badness(T, D, m) == 0 and
          E.mat_project(T, D, m) == m,
          "matrix projection fixes trace/det/zeros and is idempotent")
    k0 = E.mat_project(T, D, (F(2), F(1), F(0), F(3)))
    check(E.mat_spectrum_badness(T, D, k0) == 0,
          "matrix projection K == 0 branch finds a valid a")
    bad = sum(1 for _ in range(64)
              if E.mat_spectrum_badness(
                  T, D, E.mat_project(
                      T, D, tuple(F(rng.randrange(-9, 10),
                                    1 + rng.randrange(0, 3))
                                  for _ in range(4)))) != 0)
    check(bad == 0, "matrix projection residual 0 on 64 random drafts")
    hrng = random.Random(91)
    Th, Dh = F(10000019, 7), F(-1000000007, 13)
    huge_bad = 0
    for _ in range(64):
        m = tuple(F(hrng.randrange(-10 ** 9, 10 ** 9),
                    1 + hrng.randrange(0, 97)) for _ in range(4))
        p = E.mat_project(Th, Dh, m)
        if (E.mat_spectrum_badness(Th, Dh, p) != 0 or
                E.mat_project(Th, Dh, p) != p):
            huge_bad += 1
    check(huge_bad == 0,
          "huge-invariant matrix projection residual 0 and idempotent (64)")


# ---------------------------------------------------------- [5] orbit
def orbits():
    print("[5/8] orbit space: invariants, canonical, section, conjugator")
    M = (F(1), F(2), F(3), F(4))
    T, D, sc = E.mat_invariants(M)
    check(T == 5 and D == -2 and not sc, "invariants trace/det/scalar flag")
    C = E.mat_canonical(M)
    check(C == (F(0), F(2), F(1), F(5)), "companion canonical form")
    check(E.mat_same_orbit(M, C) and
          E.mat_canonical(C) == C and
          not E.mat_same_orbit(M, (F(9), F(0), F(0), F(9))),
          "same-orbit relation is canonical-form equality")
    P, is_s = E.mat_conjugator(M)
    check(not is_s and P is not None and E.mat_det(P) != 0,
          "non-scalar matrix has an invertible conjugator")
    check(E.mat_conjugate(P, C) == M,
          "conjugator satisfies P * C * P^-1 == M")
    C2 = E.mat_mul(C, C)
    lhs = (C2[0] - T * C[0] + D, C2[1] - T * C[1],
           C2[2] - T * C[2], C2[3] - T * C[3] + D)
    check(lhs == (0, 0, 0, 0), "canonical form satisfies Cayley-Hamilton")
    W = E.mat_orbit_section(C, (F(1), F(1), F(0), F(1)))
    check(W is not None and E.mat_same_orbit(M, W) and W != M,
          "orbit section gives a distinct in-orbit witness")
    check(E.mat_orbit_section(C, (F(1), F(1), F(1), F(1))) is None,
          "orbit section rejects singular group element")
    S = (F(7), F(0), F(0), F(7))
    P, is_s = E.mat_conjugator(S)
    check(is_s and P == (F(1), F(0), F(0), F(1)) and
          E.mat_canonical(S) == S and E.mat_orbit_type(S) == 0,
          "scalar matrix: identity conjugator and scalar orbit type")
    check(E.mat_orbit_type((F(0), F(1), F(-6), F(5))) == 1,
          "orbit type 1: distinct rational eigenvalues")
    check(E.mat_orbit_type((F(2), F(1), F(0), F(2))) == 2,
          "orbit type 2: repeated eigenvalue (non-scalar Jordan)")
    check(E.mat_orbit_type((F(0), F(1), F(-1), F(1))) == 3,
          "orbit type 3: non-square positive discriminant")
    check(E.mat_orbit_type((F(0), F(-5), F(1), F(0))) == 3,
          "orbit type 3: negative discriminant")
    p = (F(2), F(-3), F(-5))
    can = E.quad_canonical(p)
    check(can == (F(1), F(-3, 2), F(-5, 2)) and
          E.quad_canonical(tuple(7 * x for x in p)) == can,
          "quad scaling canonical code is scale invariant")
    try:
        E.quad_canonical((F(0), F(1), F(1)))
        ok = False
    except ValueError:
        ok = True
    check(ok, "quad canonical rejects A == 0")
    sec = E.quad_section(can, F(3, 2))
    check(sec == (F(3, 2), F(-9, 4), F(-15, 4)) and
          E.quad_same_orbit(p, sec) and
          E.quad_same_orbit(sec, (F(4), F(-6), F(-10))) and
          not E.quad_same_orbit(p, (F(1), F(0), F(0))) and
          E.quad_section(can, F(0)) is None and
          not E.quad_same_orbit((F(0), F(1), F(2)), (F(0), F(2), F(4))),
          "quadratic section and orbit equality follow the C contract")


# --------------------------------------------------------- [6] games
def games():
    print("[6/8] residual games: penalty, moves, dense reward, oracle")
    g = E.G3Game(F(1, 2), F(1), F(2), 1)
    z = (F(0),) * 6
    check(g.penalty(z) == 4, "G3 zero state penalty is 4")
    p = (F(1), F(1), F(0))
    q = (F(1), F(0), F(0))
    # p(t) = t+1 -> p(1/2)=3/2 != 1; q(t)=1 -> q(1/2)=1 != 2
    check(g.penalty(p + q) == 2, "G3 wrong-value state penalty")
    mv, rw = g.expert_move(z)
    check(mv == E.G3_MOVE_FIX_ZERO and rw == 4,
          "G3 expert move from zero state is the max-reward move")
    nxt, r = g.reward(z, mv)
    check(nxt is not None and g.penalty(nxt) == 0 and r == 4,
          "G3 FIX_ZERO turns the zero state exact with reward 4")
    # proportional distinct pair with correct values: q = 2p
    p = (F(1) - F(1, 2), F(1), F(0))
    q = tuple(2 * x for x in p)
    st = p + q
    check(g.penalty(st) == 1, "G3 proportional distinct pair penalty is 1")
    nxt, r = g.reward(st, E.G3_MOVE_BREAK_PROP1)
    check(nxt is not None and g.penalty(nxt) == 0 and r == 1,
          "G3 BREAK_PROP1 repairs proportional pair, reward 1")
    check(g.reward(st, E.G3_MOVE_BREAK_PROP2)[0] is not None,
          "G3 BREAK_PROP2 also applicable")
    nxt, r = g.reward(z, E.G3_MOVE_FIX_ZERO)
    check(nxt is not None and g.penalty(nxt) == 0,
          "G3 FIX_ZERO replaces zero components")
    check(g.reward((nxt[0], F(1), F(0), nxt[3], F(1), F(0)),
                   E.G3_MOVE_FIX_VALUES)[0] is None,
          "G3 FIX_VALUES is a no-op on an exact state")
    # G4
    h = E.G4Game(F(5), F(6))
    z4 = (F(0),) * 4
    check(h.penalty(z4) == 4, "G4 zero state penalty is 4")
    nxt, r = h.reward((F(0), F(1), F(0), F(5)), E.G4_MOVE_FIX_DET)
    check(nxt == (F(0), F(1), F(-6), F(5)) and h.penalty(nxt) == 0 and r == 2,
          "G4 FIX_DET repairs determinant and c, reward 2")
    nxt, r = h.reward((F(1), F(1), F(1), F(1)), E.G4_MOVE_FIX_TRACE)
    check(nxt is not None and nxt[0] + nxt[3] == 5 and r == 1,
          "G4 FIX_TRACE sets d = T - a, reward 1")
    nxt, r = h.reward(z4, E.G4_MOVE_ENSURE_NONZERO)
    check(nxt == (F(0), F(1), F(1), F(0)) and h.penalty(nxt) == 2 and r == 2,
          "G4 ENSURE_NONZERO makes b, c nonzero, reward 2")
    h0 = E.G4Game(F(7), F(0))
    nxt, r = h0.reward(z4, E.G4_MOVE_FIX_DET)
    check(nxt is not None and h0.penalty(nxt) == 0,
          "G4 D == 0 game is accepted after FIX_DET")
    # reward telescoping on random exact states
    import random
    rng = random.Random(77)
    tele = bad = 0
    for _ in range(80):
        state = tuple(F(rng.randrange(-5, 6), 1 + rng.randrange(0, 3))
                      for _ in range(6))
        cur = state
        start_pen = g.penalty(cur)
        total = 0
        for _ in range(6):
            mv, _rw = g.expert_move(cur)
            if mv is None:
                break
            nxt, r = g.reward(cur, mv)
            if nxt is None:
                bad += 1
                break
            if r != g.penalty(cur) - g.penalty(nxt):
                bad += 1
            total += r
            cur = nxt
        if total != start_pen - g.penalty(cur):
            tele += 1
    check(bad == 0 and tele == 0,
          "G3 dense reward telescopes to exact penalty drop")
    tele4 = bad4 = 0
    for _ in range(80):
        state = tuple(F(rng.randrange(-5, 6), 1 + rng.randrange(0, 3))
                      for _ in range(4))
        cur = state
        start_pen = h.penalty(cur)
        total = 0
        for _ in range(6):
            mv, _rw = h.expert_move(cur)
            if mv is None:
                break
            nxt, r = h.reward(cur, mv)
            if nxt is None:
                bad4 += 1
                break
            if r != h.penalty(cur) - h.penalty(nxt):
                bad4 += 1
            total += r
            cur = nxt
        if total != start_pen - h.penalty(cur):
            tele4 += 1
    check(bad4 == 0 and tele4 == 0,
          "G4 dense reward telescopes to exact penalty drop")
    # acceptance equivalence with the independent 2MC5 checker
    g3_task = E.g3_task_like(F(1, 2), F(1), F(2), 1)
    g4_task = E.g4_task_like(F(5), F(6))
    mism3 = mism4 = 0
    for _ in range(120):
        s = tuple(F(rng.randrange(-4, 5), 1 + rng.randrange(0, 3))
                  for _ in range(6))
        w = (tuple(reversed(s[:3])), tuple(reversed(s[3:])))
        if (g.penalty(s) == 0) != L.check_witness(g3_task, w):
            mism3 += 1
    for _ in range(120):
        s = tuple(F(rng.randrange(-4, 5), 1 + rng.randrange(0, 3))
                  for _ in range(4))
        if (h.penalty(s) == 0) != L.check_witness(g4_task, s):
            mism4 += 1
    check(mism3 == 0 and mism4 == 0,
          "G3/G4 game acceptance agrees with 2MC5 checker (0 false accepts)")


# ----------------------------------------------------- [7] normal form
def normal_form():
    print("[7/8] unique normal form: codes, rank/unrank, canonical")
    vals = [F(0), F(1), F(-1), F(1, 2), F(-3, 7), F(1000000007, 999983),
            F(-99991, 7)]
    check(all(E.rat_decode(E.rat_encode(v)) == v for v in vals),
          "rational encode/decode roundtrip")
    codes = [E.rat_encode(v) for v in vals]
    check(len(set(codes)) == len(codes) and all(c >= 0 for c in codes),
          "rational encoding is injective and nonnegative")
    check(E.cantor_pair(0, 0) == 0 and E.cantor_unpair(0) == (0, 0),
          "Cantor pair/unpair zero")
    for a, b in ((1, 0), (0, 1), (7, 3), (100, 250)):
        check(E.cantor_unpair(E.cantor_pair(a, b)) == (a, b),
              f"Cantor roundtrip {a},{b}")
    check(E.roots_normalize(F(2), F(-1)) == (F(-1), F(2)),
          "root normalization sorts")
    monic = E.quad_from_roots(F(2), F(-1))
    check(monic == (F(1), F(-1), F(-2)) and
          all(monic[0] * t * t + monic[1] * t + monic[2] == 0
              for t in (F(2), F(-1))),
          "quad_from_roots is monic with the two roots")
    check(E.roots_rank(F(2), F(-1)) == E.roots_rank(F(-1), F(2)),
          "root rank is symmetric")
    rk = E.roots_rank(F(2), F(-1))
    check(E.roots_unrank(rk) == (F(-1), F(2)),
          "unrank(rank(r1,r2)) is the sorted root pair")
    pairs = passed = 0
    ranks = set()
    for i in range(len(T.NF_GRID)):
        for j in range(i, len(T.NF_GRID)):
            pairs += 1
            r1, r2 = T.NF_GRID[i], T.NF_GRID[j]
            r = E.roots_rank(r1, r2)
            back = E.roots_unrank(r)
            m = E.quad_from_roots(r1, r2)
            if (r not in ranks and back == (r1, r2) and
                    E.quad_from_roots(*back) == m and
                    E.quad_canonical(tuple(3 * x for x in m)) == m):
                ranks.add(r)
                passed += 1
    check(pairs >= 100 and passed == pairs,
          f"normal-form grid pairs injective and canonical ({pairs})")


# --------------------------------------- [8] tasks, splits, and models
EXPECTED_COUNTS = {
    ("quad_root_case", "train"): 480, ("quad_root_case", "val"): 160,
    ("quad_root_case", "test_interp"): 240,
    ("quad_root_case", "test_wild"): 160,
    ("hermite_support", "train"): 192, ("hermite_support", "val"): 64,
    ("hermite_support", "test_interp"): 64,
    ("hermite_support", "test_wild"): 128,
    ("matrix_orbit", "train"): 192, ("matrix_orbit", "val"): 64,
    ("matrix_orbit", "test_interp"): 64,
    ("matrix_orbit", "test_wild"): 128,
    ("gen_form", "train"): 128, ("gen_form", "val"): 48,
    ("gen_form", "test_interp"): 48, ("gen_form", "test_wild"): 96,
}


def tasks_and_models():
    print("[8/8] task registry, strict splits, trained model results")
    tasks = E.build_all()
    counts = {}
    for t in tasks:
        counts[(t["grammar"], t["split"])] = \
            counts.get((t["grammar"], t["split"]), 0) + 1
    check(counts == EXPECTED_COUNTS,
          f"frozen procedural task counts ({len(tasks)} tasks)")
    check(all(t["group"] == "extrap" for t in tasks
              if t["split"] == "test_wild"),
          "all wild tasks use the held-out extrap group")
    # spec-level uniqueness and label correctness
    seen, cross, dup, badlab = {}, [], [], []
    for t in tasks:
        g = t["grammar"]
        sp = t["spec"]
        if g == "quad_root_case":
            key = (g, sp["a"], sp["b"], sp["c"])
            if E.quad_case(sp["a"], sp["b"], sp["c"]) != t["label"]:
                badlab.append(t)
        elif g == "hermite_support":
            key = (g, sp["t0"], sp["t1"], sp["u"], sp["v"])
            if not (t["mask"] & (1 << t["label"])):
                badlab.append(t)
        elif g == "matrix_orbit":
            key = (g,) + sp["m"]
            if E.mat_orbit_type(sp["m"]) != t["label"]:
                badlab.append(t)
        else:
            key = (g, sp["T"], sp["D"])
            if not E.mat_gen_valid(t["label"], sp["T"], sp["D"]):
                badlab.append(t)
        if key in seen:
            if seen[key] != t["split"]:
                cross.append(key)
            else:
                dup.append(key)
        seen[key] = t["split"]
    check(not cross and not dup,
          "no task parameter spec crosses splits or repeats")
    # residual-game registry: train and wild specs are disjoint, no repeats
    rspecs = E.residual_specs()
    check(len(rspecs) == len(E.G3_RESIDUAL_TRAIN) +
          len(E.G3_RESIDUAL_WILD) + len(E.G4_RESIDUAL_TRAIN) +
          len(E.G4_RESIDUAL_WILD),
          "residual registry lists every game task once")
    rseen, rdup = {}, []
    for t in rspecs:
        key = (t["grammar"], tuple(sorted(t["spec"].items())))
        if key in rseen:
            rdup.append(key)
        rseen[key] = t["split"]
    rtrain = {k for k, v in rseen.items() if v == "train"}
    rwild = {k for k, v in rseen.items() if v == "test_wild"}
    check(not rdup and rtrain and rwild,
          "residual game specs do not repeat across splits")
    check(not (rtrain & rwild),
          "residual wild specs are disjoint from train specs")
    check(not badlab, f"every task label matches its exact oracle "
                      f"({len(badlab)} bad)")
    # label balance per split
    for split in E.SPLIT_NAMES:
        qc = {}
        for t in tasks:
            if t["grammar"] == "quad_root_case" and t["split"] == split:
                qc[t["label"]] = qc.get(t["label"], 0) + 1
        check(len(qc) == 4 and len(set(qc.values())) == 1,
              f"quad classes balanced in {split} ({qc})")
        oc = {}
        for t in tasks:
            if t["grammar"] == "matrix_orbit" and t["split"] == split:
                oc[t["label"]] = oc.get(t["label"], 0) + 1
        check(len(oc) == 4 and len(set(oc.values())) == 1,
              f"orbit types balanced in {split} ({oc})")
        gc = {}
        for t in tasks:
            if t["grammar"] == "gen_form" and t["split"] == split:
                gc[t["label"]] = gc.get(t["label"], 0) + 1
        check(len(gc) == 2 and len(set(gc.values())) == 1,
              f"gen_form D == 0 / D != 0 balanced in {split} ({gc})")
    # huge-value wild: check max numerator magnitudes
    def max_abs(grammar, getter):
        best = 0
        for t in tasks:
            if t["grammar"] != grammar or t["split"] != "test_wild":
                continue
            for v in getter(t):
                best = max(best, abs(v.numerator))
        return best
    check(max_abs("quad_root_case",
                  lambda t: [t["spec"]["a"], t["spec"]["b"],
                             t["spec"]["c"]]) > 10 ** 9,
          "quad wild coefficients are huge")
    check(max_abs("hermite_support",
                  lambda t: [t["spec"]["t0"], t["spec"]["t1"]]) > 10 ** 8,
          "support wild points are huge")
    check(max_abs("matrix_orbit",
                  lambda t: list(t["spec"]["m"])) > 10 ** 8,
          "orbit wild matrices are huge")
    check(max_abs("gen_form",
                  lambda t: [t["spec"]["T"], t["spec"]["D"]]) > 10 ** 6,
          "gen_form wild invariants are huge")
    # 2MC5 tasks that feed the generator experiment are unchanged
    all5 = L.build_all()
    check(len(all5) == 821, f"2MC5 task registry unchanged ({len(all5)})")
    # train6 plumbing + full deterministic seed-1 run
    tiny, l0, l1 = T.train_mlp(T.np.asarray([[0.0], [1.0]]),
                               T.np.asarray([[0.0], [1.0]]), 1, 4, 1,
                               40, 0.05, 3)
    check(math.isfinite(l0) and math.isfinite(l1) and l1 < l0,
          "train6 MLP trainer reduces a tiny regression loss")
    res = T.run_all(1)
    fails = T.evaluate_thresholds(res)
    check(not fails, f"seed-1 training passes all thresholds ({fails[:3]})")
    q = res["quad_root_case"]
    check(all(v == 1.0 for v in q["gate"]["accuracy"].values()),
          "quad gate tree exact on every split")
    check(q["mlp_baseline"]["accuracy"]["test_wild"] < 0.8,
          "quad float MLP baseline degrades on wild huge inputs")
    check(len(q["heldout_cases"]) == 4 and
          all(c["recall"] < 0.5 for c in q["heldout_cases"]),
          "no held-out root case is invented by the predicate tree")
    check(sum(sum(r) for r in q["mlp_baseline"]["confusion_wild"]) ==
          EXPECTED_COUNTS[("quad_root_case", "test_wild")],
          "quad wild confusion matrix covers every wild task")
    s = res["hermite_support"]
    check(all(v == 1.0 for v in s["gate"]["valid_rate"].values()),
          "support selector valid on every split")
    check(s["gate"]["by_mask"] == {"T2T_only": [112, 112],
                                   "T2_1_only": [112, 112],
                                   "both": [224, 224]},
          "support gate valid by mask (112/112, 112/112, 224/224)")
    check([v[1] for v in s["mlp_baseline"]["by_mask"].values()] ==
          [112, 112, 224],
          "support MLP by-mask totals match the task registry")
    g = res["generator_first"]
    check(g["quad_samples_accepted"] == g["quad_samples_total"] and
          g["matrix_samples_accepted"] == g["matrix_samples_total"],
          "generator library samples all accepted")
    check(g["gen_form"]["sampler"]["by_regime"] ==
          {"D0": [1280, 1280], "Dnz": [1280, 1280]},
          "gen_form sampler accepted by regime (D == 0 and D != 0)")
    for grammar in ("g3", "g4"):
        w = g["g3_g4_policy"][grammar]["splits"]["test_wild"]
        check(w["accepted"] == w["samples"] and w["mean_unique"] >= 2.0,
              f"{grammar} generator wild: 100% accepted, >= 2 unique/prompt")
    p = res["projection"]
    check(len(p["layers"]) == 4 and
          all(lay["post_valid_train"] == p["n_train"] and
              lay["post_valid_test"] == p["n_test"] for lay in p["layers"]),
          "projection stack (4 layers) valid on every layer")
    check(p["idempotent_ok"] and p["idempotent_checked"] == 400,
          "projection idempotence 400/400")
    check(p["matrix_valid"] == 256 and p["matrix_idempotent"] == 256 and
          p["matrix_huge_valid"] == 64 and
          p["matrix_huge_idempotent"] == 64,
          "matrix projection valid+idempotent 256/256 and huge 64/64")
    o = res["orbit_space"]
    check(all(v == 1.0 for v in o["gate"]["accuracy"].values()) and
          o["certificates"]["ok"] == o["certificates"]["total"],
          "orbit gate exact and every certificate verified")
    check(o["mlp_baseline"]["accuracy"]["test_wild"] < 0.8,
          "orbit float MLP baseline degrades on wild huge matrices")
    check(sum(sum(row) for row in o["mlp_baseline"]["confusion_wild"]) ==
          EXPECTED_COUNTS[("matrix_orbit", "test_wild")],
          "orbit wild confusion matrix covers every wild task")
    r = res["residual_descent"]
    check(r["g3_policy"]["solved"] == r["g3_policy"]["total"] and
          r["g4_policy"]["solved"] == r["g4_policy"]["total"],
          "residual policies solve all wild rollouts")
    check(r["g4_policy"]["mean_steps"] < r["g4_random"]["mean_steps"],
          "G4 residual policy uses fewer steps than random moves")
    check(r["g3_policy"]["mean_steps"] <= 2.0 and
          r["g4_policy"]["mean_steps"] <= 2.0,
          "residual policies mean steps <= 2.0 on wild")
    check(r["g3_policy"]["total"] == r["g3_random"]["total"] == 90 and
          r["g4_policy"]["total"] == r["g4_random"]["total"] == 120,
          "residual wild rollout totals (G3 90, G4 120)")
    check(r["train_action_accuracy"]["g3"] >= 0.95 and
          r["train_action_accuracy"]["g4"] >= 0.95,
          "residual policies reproduce the expert move on train states")
    # residual wild tasks are held out: disjoint full specs from train
    rsp = E.residual_specs()
    tr = {(t["grammar"], tuple(sorted(t["spec"].items())))
          for t in rsp if t["split"] == "train"}
    wl = {(t["grammar"], tuple(sorted(t["spec"].items())))
          for t in rsp if t["split"] == "test_wild"}
    check(tr and wl and not (tr & wl),
          "residual wild specs are disjoint from train specs")
    check(all(r[k]["false_accepts"] == 0 and r[k]["false_rejects"] == 0
              for k in ("g3_policy", "g4_policy", "g3_random", "g4_random")),
          "residual rollouts agree with the 2MC5 checker")
    nf = res["normal_form"]
    check(nf["pairs_passed"] == nf["pairs"] and nf["pairs"] >= 250 and
          nf["duplicate_ranks"] == 0,
          "normal-form grid pairs pass with unique ranks (>= 250 pairs)")
    check(nf["uniform_rank"]["unique"] == 500 and
          nf["uniform_rank"]["roundtrip_ok"] == 500 and
          nf["naive_coeff"]["unique"] < 500,
          "canonical rank sampling round-trips 500/500; naive keeps duplicates")
    # recorded artifact (gitignored): schema + full-field determinism
    def _strip(d):
        return {k: v for k, v in d.items()
                if k not in ("wall_s", "threshold_failures")}

    art = os.path.join(REPO, "generation_2", "2MC", "2MC6", "corpus_6",
                       "results.json")
    if os.path.exists(art):
        with open(art) as fh:
            saved = json.load(fh)
        keys = ("quad_root_case", "hermite_support", "generator_first",
                "projection", "orbit_space", "residual_descent",
                "normal_form")
        check(all(k in saved for k in keys) and
              saved.get("threshold_failures") == [],
              "results.json has the seven sections and no threshold failures")
        check(_strip(saved) == _strip(res),
              "results.json matches the deterministic seed-1 run "
              "(all fields except wall_s)")
    else:
        print("  note: corpus_6/results.json not present; "
              "artifact comparison skipped")
    # optional extra-seed artifacts (gitignored): thresholds + determinism
    for seed in (2, 3, 4, 5):
        art = os.path.join(REPO, "generation_2", "2MC", "2MC6", "corpus_6",
                           f"results_seed{seed}.json")
        if not os.path.exists(art):
            continue
        rs = T.run_all(seed)
        check(not T.evaluate_thresholds(rs),
              f"seed-{seed} training passes all thresholds")
        with open(art) as fh:
            saved_s = json.load(fh)
        check(_strip(saved_s) == _strip(rs),
              f"results_seed{seed}.json matches a fresh seed-{seed} run "
              "(all fields except wall_s)")


def c_overflow_contract() -> None:
    """Pin the C int64-overflow contract (Python uses Fraction and cannot)."""
    print("[9/9] C exact-rational overflow contract (optional)")
    lib = os.path.join(REPO, "build", "lib", "liblancius.a")
    inc = os.path.join(REPO, "include")
    if not os.path.exists(lib):
        print("  SKIP: build/lib/liblancius.a not found (run make first)")
        return
    src = r'''
#include <stdint.h>
#include <stdio.h>
#include "lancius/lancius_exact.h"
#include "lancius/lancius_error.h"
int main(void) {
    lancius_rat_t a, b, c;
    int rc;
    a = lancius_rat_from_i64((int64_t)1 << 62);
    b = lancius_rat_from_i64(3);
    lancius_clear_error();
    rc = lancius_rat_mul(&a, &b, &c);
    if (rc != -1 || lancius_get_error() != LANCIUS_ERROR_OVERFLOW) {
        fprintf(stderr, "mul overflow not reported\n"); return 2;
    }
    /* encode must also report overflow for values outside int64 storage */
    lancius_clear_error();
    a = lancius_rat_from_i64(INT64_MAX);
    b = lancius_rat_from_i64(1);
    rc = lancius_rat_add(&a, &b, &c);
    if (rc != -1 || lancius_get_error() != LANCIUS_ERROR_OVERFLOW) {
        fprintf(stderr, "add overflow not reported\n"); return 3;
    }
    return 0;
}
'''
    with tempfile.TemporaryDirectory() as td:
        cpath = os.path.join(td, "ov.c")
        bpath = os.path.join(td, "ov")
        with open(cpath, "w") as fh:
            fh.write(src)
        cc = os.environ.get("CC", "gcc")
        cmd = [cc, "-std=c11", "-I" + inc, "-O2", "-o", bpath, cpath, lib, "-lm"]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True)
        check(r.returncode == 0, "overflow harness compiles against liblancius.a")
        if r.returncode != 0:
            print(r.stdout[-400:])
            return
        r2 = subprocess.run([bpath], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True)
        check(r2.returncode == 0, "C rat overflow is reported as LANCIUS_ERROR_OVERFLOW")
        if r2.returncode != 0:
            print(r2.stdout[-400:])


def main() -> int:
    quad_gates()
    hermite_support()
    generators()
    projections()
    orbits()
    games()
    normal_form()
    tasks_and_models()
    c_overflow_contract()
    print(f"\n2MC6 CONTRACT GATE: {CHECKS} checks, {FAILS} failures")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
