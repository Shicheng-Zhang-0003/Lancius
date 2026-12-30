#!/usr/bin/env python3
"""2MC6: exact-structure primitives and procedural case-split task families.

Python research mirror of the central framework module
`include/lancius/lancius_exact.h` (`src/train/lancius_exact.c`).  The C
module is the framework owner used by compiled trainers; this module gives
the 2MC6 model track the same exact contracts over `fractions.Fraction`.
Python rationals are unbounded, so the C int64 overflow boundary does not
apply here; every rule is otherwise the same.

Primitives (numbers match lancius_exact.h):
  1. generator-first      quad roots (scale/monic/primitive-int), matrix forms
  2. exact projection     quad-from-roots and matrix-spectrum projections
  3. basis/support        Hermite 2-point supports (T2T, T2_1) + exact solve
  4. exact gates          integer-Gini decision tree + quadratic root cases
  5. orbit space          quad scaling / 2x2 GL2 orbits, canonical + section
  6. residual reward      G3 / G4 exact games (penalty, moves, dense reward)
  7. normal form          canonical root pairs + injective Cantor rank/unrank

New procedural task families (strict group splits, huge-value wild):
  quad_root_case     classify a*x^2+b*x+c (a != 0) into 4 exact root cases
  hermite_support    pick a structurally valid 2-point Hermite support
  matrix_orbit       classify a 2x2 rational matrix orbit type
  gen_form           pick a valid matrix-spectrum generator form
  (+ the 2MC5 G3/G4 tasks supply the generator and residual experiments)

Coefficient order follows the C header per API: projective/admin tuples
(A, B, C) are descending (quad_from_roots, quad_canonical, quad_project,
quad_scaled_badness); Hermite/interpolation and G3 game arrays are ascending
(c0, c1, c2) (poly_eval, support_solve, G3Game), as in lancius_exact.h.
"""

from __future__ import annotations

import math
import os
import random
import sys
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
_L5 = os.path.join(REPO, "generation_2", "2MC", "2MC5", "scripts")
if _L5 not in sys.path:
    sys.path.insert(0, _L5)

# ---------------------------------------------------------------- rationals


def is_square_rat(x: F) -> bool:
    """True iff x >= 0 and its reduced numerator/denominator are squares."""
    if x < 0:
        return False
    sn = math.isqrt(x.numerator)
    sd = math.isqrt(x.denominator)
    return sn * sn == x.numerator and sd * sd == x.denominator


def sqrt_rat(x: F) -> F:
    if not is_square_rat(x):
        raise ValueError("not a rational square")
    return F(math.isqrt(x.numerator), math.isqrt(x.denominator))


def poly_eval(c, t: F) -> F:
    """Horner evaluation, coefficients ascending (c0, c1, c2).

    This is the support/G3-game convention; projective/admin quadratic
tuples (A, B, C) are descending and are evaluated directly.
    """
    acc = F(0)
    for coef in reversed(c):
        acc = acc * t + coef
    return acc


# ------------------------------------------- 4. quadratic root cases
# 0 = two distinct rational roots, 1 = double rational root,
# 2 = two irrational real roots, 3 = no real roots.
QUAD_CASE_RATIONAL = 0
QUAD_CASE_DOUBLE = 1
QUAD_CASE_IRRATIONAL = 2
QUAD_CASE_NONE = 3
QUAD_CASES = 4


def quad_disc(a: F, b: F, c: F) -> F:
    return b * b - 4 * a * c


def quad_predicates(a: F, b: F, c: F):
    """[Delta < 0, Delta == 0, Delta > 0 and square] (a != 0)."""
    if a == 0:
        raise ValueError("a must be nonzero")
    D = quad_disc(a, b, c)
    return [1 if D < 0 else 0,
            1 if D == 0 else 0,
            1 if (D > 0 and is_square_rat(D)) else 0]


def quad_case(a: F, b: F, c: F) -> int:
    pr = quad_predicates(a, b, c)
    if pr[0]:
        return QUAD_CASE_NONE
    if pr[1]:
        return QUAD_CASE_DOUBLE
    if pr[2]:
        return QUAD_CASE_RATIONAL
    return QUAD_CASE_IRRATIONAL


def quad_solve(a: F, b: F, c: F):
    """(case, cert1, cert2): roots (sorted) / root / floor sqrt(D) / D."""
    cs = quad_case(a, b, c)
    D = quad_disc(a, b, c)
    zero = F(0)
    if cs == QUAD_CASE_RATIONAL:
        s = sqrt_rat(D)
        twoa = 2 * a
        x1 = (-b - s) / twoa
        x2 = (-b + s) / twoa
        if x1 > x2:
            x1, x2 = x2, x1
        return cs, x1, x2
    if cs == QUAD_CASE_DOUBLE:
        return cs, (-b) / (2 * a), zero
    if cs == QUAD_CASE_IRRATIONAL:
        fl = D.numerator // D.denominator
        return cs, F(math.isqrt(fl)), zero
    return cs, D, zero


def quad_check_cert(a: F, b: F, c: F, label: int, cert1: F, cert2=None) -> bool:
    if quad_case(a, b, c) != label:
        return False
    D = quad_disc(a, b, c)
    if label == QUAD_CASE_RATIONAL:
        if cert2 is None or cert1 == cert2:
            return False
        return all(a * r * r + b * r + c == 0 for r in (cert1, cert2))
    if label == QUAD_CASE_DOUBLE:
        return a * cert1 * cert1 + b * cert1 + c == 0
    if label == QUAD_CASE_IRRATIONAL:
        if cert1.denominator != 1 or cert1 < 0:
            return False
        w = cert1.numerator
        lo = w * w * D.denominator
        hi = (w + 1) * (w + 1) * D.denominator
        return lo <= D.numerator < hi
    if label == QUAD_CASE_NONE:
        return cert1 == D and D < 0
    return False


# ---------------------------------------------- 3. Hermite support menu
SUPPORT_T2T = 0      # c0 = 0: p = c2 t^2 + c1 t
SUPPORT_T2_1 = 1     # c1 = 0: p = c2 t^2 + c0
SUPPORT_NAMES = ("T2T", "T2_1")
SUPPORT_COUNT = 2


def hermite_predicates(t0: F, t1: F):
    """[t0 == 0 or t1 == 0, t0 + t1 == 0]."""
    return [1 if (t0 == 0 or t1 == 0) else 0,
            1 if (t0 + t1 == 0) else 0]


def support_mask(t0: F, t1: F) -> int:
    """Structural validity bitmask (depends only on t0, t1)."""
    mask = 0
    if t0 != 0 and t1 != 0 and t1 - t0 != 0:
        mask |= 1 << SUPPORT_T2T
    if t1 - t0 != 0 and t0 + t1 != 0:
        mask |= 1 << SUPPORT_T2_1
    return mask


def _solve2(a00, a01, a10, a11, b0, b1):
    det = a00 * a11 - a01 * a10
    if det == 0:
        return None
    return ((b0 * a11 - a01 * b1) / det, (a00 * b1 - b0 * a10) / det)


def support_solve(t0: F, t1: F, u: F, v: F, support: int):
    """Exact 2x2 solve + embed + acceptance.  None if invalid/rejected."""
    if support == SUPPORT_T2T:
        x = _solve2(t0 * t0, t0, t1 * t1, t1, u, v)
        if x is None:
            return None
        p = (F(0), x[1], x[0])
    elif support == SUPPORT_T2_1:
        x = _solve2(t0 * t0, F(1), t1 * t1, F(1), u, v)
        if x is None:
            return None
        p = (x[1], F(0), x[0])
    else:
        raise ValueError("bad support")
    if p == (0, 0, 0):
        return None
    if poly_eval(p, t0) != u or poly_eval(p, t1) != v:
        return None
    return p


# ------------------------------------------- 2. exact projection layers


def quad_roots_negsum_prod(r1: F, r2: F):
    return -(r1 + r2), r1 * r2


def quad_scaled_badness(r1: F, r2: F, x) -> int:
    """Violated conditions for x = A*(1, -sum, prod); 0 = on the orbit."""
    negsum, prod = quad_roots_negsum_prod(r1, r2)
    return (int(x[0] == 0) + int(x[1] != x[0] * negsum) +
            int(x[2] != x[0] * prod))


def quad_project(r1: F, r2: F, x):
    """Exact projection onto {A*(1, -sum, prod) : A != 0}."""
    A = x[0] if x[0] != 0 else F(1)
    negsum, prod = quad_roots_negsum_prod(r1, r2)
    return (A, A * negsum, A * prod)


def quad_canonical(p):
    """Monic canonical code (1, B/A, C/A) for A != 0 (quad_canonical)."""
    if p[0] == 0:
        raise ValueError("A == 0")
    return (F(1), p[1] / p[0], p[2] / p[0])


def quad_section(canon, z: F):
    """Section z*canon for z != 0 (None if z == 0; raises if A == 0)."""
    if z == 0:
        return None
    if canon[0] == 0:
        raise ValueError("A == 0")
    return tuple(z * x for x in canon)


def quad_same_orbit(p, q) -> bool:
    """Orbit equality by monic canonical code (False if either A == 0)."""
    if p[0] == 0 or q[0] == 0:
        return False
    return quad_canonical(p) == quad_canonical(q)


def mat_spectrum_badness(T: F, D: F, m) -> int:
    a, b, c, d = m
    return (int(a + d != T) + int(a * d - b * c != D) +
            int(b == 0) + int(c == 0))


def mat_fix_det(T: F, D: F, m):
    """Repair to trace T and det D with b != 0, c != 0 (mat2_fix_det)."""
    a, b = m[0], m[1]
    if b == 0:
        b = F(1)
    d = T - a
    K = a * d - D
    if K == 0:
        found = False
        for cand in (F(0), F(1), F(-1), F(2), F(1, 2)):
            dt = T - cand
            kt = cand * dt - D
            if kt != 0:
                a, d, K = cand, dt, kt
                found = True
                break
        if not found:
            raise ValueError("no candidate a")
    return (a, b, K / b, d)


def mat_project(T: F, D: F, m):
    return mat_fix_det(T, D, m)


def projection_check_idempotent(project, trial_fn, trials=200, residual=None):
    """Return (checked, ok): residual(P(x)) == 0 (when residual is given)
    and P(P(x)) == P(x)."""
    checked = 0
    for t in range(trials):
        x = trial_fn(t)
        y = project(x)
        if residual is not None and residual(y) != 0:
            return checked, False
        z = project(y)
        if y != z:
            return checked, False
        checked += 1
    return checked, True


# ------------------------------------------------ 4. exact gate tree


class GateNode:
    __slots__ = ("pred", "left", "right", "label")

    def __init__(self, pred, left, right, label):
        self.pred = pred
        self.left = left
        self.right = right
        self.label = label


class GateTree:
    def __init__(self, nodes, root, max_depth, nfeat):
        self.nodes = nodes
        self.root = root
        self.max_depth = max_depth
        self.nfeat = nfeat


def _gate_majority(counts):
    best = 0
    for c in range(1, len(counts)):
        if counts[c] > counts[best]:
            best = c
    return best


def gate_fit(X, y, nfeat: int, max_depth: int) -> GateTree:
    """Integer-Gini decision tree, ties to lowest feature (gate_fit)."""
    if not X or len(X) != len(y) or nfeat <= 0 or not (1 <= max_depth <= 12):
        raise ValueError("bad gate fit input")
    nlabels = max(y) + 1
    for row in X:
        if len(row) != nfeat or any(v not in (0, 1) for v in row):
            raise ValueError("predicate values must be 0/1")
    nodes = []

    def build(idx, depth):
        total = [0] * nlabels
        for i in idx:
            total[y[i]] += 1
        if total[y[idx[0]]] == len(idx):
            nodes.append(GateNode(-1, -1, -1, y[idx[0]]))
            return len(nodes) - 1
        if depth >= max_depth:
            nodes.append(GateNode(-1, -1, -1, _gate_majority(total)))
            return len(nodes) - 1
        best_f = -1
        best_num, best_den = 0, 1
        for f in range(nfeat):
            nL = 0
            cL = [0] * nlabels
            for i in idx:
                if X[i][f]:
                    nL += 1
                    cL[y[i]] += 1
            nR = len(idx) - nL
            if nL == 0 or nR == 0:
                continue
            gL = nL * nL - sum(c * c for c in cL)
            gR = nR * nR - sum((total[c] - cL[c]) ** 2
                               for c in range(nlabels))
            num = gL * nR + gR * nL
            den = nL * nR
            if best_f < 0 or num * best_den < best_num * den:
                best_f, best_num, best_den = f, num, den
        if best_f < 0:
            nodes.append(GateNode(-1, -1, -1, _gate_majority(total)))
            return len(nodes) - 1
        lidx = [i for i in idx if not X[i][best_f]]
        ridx = [i for i in idx if X[i][best_f]]
        left = build(lidx, depth + 1)
        right = build(ridx, depth + 1)
        nodes.append(GateNode(best_f, left, right, -1))
        return len(nodes) - 1

    root = build(list(range(len(y))), 0)
    return GateTree(nodes, root, max_depth, nfeat)


def gate_eval(tree: GateTree, pred) -> int:
    if len(pred) != tree.nfeat or any(v not in (0, 1) for v in pred):
        raise ValueError("bad predicate row")
    cur = tree.root
    for _ in range(len(tree.nodes) + 1):
        nd = tree.nodes[cur]
        if nd.pred < 0:
            return nd.label
        cur = nd.right if pred[nd.pred] else nd.left
    raise RuntimeError("gate tree cycle")


def gate_depth(tree: GateTree) -> int:
    def depth(cur):
        nd = tree.nodes[cur]
        if nd.pred < 0:
            return 0
        return 1 + max(depth(nd.left), depth(nd.right))
    return depth(tree.root)


# ------------------------------------------------ 1. generators
QUAD_GEN_SCALE = 0
QUAD_GEN_MONIC = 1
QUAD_GEN_PRIMITIVE_INT = 2
QUAD_GEN_KINDS = 3

MAT_GEN_AFFINE = 0
MAT_GEN_CONJ = 1
MAT_GEN_COMPANION = 2
MAT_GEN_TRANSPOSE = 3
MAT_GEN_SCALED = 4
MAT_GEN_FORMS = 5


def quad_gen_expand(kind: int, r1: F, r2: F, z: F = None):
    """Expand a quad generator; None when the domain excludes z."""
    negsum, prod = quad_roots_negsum_prod(r1, r2)
    if kind == QUAD_GEN_SCALE:
        if z is None or z == 0:
            return None
        return (z, z * negsum, z * prod)
    if kind == QUAD_GEN_MONIC:
        return (F(1), negsum, prod)
    if kind == QUAD_GEN_PRIMITIVE_INT:
        monic = [F(1), negsum, prod]
        L = 1
        for x in monic:
            L = L * x.denominator // math.gcd(L, x.denominator)
        iv = [int(x * L) for x in monic]
        g = 0
        for x in iv:
            g = math.gcd(g, abs(x))
        if g == 0:
            g = 1
        iv = [x // g for x in iv]
        if iv[0] < 0:
            iv = [-x for x in iv]
        return tuple(F(x) for x in iv)
    raise ValueError("bad quad generator kind")


def quad_gen_symbolic_verify(r1: F, r2: F, kind: int) -> bool:
    """Same contract as lancius_gen_quad_roots_symbolic_verify."""
    if kind == QUAD_GEN_SCALE:
        p1 = quad_gen_expand(kind, r1, r2, F(1))
        p2 = quad_gen_expand(kind, r1, r2, F(2))
        p3 = quad_gen_expand(kind, r1, r2, F(3))
        for j in range(3):
            if p2[j] != 2 * p1[j] or p3[j] != 3 * p1[j]:
                return False
        return (quad_scaled_badness(r1, r2, p1) == 0 and
                quad_scaled_badness(r1, r2, p2) == 0)
    p = quad_gen_expand(kind, r1, r2)
    if p is None or quad_scaled_badness(r1, r2, p) != 0:
        return False
    if kind == QUAD_GEN_PRIMITIVE_INT:
        if any(x.denominator != 1 for x in p) or p[0] <= 0:
            return False
        g = 0
        for x in p:
            g = math.gcd(g, abs(x.numerator))
        if g != 1:
            return False
    return True


def mat_det(m) -> F:
    return m[0] * m[3] - m[1] * m[2]


def mat_mul(A, B):
    return (A[0] * B[0] + A[1] * B[2], A[0] * B[1] + A[1] * B[3],
            A[2] * B[0] + A[3] * B[2], A[2] * B[1] + A[3] * B[3])


def mat_inverse(m):
    det = mat_det(m)
    if det == 0:
        return None
    return (m[3] / det, -m[1] / det, -m[2] / det, m[0] / det)


def mat_companion(T: F, D: F):
    return (F(0), -D, F(1), T)


def mat_conjugate(P, M):
    inv = mat_inverse(P)
    if inv is None:
        return None
    return mat_mul(mat_mul(P, M), inv)


def mat_accept(T: F, D: F, m) -> bool:
    a, b, c, d = m
    return (b != 0 and c != 0 and a + d == T and
            a * d - b * c == D)


def mat_gen_valid(form: int, T: F, D: F) -> bool:
    """Validity domain of a matrix generator form (init contract)."""
    if form in (MAT_GEN_COMPANION, MAT_GEN_TRANSPOSE, MAT_GEN_SCALED):
        return D != 0
    if form in (MAT_GEN_AFFINE, MAT_GEN_CONJ):
        return True
    raise ValueError("bad matrix generator form")


def mat_gen_expand(form: int, T: F, D: F, z=None):
    """Expand a matrix generator; None when excluded from its domain."""
    if form == MAT_GEN_AFFINE:
        if z is None or len(z) != 2:
            return None
        a, b = z
        if b == 0:
            return None
        d = T - a
        K = a * d - D
        if K == 0:
            return None
        return (a, b, K / b, d)
    if form == MAT_GEN_CONJ:
        if z is None or len(z) != 4:
            return None
        P = tuple(z)
        C = mat_companion(T, D)
        M = mat_conjugate(P, C)
        if M is None or M[1] == 0 or M[2] == 0:
            return None
        return M
    if not mat_gen_valid(form, T, D):
        return None
    if form == MAT_GEN_COMPANION:
        return mat_companion(T, D)
    if form == MAT_GEN_TRANSPOSE:
        return (F(0), F(1), -D, T)
    if form == MAT_GEN_SCALED:
        return (F(0), F(2), -D / 2, T)
    raise ValueError("bad matrix generator form")


def mat_gen_sample(form: int, T: F, D: F, rng: random.Random, max_tries=32):
    """Sample free parameters, reject excluded domain, expand, accept."""
    if not mat_gen_valid(form, T, D):
        return None
    for _ in range(max_tries):
        if form == MAT_GEN_AFFINE:
            z = (F(rng.randrange(-4, 5), rng.randrange(1, 3)),
                 F(rng.randrange(-4, 5), rng.randrange(1, 3)))
            if z[1] == 0:
                z = (z[0], F(1))
        elif form == MAT_GEN_CONJ:
            while True:
                z = tuple(F(rng.randrange(-2, 3), rng.randrange(1, 3))
                          for _ in range(4))
                if mat_det(z) != 0:
                    break
        else:
            z = None
        out = mat_gen_expand(form, T, D, z)
        if out is not None and mat_accept(T, D, out):
            return out
    return None


# -------------------------------------------------- 5. orbit space


def mat_invariants(m):
    a, b, c, d = m
    T = a + d
    D = a * d - b * c
    scalar = bool(b == 0 and c == 0 and a == d)
    return T, D, scalar


def mat_canonical(m):
    a, b, c, d = m
    T, D, scalar = mat_invariants(m)
    if scalar:
        return (a, F(0), F(0), a)
    return mat_companion(T, D)


def mat_same_orbit(m, n) -> bool:
    return mat_canonical(m) == mat_canonical(n)


def mat_orbit_section(canon, zP):
    """Exact orbit section: P * canon * P^-1 (None for singular P)."""
    return mat_conjugate(zP, canon)


def mat_conjugator(m):
    """(P, is_scalar): P = [v, M v] gives P^-1 M P = companion."""
    _, _, scalar = mat_invariants(m)
    if scalar:
        return (F(1), F(0), F(0), F(1)), True
    for v0, v1 in ((F(1), F(0)), (F(0), F(1)), (F(1), F(1))):
        p10 = m[0] * v0 + m[1] * v1
        p11 = m[2] * v0 + m[3] * v1
        cand = (v0, p10, v1, p11)
        if mat_det(cand) != 0:
            return cand, False
    return None, False


def mat_orbit_predicates(m):
    """[scalar, Delta < 0, Delta == 0, Delta > 0 and square]."""
    T, D, scalar = mat_invariants(m)
    delta = T * T - 4 * D
    return [1 if scalar else 0,
            1 if delta < 0 else 0,
            1 if delta == 0 else 0,
            1 if (delta > 0 and is_square_rat(delta)) else 0]


ORBIT_SCALAR = 0
ORBIT_DISTINCT_RATIONAL = 1
ORBIT_REPEATED = 2
ORBIT_IRRATIONAL = 3
ORBIT_TYPES = 4


def mat_orbit_type(m) -> int:
    pr = mat_orbit_predicates(m)
    if pr[0]:
        return ORBIT_SCALAR
    if pr[2]:
        return ORBIT_REPEATED
    if pr[3]:
        return ORBIT_DISTINCT_RATIONAL
    return ORBIT_IRRATIONAL


# ------------------------------------------- 6. exact residual games
G3_MOVE_FIX_VALUES = 0
G3_MOVE_FIX_ZERO = 1
G3_MOVE_BREAK_PROP1 = 2
G3_MOVE_BREAK_PROP2 = 3
G3_NMOVES = 4

G4_MOVE_FIX_TRACE = 0
G4_MOVE_FIX_DET = 1
G4_MOVE_ENSURE_NONZERO = 2
G4_NMOVES = 3


def _deg3(p) -> int:
    for i in range(2, -1, -1):
        if p[i] != 0:
            return i
    return -1


class G3Game:
    """G3 poly-value residual game (matches 2MC5 G3 checker semantics)."""

    nmoves = G3_NMOVES

    def __init__(self, t0: F, u: F, v: F, distinct: int):
        self.t0, self.u, self.v = t0, u, v
        self.distinct = bool(distinct)

    def prop_bad(self, p, q) -> int:
        if not self.distinct:
            return 0
        dp, dq = _deg3(p), _deg3(q)
        if dp < 0 or dq < 0 or dp != dq:
            return 0
        lam = q[dp] / p[dp]
        return 1 if all(q[i] == lam * p[i] for i in range(3)) else 0

    def penalty(self, s) -> int:
        p, q = s[:3], s[3:]
        e0 = poly_eval(p, self.t0)
        e1 = poly_eval(q, self.t0)
        return (int(e0 != self.u) + int(e1 != self.v) +
                int(all(x == 0 for x in p)) + int(all(x == 0 for x in q)) +
                self.prop_bad(p, q))

    def apply(self, state, move: int):
        p, q = list(state[:3]), list(state[3:])
        if move == G3_MOVE_FIX_VALUES:
            r0 = poly_eval(p, self.t0) - self.u
            r1 = poly_eval(q, self.t0) - self.v
            if r0 == 0 and r1 == 0:
                return None
            p[0] -= r0
            q[0] -= r1
        elif move == G3_MOVE_FIX_ZERO:
            changed = False
            if all(x == 0 for x in p):
                p = [self.u - self.t0, F(1), F(0)]
                changed = True
            if all(x == 0 for x in q):
                q = [self.v - self.t0, F(1), F(0)]
                changed = True
            if not changed:
                return None
        elif move in (G3_MOVE_BREAK_PROP1, G3_MOVE_BREAK_PROP2):
            if self.prop_bad(p, q) == 0:
                return None
            if move == G3_MOVE_BREAK_PROP1:
                q[0] -= self.t0
                q[1] += 1
            else:
                q[0] -= self.t0 * self.t0
                q[2] += 1
        else:
            raise ValueError("bad G3 move")
        return tuple(p + q)

    def reward(self, state, move: int):
        p0 = self.penalty(state)
        nxt = self.apply(state, move)
        if nxt is None:
            return None, None
        return nxt, p0 - self.penalty(nxt)

    def expert_move(self, state):
        best, best_r = None, 0
        for m in range(self.nmoves):
            nxt, r = self.reward(state, m)
            if nxt is None:
                continue
            if r > best_r:
                best, best_r = m, r
        return best, (best_r if best is not None else None)


class G4Game:
    """G4 matrix-spectrum residual game (matches 2MC5 G4 semantics)."""

    nmoves = G4_NMOVES

    def __init__(self, T: F, D: F):
        self.T, self.D = T, D

    def penalty(self, s) -> int:
        return mat_spectrum_badness(self.T, self.D, s)

    def apply(self, state, move: int):
        s = list(state)
        if move == G4_MOVE_FIX_TRACE:
            rT = (s[0] + s[3]) - self.T
            if rT == 0:
                return None
            s[3] -= rT
        elif move == G4_MOVE_FIX_DET:
            fixed = mat_fix_det(self.T, self.D, state)
            if fixed == tuple(state):
                return None
            return fixed
        elif move == G4_MOVE_ENSURE_NONZERO:
            changed = False
            if s[1] == 0:
                s[1] = F(1)
                changed = True
            if s[2] == 0:
                s[2] = F(1)
                changed = True
            if not changed:
                return None
        else:
            raise ValueError("bad G4 move")
        return tuple(s)

    def reward(self, state, move: int):
        p0 = self.penalty(state)
        nxt = self.apply(state, move)
        if nxt is None:
            return None, None
        return nxt, p0 - self.penalty(nxt)

    def expert_move(self, state):
        best, best_r = None, 0
        for m in range(self.nmoves):
            nxt, r = self.reward(state, m)
            if nxt is None:
                continue
            if r > best_r:
                best, best_r = m, r
        return best, (best_r if best is not None else None)


def g3_task_like(t0: F, u: F, v: F, distinct: int):
    return {"grammar": "poly_vector_value",
            "spec": {"t0": str(t0), "u": str(u), "v": str(v),
                     "distinct": int(distinct)}}


def g4_task_like(T: F, D: F):
    return {"grammar": "matrix_spectrum",
            "spec": {"trace": str(T), "det": str(D)}}


# Residual-game task specs (G3 4-tuples t0,u,v,distinct; G4 4-tuples
# Tn,Td,Dn,Dd).  Full specs are unique per split and disjoint between train
# and wild, as in the four registry families.  train6 trains on *_TRAIN and
# evaluates wild rollouts on *_WILD only.
G3_RESIDUAL_TRAIN = [(0, 3, 5, 1), (2, 3, -1, 1), (7, 2, 2, 1),
                     (0, 0, 0, 1), (2, 0, 0, 1), (10001, 7, -4, 1),
                     (5, -2, 3, 0), (2, 5, 5, 1), (3, 3, 3, 0),
                     (1, 4, -2, 1), (-3, 2, 7, 1), (4, 1, -1, 1),
                     (0, -5, 5, 1), (6, 0, 1, 0), (9, -3, -3, 1),
                     (11, 2, 9, 0)]
G3_RESIDUAL_WILD = [(1000003, 7, -4, 1), (0, 100000, -100000, 1),
                    (41, 3, -8, 1), (10001, 5, 5, 0), (17, -9, 13, 1),
                    (10000019, 3, 5, 1), (-100003, 11, -7, 0),
                    (1234567, 2, 2, 1), (29, -4, 6, 1),
                    (1000000007, 13, -11, 0)]
G4_RESIDUAL_TRAIN = [(5, 1, 6, 1), (2, 1, 1, 1), (0, 1, 0, 1),
                     (7, 1, 0, 1), (100003, 1, 1000003, 1),
                     (-3, 1, -10, 1), (1, 1, -2, 1), (4, 1, 3, 1),
                     (-7, 2, 5, 2), (11, 1, 18, 1), (0, 1, -9, 1),
                     (10, 3, 1, 3)]
G4_RESIDUAL_WILD = [(5, 2, 6, 1), (1000003, 1, 7, 1),
                    (10000019, 1, 5, 1), (10000079, 4, 0, 1),
                    (23, 5, 12, 3), (11, 3, 41, -7),
                    (100000007, 1, 1000000007, 1), (-999983, 7, 13, 5),
                    (17, 4, 0, 1), (31, 7, -12, 7),
                    (1000003, 2, 4, 1), (41, 3, 100003, 7)]


def residual_specs():
    """Registry view of the residual-game train/wild specs."""
    specs = []
    for split, rows in (("train", G3_RESIDUAL_TRAIN),
                        ("test_wild", G3_RESIDUAL_WILD)):
        for t0, u, v, d in rows:
            specs.append({"grammar": "g3_residual", "split": split,
                          "spec": {"t0": str(F(t0)), "u": str(F(u)),
                                   "v": str(F(v)), "distinct": int(d)}})
    for split, rows in (("train", G4_RESIDUAL_TRAIN),
                        ("test_wild", G4_RESIDUAL_WILD)):
        for Tn, Td, Dn, Dd in rows:
            specs.append({"grammar": "g4_residual", "split": split,
                          "spec": {"T": str(F(Tn, Td)),
                                   "D": str(F(Dn, Dd))}})
    return specs


# ------------------------------------------- 7. unique normal form


def roots_normalize(r1: F, r2: F):
    return (r1, r2) if r1 <= r2 else (r2, r1)


def quad_from_roots(r1: F, r2: F):
    negsum, prod = quad_roots_negsum_prod(r1, r2)
    return (F(1), negsum, prod)


def cantor_pair(a: int, b: int) -> int:
    s = a + b
    return s * (s + 1) // 2 + b


def cantor_unpair(z: int):
    if z < 0:
        raise ValueError("negative code")
    w = (math.isqrt(8 * z + 1) - 1) // 2
    t = w * (w + 1) // 2
    b = z - t
    return w - b, b


def rat_encode(r: F) -> int:
    zz = 2 * r.numerator if r.numerator >= 0 else \
        2 * (-r.numerator - 1) + 1
    return cantor_pair(zz, r.denominator - 1)


def rat_decode(code: int) -> F:
    a, b = cantor_unpair(code)
    num = a // 2 if a % 2 == 0 else -((a - 1) // 2) - 1
    return F(num, b + 1)


def roots_rank(r1: F, r2: F) -> int:
    n1, n2 = roots_normalize(r1, r2)
    return cantor_pair(rat_encode(n1), rat_encode(n2))


def roots_unrank(rank: int):
    if rank < 0:
        raise ValueError("negative rank")
    e1, e2 = cantor_unpair(rank)
    return roots_normalize(rat_decode(e1), rat_decode(e2))


# ------------------------------------------- procedural task families
QUAD_COUNTS = {"train": 480, "val": 160, "test_interp": 240,
               "test_wild": 160}
SUPPORT_COUNTS = {"train": 192, "val": 64, "test_interp": 64,
                  "test_wild": 128}
ORBIT_COUNTS = {"train": 192, "val": 64, "test_interp": 64,
                "test_wild": 128}
GENFORM_COUNTS = {"train": 128, "val": 48, "test_interp": 48,
                  "test_wild": 96}
SPLIT_NAMES = ("train", "val", "test_interp", "test_wild")
SPLIT_GROUPS = {"train": "seen", "val": "val", "test_interp": "interp",
                "test_wild": "extrap"}


def _nonsquares(lo: int, hi: int):
    return [n for n in range(lo, hi) if not is_square_rat(F(n))]


def _mk_quad(A: F, B: F, C: F, split: str, cls: int, seen: set, tasks: list):
    if A == 0:
        raise ValueError("zero leading coefficient")
    tag = (A, B, C)
    if tag in seen:
        return False
    if quad_case(A, B, C) != cls:
        return False
    seen.add(tag)
    tasks.append({"grammar": "quad_root_case", "split": split,
                  "group": SPLIT_GROUPS[split],
                  "spec": {"a": A, "b": B, "c": C}, "label": cls})
    return True


def build_quad_tasks():
    """Strict-group quad root-case tasks: 4 balanced classes per split."""
    rng = random.Random(0x6A01)
    seen = set()
    tasks = []
    pools = {
        "train": {"a": [F(x) for x in (1, 2, 3, -1)],
                  "r": [F(n, d) for d in (1, 2, 3) for n in range(-8, 9)],
                  "b": [n for n in range(-8, 9)],
                  "nsq": _nonsquares(2, 30),
                  "neg": [1, 2, 3, 5, 7, 11, 13]},
        "val": {"a": [F(x) for x in (4, 5, 7, -2)],
                "r": [F(n, d) for d in (3, 4, 5) for n in range(-9, 10)],
                "b": [n for n in range(-20, 21)],
                "nsq": _nonsquares(30, 80),
                "neg": [17, 19, 23, 29, 31, 37]},
        "test_interp": {"a": [F(x) for x in (8, 9, 11, -6, 13)],
                        "r": [F(n, d) for d in (6, 7, 8)
                              for n in range(-30, 31)],
                        "b": [n for n in range(-100, 101)],
                        "nsq": _nonsquares(80, 260),
                        "neg": [41, 43, 47, 53, 59, 61]},
    }
    for split in ("train", "val", "test_interp"):
        p = pools[split]
        per = QUAD_COUNTS[split] // 4
        for cls in range(4):
            made, guard = 0, 0
            while made < per and guard < 100000:
                guard += 1
                a = rng.choice(p["a"])
                if cls in (0, 1):
                    r1 = rng.choice(p["r"])
                    r2 = rng.choice(p["r"])
                    if cls == 0 and r1 >= r2:
                        continue
                    if cls == 1:
                        r2 = r1
                    A = a
                    B = -a * (r1 + r2)
                    C = a * r1 * r2
                elif cls == 2:
                    b = F(rng.choice(p["b"]))
                    d = F(rng.choice(p["nsq"]))
                    A, B = a, b
                    C = (b * b - d) / (4 * a)
                else:
                    b = F(rng.choice(p["b"]))
                    d = F(rng.choice(p["neg"]))
                    A, B = a, b
                    C = (b * b + d) / (4 * a)
                if _mk_quad(A, B, C, split, cls, seen, tasks):
                    made += 1
            if made != per:
                raise RuntimeError(f"quad tasks incomplete {split} {cls}")
    # test_wild: held-out extrap group, huge rational parameters.
    wild = "test_wild"
    per = QUAD_COUNTS[wild] // 4
    big = 10 ** 6
    nsq_huge = [2, 3, 5, 7, 10 ** 12 + 1, 10 ** 14 + 3, 10 ** 10 + 7]
    for cls in range(4):
        made, guard = 0, 0
        while made < per and guard < 100000:
            k = guard
            guard += 1
            if cls == 0:
                r1 = F(-(big * 10 + 13 * k), 1 + k % 7)
                r2 = F(big * 100 + 17 * k, 3 + k % 5)
                a = [F(1), F(10 ** 3, 7), F(-7, 3), F(10 ** 6, 11)][k % 4]
                A, B, C = a, -a * (r1 + r2), a * r1 * r2
            elif cls == 1:
                sgn = 1 if k % 2 else -1
                r = F(sgn * (big * 100 + 29 * k), 1 + k % 9)
                a = [F(1), F(10 ** 3, 13), F(-11, 5)][k % 3]
                A, B, C = a, -2 * a * r, a * r * r
            elif cls == 2:
                sgn = 1 if k % 2 else -1
                b = F(sgn * (big + 37 * k), 1 + k % 6)
                d = F(nsq_huge[k % len(nsq_huge)])
                a = [F(1), F(3, 2), F(10 ** 3, 7)][k % 3]
                A, B, C = a, b, (b * b - d) / (4 * a)
            else:
                sgn = 1 if k % 2 else -1
                b = F(sgn * (big + 41 * k), 1 + k % 8)
                d = F([4, 9, 25, 49, 10 ** 12 + 4][k % 5])
                a = [F(1), F(5, 3), F(10 ** 3, 11)][k % 3]
                A, B, C = a, b, (b * b + d) / (4 * a)
            if _mk_quad(A, B, C, wild, cls, seen, tasks):
                made += 1
        if made != per:
            raise RuntimeError(f"quad wild incomplete class {cls}")
    return tasks


def _mk_support(t0: F, t1: F, u: F, v: F, split: str, seen: set, tasks: list):
    if t0 == t1 or (u == 0 and v == 0):
        return False
    tag = (t0, t1, u, v)
    if tag in seen:
        return False
    mask = support_mask(t0, t1)
    if mask == 0:
        return False
    label = SUPPORT_T2T if (mask & 1) else SUPPORT_T2_1
    if support_solve(t0, t1, u, v, label) is None:
        return False
    seen.add(tag)
    tasks.append({"grammar": "hermite_support", "split": split,
                  "group": SPLIT_GROUPS[split],
                  "spec": {"t0": t0, "t1": t1, "u": u, "v": v},
                  "label": label, "mask": mask})
    return True


def build_support_tasks():
    """Hermite support tasks: generic + zero-edge + opposite-edge regimes."""
    rng = random.Random(0x6A02)
    seen = set()
    tasks = []
    plan = {  # split: (generic, zero-edge, opposite-edge)
        "train": (96, 48, 48), "val": (32, 16, 16),
        "test_interp": (32, 16, 16), "test_wild": (64, 32, 32),
    }
    for split in SPLIT_NAMES:
        ng, nz, no = plan[split]
        if split == "test_wild":
            def rval():
                return F(rng.randrange(-2 * 10 ** 9, 2 * 10 ** 9),
                         1 + rng.randrange(0, 1000))
        elif split == "test_interp":
            def rval():
                return F(rng.randrange(-300, 301),
                         1 + rng.randrange(0, 12))
        elif split == "val":
            def rval():
                return F(rng.randrange(-40, 41), 1 + rng.randrange(0, 5))
        else:
            def rval():
                return F(rng.randrange(-12, 13), 1 + rng.randrange(0, 3))

        def uval():
            if split == "test_wild":
                return F(rng.randrange(-10 ** 9, 10 ** 9),
                         1 + rng.randrange(0, 50))
            return F(rng.randrange(-9, 10), 1 + rng.randrange(0, 3))

        def generic():
            t0 = rval()
            t1 = rval()
            if t0 == 0 or t1 == 0 or t0 == t1 or t0 + t1 == 0:
                return None, None
            return t0, t1

        def zero_edge():
            if rng.randrange(2):
                return F(0), rval() or F(1)
            return rval() or F(1), F(0)

        def opposite():
            t0 = rval() or F(1)
            return t0, -t0

        for maker, want in ((generic, ng), (zero_edge, nz),
                            (opposite, no)):
            made, guard = 0, 0
            while made < want and guard < 100000:
                guard += 1
                t0, t1 = maker()
                if t0 is None:
                    continue
                u, v = uval(), uval()
                if u == 0 and v == 0:
                    continue
                if _mk_support(t0, t1, u, v, split, seen, tasks):
                    made += 1
            if made != want:
                raise RuntimeError(f"support tasks incomplete {split} {want}")
    return tasks


def _conj_rand(M, rng, pool):
    while True:
        P = tuple(F(rng.choice(pool), rng.choice((1, 2))) for _ in range(4))
        if mat_det(P) != 0:
            out = mat_conjugate(P, M)
            if out is not None:
                return out


def _orbit_base(cls: int, lam, T, D, rng, pool):
    if cls == ORBIT_SCALAR:
        return (lam, F(0), F(0), lam)
    if cls == ORBIT_DISTINCT_RATIONAL:
        l1, l2 = lam
        base = mat_companion(l1 + l2, l1 * l2)
        return _conj_rand(base, rng, pool)
    if cls == ORBIT_REPEATED:
        base = (lam, F(1), F(0), lam)
        return _conj_rand(base, rng, pool)
    # irrational eigenvalues: Delta = T^2 - 4D is not a rational square
    base = mat_companion(T, D)
    return _conj_rand(base, rng, pool)


def build_orbit_tasks():
    """2x2 matrix orbit-type tasks (scalar / distinct-rat / repeated / irr)."""
    rng = random.Random(0x6A03)
    seen = set()
    tasks = []
    pool_by_split = {
        "train": [-3, -2, -1, 0, 1, 2, 3],
        "val": [-5, -4, 4, 5, 6],
        "test_interp": [-9, -8, -7, 7, 8, 9],
        "test_wild": [-11, 11, -13, 13],
    }
    for split in SPLIT_NAMES:
        pool = pool_by_split[split]
        per = ORBIT_COUNTS[split] // 4
        for cls in range(4):
            made, guard = 0, 0
            while made < per and guard < 200000:
                guard += 1
                if split == "test_wild":
                    big = 10 ** 8 + 37 * guard

                    def rv(lo=-big, hi=big):
                        return F(rng.randrange(lo, hi),
                                 1 + rng.randrange(0, 1000))
                elif split == "test_interp":
                    def rv():
                        return F(rng.randrange(-120, 121),
                                 1 + rng.randrange(0, 12))
                elif split == "val":
                    def rv():
                        return F(rng.randrange(-30, 31),
                                 1 + rng.randrange(0, 5))
                else:
                    def rv():
                        return F(rng.randrange(-12, 13),
                                 1 + rng.randrange(0, 4))
                if cls == ORBIT_SCALAR:
                    M = _orbit_base(cls, rv(), None, None, rng, pool)
                elif cls == ORBIT_DISTINCT_RATIONAL:
                    l1, l2 = rv(), rv()
                    if l1 == l2:
                        continue
                    M = _orbit_base(cls, (l1, l2), None, None, rng, pool)
                elif cls == ORBIT_REPEATED:
                    M = _orbit_base(cls, rv(), None, None, rng, pool)
                else:
                    T = rv()
                    if split == "test_wild":
                        delta = F([5, 7, 10 ** 12 + 1, -7, -11,
                                   10 ** 10 + 7][guard % 6])
                    else:
                        delta = F([5, 7, 11, -3, -7, -11][guard % 6])
                    D = (T * T - delta) / 4
                    M = _orbit_base(cls, None, T, D, rng, pool)
                M = tuple(F(x) for x in M)
                if M in seen or mat_orbit_type(M) != cls:
                    continue
                seen.add(M)
                tasks.append({"grammar": "matrix_orbit", "split": split,
                              "group": SPLIT_GROUPS[split],
                              "spec": {"m": M}, "label": cls})
                made += 1
            if made != per:
                raise RuntimeError(f"orbit tasks incomplete {split} {cls}")
    return tasks


def build_genform_tasks():
    """Matrix generator form selection under exact validity (D != 0)."""
    rng = random.Random(0x6A04)
    seen = set()
    tasks = []
    for split in SPLIT_NAMES:
        total = GENFORM_COUNTS[split]
        for i in range(total):
            guard = 0
            while guard < 10000:
                guard += 1
                zero_d = (i % 2 == 0)
                if split == "test_wild":
                    T = F(rng.randrange(-2 * 10 ** 9, 2 * 10 ** 9),
                          1 + rng.randrange(0, 500))
                    D = F(0) if zero_d else F(
                        rng.choice((-1, 1)) * rng.randrange(10 ** 6, 10 ** 12),
                        1 + rng.randrange(0, 500))
                elif split == "test_interp":
                    T = F(rng.randrange(-80, 81),
                          1 + rng.randrange(0, 9))
                    D = F(0) if zero_d else F(
                        rng.choice((-1, 1)) * rng.randrange(1, 201),
                        1 + rng.randrange(0, 9))
                elif split == "val":
                    T = F(rng.randrange(-25, 26),
                          1 + rng.randrange(0, 4))
                    D = F(0) if zero_d else F(
                        rng.choice((-1, 1)) * rng.randrange(1, 31),
                        1 + rng.randrange(0, 4))
                else:  # train
                    T = F(rng.randrange(-15, 16),
                          1 + rng.randrange(0, 5))
                    D = F(0) if zero_d else F(
                        rng.choice((-1, 1)) * rng.randrange(1, 13),
                        1 + rng.randrange(0, 3))
                if (T, D) in seen:
                    continue
                seen.add((T, D))
                label = MAT_GEN_COMPANION if D != 0 else MAT_GEN_AFFINE
                if not mat_gen_valid(label, T, D):
                    raise RuntimeError("invalid genform label")
                tasks.append({"grammar": "gen_form", "split": split,
                              "group": SPLIT_GROUPS[split],
                              "spec": {"T": T, "D": D}, "label": label})
                break
            else:
                raise RuntimeError(f"genform tasks incomplete {split}")
    return tasks


def build_all():
    return (build_quad_tasks() + build_support_tasks() +
            build_orbit_tasks() + build_genform_tasks())


def _main():
    tasks = build_all()
    by = {}
    for t in tasks:
        by[(t["grammar"], t["split"])] = \
            by.get((t["grammar"], t["split"]), 0) + 1
    for (g, s), n in sorted(by.items()):
        print(f"{g:20s} {s:14s} {n}")
    print(f"tasks={len(tasks)}")
    bad = 0
    for t in tasks:
        if t["grammar"] == "quad_root_case":
            sp = t["spec"]
            if quad_case(sp["a"], sp["b"], sp["c"]) != t["label"]:
                bad += 1
        elif t["grammar"] == "matrix_orbit":
            if mat_orbit_type(t["spec"]["m"]) != t["label"]:
                bad += 1
    if bad:
        print(f"labels failed: {bad}")
        return 1
    print("labels verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
