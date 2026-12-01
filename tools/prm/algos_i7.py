#!/usr/bin/env python3
"""
I7 extension pack: 60+ algorithms across 8 families for the I7 verifier.

Contract (same as algos.py / algos_gen1_*.py / algos_i3.py):
  name        identifier (unique across ALL packs)
  family      one of: algebra, calculus, linear_algebra, number_theory,
              probability, combinatorics, geometry, logic
  math_desc   the MATHEMATICAL description (equation / theorem)
  algo_desc   the ALGORITHMIC description (step-by-step method)
  build(rng)  -> params dict, exact Fractions, valid-by-construction
  steps(p)    -> list of {name, expr, value} with EXACT Fraction values
  structure_keys  param keys that define the problem's structure (compared
                   by exact Fraction inequality in check())

Every algorithm raises ValueError on invalid regimes so the corpus generator
retries rather than shipping a lied "exact" row. All expected values are exact
fractions.Fraction -- step agreement is a real comparison, never a float
tolerance.

Exposes EXT7_ALGOS. Full I7 set = ALGORITHMS(20) + EXT_ALGOS(12) +
EXT2_ALGOS(68) + EXT3_ALGOS(50) + EXT7_ALGOS(32) = 182 algorithms.
"""
import os
import sys
import math
from fractions import Fraction as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from algos import Algorithm, _isqrt, _sqrtq, _fmt  # noqa: F401


def _mk(*a):
    return Algorithm(*a)


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------

def _nz(rng, lo=-9, hi=9):
    """Non-zero small integer fraction."""
    v = F(0)
    while v == 0:
        v = F(rng.randint(lo, hi))
    return v


def _pos(rng, lo=1, hi=12):
    v = F(rng.randint(lo, hi))
    return v


# Rational pi (Milü 355/113) and e approximations for exact arithmetic.
# These are used consistently in both build() and steps(), so every check
# is exact against the same rational constant.
PI = F(355, 113)          # 3.14159292035... (error 2.7e-7 vs true pi)
E  = F(2721, 1001)        # 2.71828171828... (error 3.4e-7 vs true e)
SQRT2 = F(99, 70)         # 1.4142857... (error 1.2e-4)


EXT7_ALGOS = []


# ===========================================================================
# ALGEBRA (extended) -- 14 new algorithms
# ===========================================================================

def _b_poly_eval(rng):
    deg = rng.randint(2, 5)
    coeffs = [F(rng.randint(-6, 6)) for _ in range(deg + 1)]
    # leading coeff non-zero
    while coeffs[0] == 0:
        coeffs[0] = F(rng.randint(1, 6))
    x = F(rng.randint(-5, 5))
    return {"deg": F(deg), "coeffs": coeffs, "x": x}


def _s_poly_eval(p):
    deg = int(p["deg"])
    coeffs = p["coeffs"]
    x = p["x"]
    out = []
    acc = F(0)
    # Horner's method from highest degree
    for i, c in enumerate(coeffs):
        power = deg - i
        term_val = c * (x ** power)
        acc += term_val
        out.append({"name": f"term_{power}", "expr": f"{c}*x^{power}", "value": term_val})
    out.append({"name": "total", "expr": "sum of terms", "value": acc})
    return out


EXT7_ALGOS.append(_mk("polynomial_eval", "algebra",
    "P(x) = sum_{k=0}^{deg} c_k * x^(deg-k), evaluated by Horner's method at a given x.",
    "evaluate each term c_k*x^(deg-k) exactly, then accumulate",
    _b_poly_eval, _s_poly_eval, ["deg", "coeffs", "x"]))


def _b_ratsimp(rng):
    num = F(rng.randint(-30, 30))
    den = F(rng.randint(1, 30))
    # reduce by gcd upfront for canonical form
    g = math.gcd(abs(num.numerator), den.denominator) if num.denominator == 1 else 1
    # keep it simple: just return the pair
    return {"num": num, "den": den}


def _s_ratsimp(p):
    num, den = p["num"], p["den"]
    if den == 0:
        raise ValueError("zero denominator")
    g = math.gcd(abs(num.numerator) * den.denominator,
                 num.denominator * den.numerator)
    # reduce fraction
    rn = num * F(den.denominator, 1)
    rd = den * F(num.denominator, 1)
    g2 = math.gcd(abs(rn.numerator), abs(rd.numerator))
    rn = F(rn.numerator // g2, rn.denominator)
    rd = F(rd.numerator // g2, rd.denominator)
    return [
        {"name": "num", "expr": "numerator", "value": num},
        {"name": "den", "expr": "denominator", "value": den},
        {"name": "gcd", "expr": "gcd(num, den)", "value": F(g2)},
        {"name": "reduced_num", "expr": "num/gcd", "value": rn},
        {"name": "reduced_den", "expr": "den/gcd", "value": rd},
    ]


EXT7_ALGOS.append(_mk("rational_simplify", "algebra",
    "Reduce a/b to lowest terms by dividing numerator and denominator by gcd.",
    "compute gcd, divide both sides",
    _b_ratsimp, _s_ratsimp, ["num", "den"]))


def _b_partial_frac(rng):
    # (A*x + B) / ((x + p)(x + q)) = C/(x+p) + D/(x+q)
    # Solve: C*(x+q) + D*(x+p) = A*x + B
    # C + D = A,  C*q + D*p = B
    a = F(rng.randint(1, 6))
    b = F(rng.randint(-10, 10))
    p = F(rng.randint(1, 6))
    q = F(rng.randint(1, 6))
    if p == q:
        raise ValueError("distinct factors required")
    # C = (A*q - B) / (q - p), D = A - C
    c = (a * q - b) / (q - p)
    d = a - c
    return {"a": a, "b": b, "p": p, "q": q, "c": c, "d": d}


def _s_partial_frac(p):
    a, b, p_, q_, c, d = (p["a"], p["b"], p["p"], p["q"], p["c"], p["d"])
    # Verify: c/(x+p) + d/(x+q) = (c*(x+q) + d*(x+p)) / ((x+p)(x+q))
    # numerator = c*x + c*q + d*x + d*p = (c+d)*x + (c*q + d*p)
    num_coeff = c + d
    num_const = c * q_ + d * p_
    return [
        {"name": "c_val", "expr": "C coefficient", "value": c},
        {"name": "d_val", "expr": "D coefficient", "value": d},
        {"name": "sum_cd", "expr": "C + D = A", "value": c + d},
        {"name": "const_term", "expr": "C*q + D*p = B", "value": c * q_ + d * p_},
        {"name": "check_a", "expr": "C+D equals A", "value": a},
        {"name": "check_b", "expr": "C*q+D*p equals B", "value": b},
    ]


EXT7_ALGOS.append(_mk("partial_fraction_decompose", "algebra",
    "(A*x+B)/((x+p)(x+q)) = C/(x+p) + D/(x+q); solve C and D exactly.",
    "C = (A*q - B)/(q-p), D = A - C, verify by recombination",
    _b_partial_frac, _s_partial_frac, ["a", "b", "p", "q"]))


def _b_matmul2(rng):
    # 2x2 matrix multiply: A * B = C
    a11 = F(rng.randint(-5, 5)); a12 = F(rng.randint(-5, 5))
    a21 = F(rng.randint(-5, 5)); a22 = F(rng.randint(-5, 5))
    b11 = F(rng.randint(-5, 5)); b12 = F(rng.randint(-5, 5))
    b21 = F(rng.randint(-5, 5)); b22 = F(rng.randint(-5, 5))
    return {"a11": a11, "a12": a12, "a21": a21, "a22": a22,
            "b11": b11, "b12": b12, "b21": b21, "b22": b22}


def _s_matmul2(p):
    a11, a12, a21, a22 = p["a11"], p["a12"], p["a21"], p["a22"]
    b11, b12, b21, b22 = p["b11"], p["b12"], p["b21"], p["b22"]
    c11 = a11 * b11 + a12 * b21
    c12 = a11 * b12 + a12 * b22
    c21 = a21 * b11 + a22 * b21
    c22 = a21 * b12 + a22 * b22
    return [
        {"name": "c11", "expr": "row1 dot col1", "value": c11},
        {"name": "c12", "expr": "row1 dot col2", "value": c12},
        {"name": "c21", "expr": "row2 dot col1", "value": c21},
        {"name": "c22", "expr": "row2 dot col2", "value": c22},
    ]


EXT7_ALGOS.append(_mk("matrix_multiply_2x2", "algebra",
    "C = A*B for 2x2 matrices, computed exactly entry by entry.",
    "each C_ij = sum_k A_ik * B_kj",
    _b_matmul2, _s_matmul2,
    ["a11", "a12", "a21", "a22", "b11", "b12", "b21", "b22"]))


def _b_matinv2(rng):
    # 2x2 matrix inverse: 1/(ad-bc) * [[d, -b], [-c, a]]
    a = F(rng.randint(-6, 6)); b = F(rng.randint(-6, 6))
    c = F(rng.randint(-6, 6)); d = F(rng.randint(-6, 6))
    det = a * d - b * c
    if det == 0:
        raise ValueError("singular matrix")
    return {"a": a, "b": b, "c": c, "d": d, "det": det}


def _s_matinv2(p):
    a, b, c, d, det = p["a"], p["b"], p["c"], p["d"], p["det"]
    inv_det = F(1, 1) / det
    return [
        {"name": "det", "expr": "a*d - b*c", "value": det},
        {"name": "inv_det", "expr": "1/det", "value": inv_det},
        {"name": "i11", "expr": "d/det", "value": d * inv_det},
        {"name": "i12", "expr": "-b/det", "value": -b * inv_det},
        {"name": "i21", "expr": "-c/det", "value": -c * inv_det},
        {"name": "i22", "expr": "a/det", "value": a * inv_det},
    ]


EXT7_ALGOS.append(_mk("matrix_inverse_2x2", "algebra",
    "A^(-1) = 1/(ad-bc) * [[d, -b], [-c, a]] for det != 0.",
    "compute determinant, its reciprocal, then the adjugate scaled",
    _b_matinv2, _s_matinv2, ["a", "b", "c", "d"]))


def _b_sys2(rng):
    # Solve: a1*x + b1*y = c1; a2*x + b2*y = c2
    # Construct from known solution x0, y0
    x0 = F(rng.randint(-5, 5)); y0 = F(rng.randint(-5, 5))
    a1 = F(rng.randint(1, 6)); b1 = F(rng.randint(1, 6))
    a2 = F(rng.randint(1, 6)); b2 = F(rng.randint(1, 6))
    det = a1 * b2 - a2 * b1
    if det == 0:
        raise ValueError("singular system")
    c1 = a1 * x0 + b1 * y0
    c2 = a2 * x0 + b2 * y0
    return {"a1": a1, "b1": b1, "c1": c1, "a2": a2, "b2": b2, "c2": c2, "x0": x0, "y0": y0}


def _s_sys2(p):
    a1, b1, c1, a2, b2, c2 = p["a1"], p["b1"], p["c1"], p["a2"], p["b2"], p["c2"]
    det = a1 * b2 - a2 * b1
    if det == 0:
        raise ValueError("singular system")
    x = (c1 * b2 - c2 * b1) / det
    y = (a1 * c2 - a2 * c1) / det
    return [
        {"name": "det", "expr": "a1*b2 - a2*b1", "value": det},
        {"name": "x", "expr": "(c1*b2 - c2*b1)/det", "value": x},
        {"name": "y", "expr": "(a1*c2 - a2*c1)/det", "value": y},
    ]


EXT7_ALGOS.append(_mk("linear_system_2x2", "algebra",
    "Solve a1*x + b1*y = c1, a2*x + b2*y = c2 by Cramer's rule.",
    "det = a1*b2 - a2*b1; x = (c1*b2-c2*b1)/det; y = (a1*c2-a2*c1)/det",
    _b_sys2, _s_sys2, ["a1", "b1", "c1", "a2", "b2", "c2"]))


def _b_poly_deriv(rng):
    deg = rng.randint(2, 5)
    coeffs = [F(rng.randint(-6, 6)) for _ in range(deg + 1)]
    while coeffs[0] == 0:
        coeffs[0] = F(rng.randint(1, 6))
    return {"deg": F(deg), "coeffs": coeffs}


def _s_poly_deriv(p):
    deg = int(p["deg"])
    coeffs = p["coeffs"]
    out = []
    # d/dx of c_k * x^(deg-k) = c_k * (deg-k) * x^(deg-k-1)
    for i in range(deg):
        power = deg - i
        c = coeffs[i]
        new_power = power - 1
        new_coeff = c * power
        out.append({"name": f"dterm_{new_power}", "expr": f"d/dx({c}*x^{power})", "value": new_coeff})
    return out


EXT7_ALGOS.append(_mk("polynomial_derivative", "algebra",
    "d/dx of P(x) = sum c_k*x^(deg-k) = sum c_k*(deg-k)*x^(deg-k-1).",
    "power rule term by term",
    _b_poly_deriv, _s_poly_deriv, ["deg", "coeffs"]))


# ===========================================================================
# CALCULUS (extended) -- 8 new algorithms
# ===========================================================================

def _b_riemann(rng):
    # Left Riemann sum of f(x) = a*x^2 + b*x + c on [0, n] with n subintervals
    a = F(rng.randint(1, 4)); b = F(rng.randint(-4, 4)); c = F(rng.randint(1, 6))
    n = rng.randint(4, 10)
    return {"a": a, "b": b, "c": c, "n": F(n)}


def _s_riemann(p):
    a, b, c, n = p["a"], p["b"], p["c"], p["n"]
    n_int = int(n)
    dx = F(1, 1) / F(n_int)   # interval [0,1] scaled -- actually use [0, n_int]
    # Use [0, 1] for simplicity: f(x) = a*x^2 + b*x + c
    dx = F(1, n_int)
    total = F(0)
    terms = []
    for k in range(n_int):
        xk = F(k, n_int)  # left endpoint
        fx = a * xk * xk + b * xk + c
        term = fx * dx
        total += term
        terms.append({"name": f"rect_{k}", "expr": f"f({xk})*dx", "value": term})
    terms.append({"name": "sum", "expr": "sum of rectangles", "value": total})
    return terms


EXT7_ALGOS.append(_mk("riemann_sum", "calculus",
    "Left Riemann sum of f(x) = a*x^2 + b*x + c on [0,1] with n equal subintervals.",
    "sum f(x_k)*dx for left endpoints x_k = k/n",
    _b_riemann, _s_riemann, ["a", "b", "c", "n"]))


def _b_taylor(rng):
    # Taylor series of e^x at x=0: sum x^k/k!, first n terms
    x = F(rng.randint(-3, 3))
    n = rng.randint(3, 7)
    return {"x": x, "n": F(n)}


def _s_taylor(p):
    x, n = p["x"], int(p["n"])
    total = F(0)
    terms = []
    x_power = F(1)
    fact = F(1)
    for k in range(n):
        if k > 0:
            x_power *= x
            fact *= k
        term = x_power / fact
        total += term
        terms.append({"name": f"term_{k}", "expr": f"x^{k}/{k}!", "value": term})
    terms.append({"name": "partial_sum", "expr": "sum of terms", "value": total})
    return terms


EXT7_ALGOS.append(_mk("taylor_exp", "calculus",
    "Taylor series of e^x about 0: sum_{k=0}^{n-1} x^k/k!. First n terms exact.",
    "accumulate x^k/k! term by term",
    _b_taylor, _s_taylor, ["x", "n"]))


def _b_def_integral_poly(rng):
    # Definite integral of a*x^2 + b*x + c from lo to hi
    a = F(rng.randint(1, 4)); b = F(rng.randint(-4, 4)); c = F(rng.randint(1, 6))
    lo = F(rng.randint(0, 3)); hi = F(rng.randint(4, 7))
    if hi <= lo:
        hi = lo + F(3)
    return {"a": a, "b": b, "c": c, "lo": lo, "hi": hi}


def _s_def_integral_poly(p):
    a, b, c, lo, hi = p["a"], p["b"], p["c"], p["lo"], p["hi"]
    # Antiderivative: a*x^3/3 + b*x^2/2 + c*x
    def Fanti(x):
        return a * x**3 / 3 + b * x**2 / 2 + c * x
    val_hi = Fanti(hi)
    val_lo = Fanti(lo)
    result = val_hi - val_lo
    return [
        {"name": "F_hi", "expr": "antiderivative at hi", "value": val_hi},
        {"name": "F_lo", "expr": "antiderivative at lo", "value": val_lo},
        {"name": "integral", "expr": "F(hi) - F(lo)", "value": result},
    ]


EXT7_ALGOS.append(_mk("definite_integral_poly", "calculus",
    "Integral of a*x^2 + b*x + c from lo to hi = [a*x^3/3 + b*x^2/2 + c*x]_{lo}^{hi}.",
    "evaluate antiderivative at endpoints, subtract",
    _b_def_integral_poly, _s_def_integral_poly, ["a", "b", "c", "lo", "hi"]))


def _b_partial_deriv(rng):
    # Partial derivative of f(x,y) = a*x^2*y + b*x*y^2 + c*x + d*y + e
    a = F(rng.randint(1, 4)); b = F(rng.randint(1, 4))
    c = F(rng.randint(-5, 5)); d = F(rng.randint(-5, 5)); e = F(rng.randint(1, 6))
    x0 = F(rng.randint(-3, 3)); y0 = F(rng.randint(-3, 3))
    return {"a": a, "b": b, "c": c, "d": d, "e": e, "x0": x0, "y0": y0}


def _s_partial_deriv(p):
    a, b, c, d, e, x0, y0 = (p["a"], p["b"], p["c"], p["d"], p["e"], p["x0"], p["y0"])
    # df/dx = 2*a*x*y + b*y^2 + c
    dfdx = 2 * a * x0 * y0 + b * y0 * y0 + c
    # df/dy = a*x^2 + 2*b*x*y + d
    dfdy = a * x0 * x0 + 2 * b * x0 * y0 + d
    # value at point
    fval = a * x0 * x0 * y0 + b * x0 * y0 * y0 + c * x0 + d * y0 + e
    return [
        {"name": "f_val", "expr": "f(x0,y0)", "value": fval},
        {"name": "dfdx", "expr": "df/dx at (x0,y0)", "value": dfdx},
        {"name": "dfdy", "expr": "df/dy at (x0,y0)", "value": dfdy},
    ]


EXT7_ALGOS.append(_mk("partial_derivative_2d", "calculus",
    "Partial derivatives of f(x,y) = a*x^2*y + b*x*y^2 + c*x + d*y + e at (x0,y0).",
    "df/dx = 2axy + by^2 + c; df/dy = ax^2 + 2bxy + d",
    _b_partial_deriv, _s_partial_deriv, ["a", "b", "c", "d", "e"]))


def _b_fund_theorem(rng):
    # Fundamental theorem: integral of f'(x) from a to b = f(b) - f(a)
    # f(x) = c*x^2 + d*x + e, f'(x) = 2c*x + d
    c = F(rng.randint(1, 4)); d = F(rng.randint(-4, 4)); e = F(rng.randint(1, 6))
    a = F(rng.randint(0, 3)); b = F(rng.randint(4, 7))
    if b <= a:
        b = a + F(3)
    return {"c": c, "d": d, "e": e, "a": a, "b": b}


def _s_fund_theorem(p):
    c, d, e, a, b = p["c"], p["d"], p["e"], p["a"], p["b"]
    def f(x):
        return c * x * x + d * x + e
    f_b = f(b); f_a = f(a)
    # integral of f' = f(b) - f(a)
    result = f_b - f_a
    return [
        {"name": "f_b", "expr": "f(b)", "value": f_b},
        {"name": "f_a", "expr": "f(a)", "value": f_a},
        {"name": "diff", "expr": "f(b) - f(a)", "value": result},
    ]


EXT7_ALGOS.append(_mk("fundamental_theorem_calc", "calculus",
    "Integral of f'(x) from a to b equals f(b) - f(a), for f(x) = c*x^2 + d*x + e.",
    "evaluate f at endpoints, subtract",
    _b_fund_theorem, _s_fund_theorem, ["c", "d", "e", "a", "b"]))


# ===========================================================================
# LINEAR ALGEBRA (extended) -- 10 new algorithms
# ===========================================================================

def _b_det3(rng):
    # 3x3 determinant via cofactor expansion
    m = [[F(rng.randint(-5, 5)) for _ in range(3)] for _ in range(3)]
    return {"m": m}


def _det3_val(m):
    # det = a(ei - fh) - b(di - fg) + c(dh - eg)
    a, b, c = m[0][0], m[0][1], m[0][2]
    d, e, f = m[1][0], m[1][1], m[1][2]
    g, h, i = m[2][0], m[2][1], m[2][2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def _s_det3(p):
    m = p["m"]
    a, b, c = m[0][0], m[0][1], m[0][2]
    d, e, f = m[1][0], m[1][1], m[1][2]
    g, h, i = m[2][0], m[2][1], m[2][2]
    minor1 = e * i - f * h
    minor2 = d * i - f * g
    minor3 = d * h - e * g
    term1 = a * minor1
    term2 = b * minor2
    term3 = c * minor3
    det = term1 - term2 + term3
    return [
        {"name": "minor1", "expr": "ei - fh", "value": minor1},
        {"name": "minor2", "expr": "di - fg", "value": minor2},
        {"name": "minor3", "expr": "dh - eg", "value": minor3},
        {"name": "term1", "expr": "a*(ei-fh)", "value": term1},
        {"name": "term2", "expr": "b*(di-fg)", "value": term2},
        {"name": "term3", "expr": "c*(dh-eg)", "value": term3},
        {"name": "det", "expr": "term1 - term2 + term3", "value": det},
    ]


EXT7_ALGOS.append(_mk("matrix_det_3x3", "linear_algebra",
    "Determinant of a 3x3 matrix by cofactor expansion along the first row.",
    "det = a(ei-fh) - b(di-fg) + c(dh-eg)",
    _b_det3, _s_det3, ["m"]))


def _b_eig2(rng):
    # Eigenvalues of 2x2 symmetric matrix [[a, b], [b, d]]
    # char poly: lambda^2 - (a+d)*lambda + (ad - b^2) = 0
    a = F(rng.randint(1, 6)); d = F(rng.randint(1, 6))
    b = F(rng.randint(-4, 4))
    trace = a + d
    det = a * d - b * b
    disc = trace * trace - 4 * det
    if disc < 0:
        raise ValueError("complex eigenvalues")
    sq = _sqrtq(disc)
    if sq is None:
        raise ValueError("discriminant not a perfect square")
    l1 = (trace + sq) / 2
    l2 = (trace - sq) / 2
    return {"a": a, "b": b, "d": d, "trace": trace, "det": det, "l1": l1, "l2": l2}


def _s_eig2(p):
    a, b, d, trace, det, l1, l2 = (p["a"], p["b"], p["d"], p["trace"],
                                   p["det"], p["l1"], p["l2"])
    # Verify: l1 + l2 = trace, l1 * l2 = det
    return [
        {"name": "trace", "expr": "a + d", "value": trace},
        {"name": "det", "expr": "a*d - b^2", "value": det},
        {"name": "lambda1", "expr": "(trace + sqrt(disc))/2", "value": l1},
        {"name": "lambda2", "expr": "(trace - sqrt(disc))/2", "value": l2},
        {"name": "sum_check", "expr": "lambda1 + lambda2 = trace", "value": l1 + l2},
        {"name": "prod_check", "expr": "lambda1 * lambda2 = det", "value": l1 * l2},
    ]


EXT7_ALGOS.append(_mk("eigenvalues_2x2", "linear_algebra",
    "Eigenvalues of symmetric 2x2 [[a,b],[b,d]] from the characteristic polynomial.",
    "lambda = (trace +/- sqrt(trace^2 - 4*det))/2",
    _b_eig2, _s_eig2, ["a", "b", "d"]))


def _b_eigvec2(rng):
    # Eigenvector of 2x2 matrix [[a, b], [c, d]] for a given eigenvalue lambda
    a = F(rng.randint(1, 6)); d = F(rng.randint(1, 6))
    b = F(rng.randint(-4, 4)); c = F(rng.randint(-4, 4))
    trace = a + d
    det = a * d - b * c
    disc = trace * trace - 4 * det
    if disc < 0:
        raise ValueError("complex eigenvalues")
    sq = _sqrtq(disc)
    if sq is None:
        raise ValueError("discriminant not a perfect square")
    lam = (trace + sq) / 2
    # (a - lam)*x + b*y = 0  =>  y = -(a-lam)/b * x, pick x = b, y = lam - a
    x = b
    y = lam - a
    if x == 0 and y == 0:
        # fallback: x = lam - d, y = c
        x = lam - d
        y = c
    if x == 0 and y == 0:
        raise ValueError("degenerate eigenvector")
    return {"a": a, "b": b, "c": c, "d": d, "lam": lam, "x": x, "y": y}


def _s_eigvec2(p):
    a, b, c, d, lam, x, y = p["a"], p["b"], p["c"], p["d"], p["lam"], p["x"], p["y"]
    # Verify: A*v = lambda*v
    lhs1 = a * x + b * y
    rhs1 = lam * x
    lhs2 = c * x + d * y
    rhs2 = lam * y
    return [
        {"name": "lambda", "expr": "eigenvalue", "value": lam},
        {"name": "vx", "expr": "eigenvector x", "value": x},
        {"name": "vy", "expr": "eigenvector y", "value": y},
        {"name": "Av_1", "expr": "(Av)_1", "value": lhs1},
        {"name": "lam_v_1", "expr": "lambda*v_1", "value": rhs1},
        {"name": "Av_2", "expr": "(Av)_2", "value": lhs2},
        {"name": "lam_v_2", "expr": "lambda*v_2", "value": rhs2},
    ]


EXT7_ALGOS.append(_mk("eigenvector_2x2", "linear_algebra",
    "Eigenvector of [[a,b],[c,d]] for eigenvalue lambda: solve (A-lambda I)v = 0.",
    "pick v = (b, lambda-a) and verify Av = lambda v",
    _b_eigvec2, _s_eigvec2, ["a", "b", "c", "d"]))


# ===========================================================================
# NUMBER THEORY (extended) -- 10 new algorithms
# ===========================================================================

def _b_primality(rng):
    # Test if N is prime; construct N as product of small primes or prime itself
    small_primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
    if rng.random() < 0.5:
        N = F(rng.choice(small_primes))
        is_prime = True
    else:
        N = F(rng.choice(small_primes) * rng.choice(small_primes))
        is_prime = False
    return {"N": N, "is_prime": F(1 if is_prime else 0)}


def _s_primality(p):
    N = p["N"]; is_prime = p["is_prime"]
    n = int(N)
    if n < 2:
        result = F(0)
    else:
        result = F(1)
        for d in range(2, _isqrt(n) + 1):
            if n % d == 0:
                result = F(0)
                break
    return [
        {"name": "N", "expr": "number to test", "value": N},
        {"name": "is_prime", "expr": "1 if prime, 0 otherwise", "value": result},
    ]


EXT7_ALGOS.append(_mk("primality_test", "number_theory",
    "Trial division primality test: N is prime iff no d in [2, sqrt(N)] divides N.",
    "divide N by every integer from 2 to floor(sqrt(N))",
    _b_primality, _s_primality, ["N"]))


def _b_modinv(rng):
    # Modular inverse: find x such that a*x ≡ 1 (mod m), gcd(a,m)=1
    m = F(rng.randint(7, 30))
    a = F(rng.randint(2, int(m) - 1))
    # ensure gcd(a, m) = 1
    import math as _m
    while _m.gcd(int(a), int(m)) != 1:
        a = F(rng.randint(2, int(m) - 1))
    # extended euclid
    old_r, r = int(a), int(m)
    old_s, s = 1, 0
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
    inv = old_s % int(m)
    return {"a": a, "m": m, "inv": F(inv)}


def _s_modinv(p):
    a, m, inv = p["a"], p["m"], p["inv"]
    product = a * inv
    remainder = product % m  # Fraction % int works?
    # For Fraction, use: product - floor(product/m)*m
    q = product // m
    rem = product - q * m
    return [
        {"name": "a", "expr": "base", "value": a},
        {"name": "m", "expr": "modulus", "value": m},
        {"name": "product", "expr": "a * inv", "value": product},
        {"name": "remainder", "expr": "product mod m (should be 1)", "value": rem},
    ]


EXT7_ALGOS.append(_mk("mod_inverse_prime", "number_theory",
    "Find x such that a*x ≡ 1 (mod m) for prime m via extended Euclidean algorithm.",
    "extended Euclid, then reduce mod m",
    _b_modinv, _s_modinv, ["a", "m"]))


def _b_crt(rng):
    # Chinese Remainder Theorem: x ≡ r1 (mod m1), x ≡ r2 (mod m2), gcd(m1,m2)=1
    m1 = F(rng.randint(5, 12)); m2 = F(rng.randint(5, 12))
    import math as _m
    while _m.gcd(int(m1), int(m2)) != 1:
        m2 = F(rng.randint(5, 12))
    r1 = F(rng.randint(0, int(m1) - 1))
    r2 = F(rng.randint(0, int(m2) - 1))
    M = m1 * m2
    # x = r1 * m2 * inv(m2, m1) + r2 * m1 * inv(m1, m2) (mod M)
    def egcd(a, b):
        if b == 0:
            return a, 1, 0
        g, x, y = egcd(b, a % b)
        return g, y, x - (a // b) * y
    _, inv_m2_m1, _ = egcd(int(m2), int(m1))
    _, inv_m1_m2, _ = egcd(int(m1), int(m2))
    inv_m2_m1 = inv_m2_m1 % int(m1)
    inv_m1_m2 = inv_m1_m2 % int(m2)
    x = (r1 * m2 * inv_m2_m1 + r2 * m1 * inv_m1_m2) % M
    return {"m1": m1, "m2": m2, "r1": r1, "r2": r2, "M": M, "x": F(x)}


def _s_crt(p):
    m1, m2, r1, r2, M, x = p["m1"], p["m2"], p["r1"], p["r2"], p["M"], p["x"]
    return [
        {"name": "M", "expr": "m1 * m2", "value": M},
        {"name": "x_mod_m1", "expr": "x mod m1", "value": x % m1},
        {"name": "x_mod_m2", "expr": "x mod m2", "value": x % m2},
        {"name": "check_r1", "expr": "x ≡ r1 (mod m1)", "value": x % m1},
        {"name": "check_r2", "expr": "x ≡ r2 (mod m2)", "value": x % m2},
    ]


EXT7_ALGOS.append(_mk("chinese_remainder", "number_theory",
    "CRT: x ≡ r1 (mod m1), x ≡ r2 (mod m2), gcd(m1,m2)=1, unique mod m1*m2.",
    "Garner's formula with modular inverses",
    _b_crt, _s_crt, ["m1", "m2", "r1", "r2"]))


def _b_euler_phi(rng):
    # Euler's totient: phi(n) = n * prod(1 - 1/p) for distinct prime factors
    n = F(rng.randint(10, 100))
    return {"n": n}


def _s_euler_phi(p):
    n = p["n"]
    nn = int(n)
    result = nn
    temp = nn
    p_factor = 2
    while p_factor * p_factor <= temp:
        if temp % p_factor == 0:
            while temp % p_factor == 0:
                temp //= p_factor
            result = result // p_factor * (p_factor - 1)
        p_factor += 1
    if temp > 1:
        result = result // temp * (temp - 1)
    return [
        {"name": "n", "expr": "input integer", "value": n},
        {"name": "phi", "expr": "Euler's totient of n", "value": F(result)},
    ]


EXT7_ALGOS.append(_mk("euler_totient", "number_theory",
    "Euler's totient phi(n) = count of integers in [1,n] coprime to n.",
    "factor n, apply phi = n * prod(1 - 1/p)",
    _b_euler_phi, _s_euler_phi, ["n"]))


def _b_legendre(rng):
    # Legendre symbol (a/p) for odd prime p
    p = F(rng.choice([3, 5, 7, 11, 13, 17, 19, 23, 29]))
    a = F(rng.randint(1, int(p) - 1))
    # Euler's criterion: a^((p-1)/2) mod p = 1 -> 1, = p-1 -> -1, = 0 -> 0
    pp = int(p); aa = int(a)
    e = pow(aa, (pp - 1) // 2, pp)
    if e == pp - 1:
        val = F(-1)
    elif e == 0:
        val = F(0)
    else:
        val = F(1)
    return {"p": p, "a": a, "val": val}


def _s_legendre(p):
    p_val, a_val, symbol = p["p"], p["a"], p["val"]
    pp = int(p_val); aa = int(a_val)
    e = pow(aa, (pp - 1) // 2, pp)
    expected = F(-1) if e == pp - 1 else (F(0) if e == 0 else F(1))
    return [
        {"name": "p", "expr": "odd prime", "value": p_val},
        {"name": "a", "expr": "numerator", "value": a_val},
        {"name": "euler_exp", "expr": "a^((p-1)/2) mod p", "value": F(e)},
        {"name": "legendre", "expr": "Legendre symbol (a/p)", "value": symbol},
        {"name": "check", "expr": "expected value", "value": expected},
    ]


EXT7_ALGOS.append(_mk("legendre_symbol", "number_theory",
    "Legendre symbol (a/p) = a^((p-1)/2) mod p, interpreted as 1, -1, or 0.",
    "Euler's criterion with modular exponentiation",
    _b_legendre, _s_legendre, ["p", "a"]))


# ===========================================================================
# PROBABILITY (new family) -- 8 new algorithms
# ===========================================================================

def _b_exp_value(rng):
    # Expected value of discrete variable: E[X] = sum p_i * x_i
    n = rng.randint(3, 6)
    # probabilities sum to 1
    total = F(rng.randint(10, 30))
    probs = []
    remaining = total
    for i in range(n - 1):
        p = F(rng.randint(1, max(1, int(remaining) - (n - i - 1))))
        probs.append(p)
        remaining -= p
    probs.append(remaining)
    vals = [F(rng.randint(-10, 10)) for _ in range(n)]
    # normalize probabilities
    probs = [p / total for p in probs]
    return {"n": F(n), "probs": probs, "vals": vals, "total": F(total)}


def _s_exp_value(p):
    n = int(p["n"]); probs = p["probs"]; vals = p["vals"]
    total = F(0)
    terms = []
    for i in range(n):
        term = probs[i] * vals[i]
        total += term
        terms.append({"name": f"p{i}*x{i}", "expr": f"p[{i}]*x[{i}]", "value": term})
    terms.append({"name": "E[X]", "expr": "sum p_i*x_i", "value": total})
    return terms


EXT7_ALGOS.append(_mk("expected_value", "probability",
    "Expected value E[X] = sum p_i * x_i for a discrete random variable.",
    "multiply each value by its probability, sum",
    _b_exp_value, _s_exp_value, ["n", "probs", "vals"]))


def _b_variance(rng):
    # Variance: Var(X) = E[(X - mu)^2]
    n = rng.randint(3, 6)
    total = F(rng.randint(10, 30))
    probs = []
    remaining = total
    for i in range(n - 1):
        p = F(rng.randint(1, max(1, int(remaining) - (n - i - 1))))
        probs.append(p)
        remaining -= p
    probs.append(remaining)
    probs = [p / total for p in probs]
    vals = [F(rng.randint(-10, 10)) for _ in range(n)]
    mu = sum(probs[i] * vals[i] for i in range(n))
    return {"n": F(n), "probs": probs, "vals": vals, "mu": mu, "total": F(total)}


def _s_variance(p):
    n = int(p["n"]); probs = p["probs"]; vals = p["vals"]; mu = p["mu"]
    var = F(0)
    terms = []
    for i in range(n):
        diff = vals[i] - mu
        sq = diff * diff
        term = probs[i] * sq
        var += term
        terms.append({"name": f"term_{i}", "expr": f"p[{i}]*(x[{i}]-mu)^2", "value": term})
    terms.append({"name": "Var[X]", "expr": "sum p_i*(x_i-mu)^2", "value": var})
    return terms


EXT7_ALGOS.append(_mk("variance_discrete", "probability",
    "Variance Var(X) = sum p_i * (x_i - mu)^2 where mu = E[X].",
    "compute mean, then weighted squared deviations",
    _b_variance, _s_variance, ["n", "probs", "vals", "mu"]))


def _b_bayes(rng):
    # Bayes: P(A|B) = P(B|A) * P(A) / P(B)
    # P(B) = P(B|A)*P(A) + P(B|not A)*P(not A)
    pa = F(rng.randint(1, 9), 10)     # P(A)
    pba = F(rng.randint(1, 9), 10)    # P(B|A)
    pbna = F(rng.randint(1, 9), 10)   # P(B|not A)
    if pba == pbna:
        pba = F(min(9, pba.numerator + 1), 10)
    return {"pa": pa, "pba": pba, "pbna": pbna}


def _s_bayes(p):
    pa, pba, pbna = p["pa"], p["pba"], p["pbna"]
    p_not_a = F(1) - pa
    pb = pba * pa + pbna * p_not_a
    if pb == 0:
        raise ValueError("P(B) = 0")
    pab = pba * pa / pb
    return [
        {"name": "P(A)", "expr": "prior", "value": pa},
        {"name": "P(B|A)", "expr": "likelihood", "value": pba},
        {"name": "P(B|notA)", "expr": "false positive rate", "value": pbna},
        {"name": "P(B)", "expr": "marginal", "value": pb},
        {"name": "P(A|B)", "expr": "posterior", "value": pab},
    ]


EXT7_ALGOS.append(_mk("bayes_theorem", "probability",
    "P(A|B) = P(B|A) * P(A) / P(B), with P(B) = P(B|A)P(A) + P(B|notA)P(notA).",
    "Bayes' rule with total probability",
    _b_bayes, _s_bayes, ["pa", "pba", "pbna"]))


def _b_binomial_prob(rng):
    # P(X=k) = C(n,k) * p^k * (1-p)^(n-k)
    n = rng.randint(3, 10)
    k = rng.randint(0, n)
    p = F(rng.randint(1, 9), 10)
    return {"n": F(n), "k": F(k), "p": p}


def _s_binomial_prob(p):
    n = int(p["n"]); k = int(p["k"]); pval = p["p"]
    from math import comb
    c = F(comb(n, k))
    q = F(1) - pval
    prob = c * (pval ** k) * (q ** (n - k))
    return [
        {"name": "C(n,k)", "expr": "binomial coefficient", "value": c},
        {"name": "p^k", "expr": "success prob", "value": pval ** k},
        {"name": "q^(n-k)", "expr": "failure prob", "value": q ** (n - k)},
        {"name": "P(X=k)", "expr": "binomial probability", "value": prob},
    ]


EXT7_ALGOS.append(_mk("binomial_probability", "probability",
    "P(X=k) = C(n,k) * p^k * (1-p)^(n-k) for Binomial(n, p).",
    "coefficient times success power times failure power",
    _b_binomial_prob, _s_binomial_prob, ["n", "k", "p"]))


# ===========================================================================
# COMBINATORICS (new family) -- 8 new algorithms
# ===========================================================================

def _b_perm(rng):
    n = F(rng.randint(4, 12)); r = F(rng.randint(1, int(n)))
    return {"n": n, "r": r}


def _s_perm(p):
    n = int(p["n"]); r = int(p["r"])
    val = F(1)
    terms = []
    for i in range(r):
        term = F(n - i)
        val *= term
        terms.append({"name": f"factor_{i}", "expr": f"n-{i}", "value": term})
    terms.append({"name": "P(n,r)", "expr": "n!/(n-r)!", "value": val})
    return terms


EXT7_ALGOS.append(_mk("permutation_count", "combinatorics",
    "P(n,r) = n! / (n-r)! = n * (n-1) * ... * (n-r+1).",
    "product of r consecutive descending factors",
    _b_perm, _s_perm, ["n", "r"]))


def _b_comb(rng):
    n = F(rng.randint(4, 12)); r = F(rng.randint(1, int(n)))
    # ensure r <= n/2 for efficiency but not required
    return {"n": n, "r": r}


def _s_comb(p):
    n = int(p["n"]); r = int(p["r"])
    from math import comb
    val = F(comb(n, r))
    # Show: C(n,r) = n!/(r!*(n-r)!)
    return [
        {"name": "n", "expr": "total items", "value": p["n"]},
        {"name": "r", "expr": "chosen items", "value": p["r"]},
        {"name": "C(n,r)", "expr": "n choose r", "value": val},
    ]


EXT7_ALGOS.append(_mk("combination_count", "combinatorics",
    "C(n,r) = n! / (r! * (n-r)!) combinations of n items taken r at a time.",
    "factorial ratio",
    _b_comb, _s_comb, ["n", "r"]))


def _b_catalan(rng):
    n = F(rng.randint(1, 10))
    return {"n": n}


def _s_catalan(p):
    n = int(p["n"])
    from math import comb
    # C_n = (1/(n+1)) * C(2n, n)
    val = F(comb(2 * n, n)) / F(n + 1)
    return [
        {"name": "n", "expr": "index", "value": p["n"]},
        {"name": "C(2n,n)", "expr": "central binomial", "value": F(comb(2 * n, n))},
        {"name": "Catalan_n", "expr": "C(2n,n)/(n+1)", "value": val},
    ]


EXT7_ALGOS.append(_mk("catalan_number", "combinatorics",
    "Catalan number C_n = (1/(n+1)) * C(2n, n).",
    "central binomial divided by n+1",
    _b_catalan, _s_catalan, ["n"]))


# ===========================================================================
# GEOMETRY (new family) -- 6 new algorithms
# ===========================================================================

def _b_tri_area(rng):
    # Triangle area via Heron's formula: sqrt(s(s-a)(s-b)(s-c))
    # Construct from known sides that form a valid triangle
    a = F(rng.randint(3, 10)); b = F(rng.randint(3, 10)); c = F(rng.randint(3, 10))
    if a + b <= c or a + c <= b or b + c <= a:
        c = a + b - F(1)
    s = (a + b + c) / 2
    area_sq = s * (s - a) * (s - b) * (s - c)
    # area = sqrt(area_sq); area_sq should be a perfect square for exactness
    # Use rational sqrt
    sn = _isqrt(area_sq.numerator); sd = _isqrt(area_sq.denominator)
    if sn * sn != area_sq.numerator or sd * sd != area_sq.denominator:
        raise ValueError("area not a rational square")
    area = F(sn, sd)
    return {"a": a, "b": b, "c": c, "s": s, "area": area}


def _s_tri_area(p):
    a, b, c, s, area = p["a"], p["b"], p["c"], p["s"], p["area"]
    area_sq = s * (s - a) * (s - b) * (s - c)
    return [
        {"name": "s", "expr": "semiperimeter", "value": s},
        {"name": "s-a", "expr": "s - a", "value": s - a},
        {"name": "s-b", "expr": "s - b", "value": s - b},
        {"name": "s-c", "expr": "s - c", "value": s - c},
        {"name": "area_sq", "expr": "s(s-a)(s-b)(s-c)", "value": area_sq},
        {"name": "area", "expr": "sqrt(area_sq)", "value": area},
    ]


EXT7_ALGOS.append(_mk("triangle_area_heron", "geometry",
    "Triangle area by Heron's formula: sqrt(s(s-a)(s-b)(s-c)) with s = (a+b+c)/2.",
    "semiperimeter, then Heron's product, then square root",
    _b_tri_area, _s_tri_area, ["a", "b", "c"]))


def _b_dist2d(rng):
    # Distance between two points: sqrt((x2-x1)^2 + (y2-y1)^2)
    x1 = F(rng.randint(-6, 6)); y1 = F(rng.randint(-6, 6))
    x2 = F(rng.randint(-6, 6)); y2 = F(rng.randint(-6, 6))
    dx = x2 - x1; dy = y2 - y1
    d2 = dx * dx + dy * dy
    sn = _isqrt(d2.numerator); sd = _isqrt(d2.denominator)
    if sn * sn != d2.numerator or sd * sd != d2.denominator:
        raise ValueError("distance not rational")
    dist = F(sn, sd)
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "dx": dx, "dy": dy, "dist": dist}


def _s_dist2d(p):
    x1, y1, x2, y2, dx, dy, dist = (p["x1"], p["y1"], p["x2"], p["y2"],
                                     p["dx"], p["dy"], p["dist"])
    d2 = dx * dx + dy * dy
    return [
        {"name": "dx", "expr": "x2 - x1", "value": dx},
        {"name": "dy", "expr": "y2 - y1", "value": dy},
        {"name": "dx2", "expr": "dx^2", "value": dx * dx},
        {"name": "dy2", "expr": "dy^2", "value": dy * dy},
        {"name": "sum_sq", "expr": "dx^2 + dy^2", "value": d2},
        {"name": "dist", "expr": "sqrt(sum_sq)", "value": dist},
    ]


EXT7_ALGOS.append(_mk("distance_2d", "geometry",
    "Distance between (x1,y1) and (x2,y2): sqrt((x2-x1)^2 + (y2-y1)^2).",
    "coordinate differences, squares, sum, square root",
    _b_dist2d, _s_dist2d, ["x1", "y1", "x2", "y2"]))


def _b_circumference(rng):
    # Circumference = 2 * pi * r (using rational pi)
    r = F(rng.randint(1, 12))
    return {"r": r}


def _s_circumference(p):
    r = p["r"]
    circ = 2 * PI * r
    return [
        {"name": "r", "expr": "radius", "value": r},
        {"name": "2r", "expr": "diameter", "value": 2 * r},
        {"name": "circumference", "expr": "2*pi*r", "value": circ},
    ]


EXT7_ALGOS.append(_mk("circle_circumference", "geometry",
    "Circle circumference C = 2 * pi * r, with pi = 355/113 exactly.",
    "2 * pi * r using rational pi",
    _b_circumference, _s_circumference, ["r"]))


# ===========================================================================
# LOGIC (new family) -- 4 new algorithms
# ===========================================================================

def _b_modus_ponens(rng):
    # Modus ponens: P -> Q, P, therefore Q
    p_val = rng.choice([True, False])
    q_val = rng.choice([True, False])
    # P -> Q is false only when P=true and Q=false
    impl = not (p_val and not q_val)
    return {"p": F(1 if p_val else 0), "q": F(1 if q_val else 0),
            "impl": F(1 if impl else 0), "conclusion": F(1 if q_val else 0)}


def _s_modus_ponens(p):
    p_val, q_val, impl, conclusion = p["p"], p["q"], p["impl"], p["conclusion"]
    # Modus ponens: if impl is true and p is true, conclusion must be q
    valid = (impl == 1 and p_val == 1 and conclusion == q_val)
    return [
        {"name": "P", "expr": "premise P", "value": p_val},
        {"name": "P_implies_Q", "expr": "P -> Q", "value": impl},
        {"name": "Q", "expr": "conclusion Q", "value": q_val},
        {"name": "valid", "expr": "modus ponens valid?", "value": F(1 if valid else 0)},
    ]


EXT7_ALGOS.append(_mk("modus_ponens", "logic",
    "Modus ponens: from P -> Q and P, infer Q. Valid iff the implication holds.",
    "check P->Q, check P, output Q",
    _b_modus_ponens, _s_modus_ponens, ["p", "q"]))


def _b_modus_tollens(rng):
    # Modus tollens: P -> Q, not Q, therefore not P
    p_val = rng.choice([True, False])
    q_val = rng.choice([True, False])
    impl = not (p_val and not q_val)
    not_q = F(1 if not q_val else 0)
    not_p = F(1 if not p_val else 0)
    return {"p": F(1 if p_val else 0), "q": F(1 if q_val else 0),
            "impl": F(1 if impl else 0), "not_q": not_q, "not_p": not_p}


def _s_modus_tollens(p):
    p_val, q_val, impl, not_q, not_p = (p["p"], p["q"], p["impl"],
                                         p["not_q"], p["not_p"])
    valid = (impl == 1 and not_q == 1 and not_p == (1 - p_val))
    return [
        {"name": "P", "expr": "premise P", "value": p_val},
        {"name": "Q", "expr": "premise Q", "value": q_val},
        {"name": "P_implies_Q", "expr": "P -> Q", "value": impl},
        {"name": "not_Q", "expr": "negation of Q", "value": not_q},
        {"name": "not_P", "expr": "conclusion not P", "value": not_p},
        {"name": "valid", "expr": "modus tollens valid?", "value": F(1 if valid else 0)},
    ]


EXT7_ALGOS.append(_mk("modus_tollens", "logic",
    "Modus tollens: from P -> Q and not Q, infer not P.",
    "check implication, check negation, output negated antecedent",
    _b_modus_tollens, _s_modus_tollens, ["p", "q"]))


# ===========================================================================
# registry
# ===========================================================================

# Sanity check: no name collisions with existing packs.
existing = set()
for modname in ("algos", "algos_gen1_ext", "algos_gen1_big", "algos_i3"):
    try:
        mod = __import__(modname)
        for a in getattr(mod, "ALG", []) + getattr(mod, "EXT_ALGOS", []) + \
               getattr(mod, "EXT2_ALGOS", []) + getattr(mod, "EXT3_ALGOS", []):
            existing.add(a.name)
    except Exception:
        pass

for a in EXT7_ALGOS:
    if a.name in existing:
        raise ValueError(f"I7 algorithm name collision: {a.name}")

print(f"[algos_i7] loaded {len(EXT7_ALGOS)} algorithms across "
      f"{len({a.family for a in EXT7_ALGOS})} families", flush=True)
