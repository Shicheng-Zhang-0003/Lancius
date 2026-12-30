#!/usr/bin/env python3
"""Shared helpers for the 2MC2 rational content-creation task.

Task: `poly_vector_create` with exact rational prompt parameter t0 = p/q
(reduced, q > 0) and `distinct`.  The model sees scale-aware prompt
features derived from (p, q, distinct); the decoder turns its output into
expanded polynomial text and the exact checker decides acceptance.

Two model/decoder paths are provided so the measurement is honest:

  raw     model -> six continuous expanded coefficients
          decoder -> snap to fixed 1/snap_den grid, render text.
          The decoder never sees p, q, t0 or checker feedback.

  factor  model -> four continuous multiplier coefficients (m0,n0,m1,n1)
          decoder -> snap them and expand exactly using the prompt's
          (p, q):
             p0(t) = (q*t - p) * (m0*t + n0)
             p1(t) = (q*t - p) * (m1*t + n1)
          This is the scale-aware symbolic decomposition recommended for
          removing the magnitude/rounding cliff.  It uses the prompt
          parameters for exact arithmetic, never checker feedback.
          Because the decoder injects the root factor, its prior/constant
          output controls are reported separately and not interpreted as
          a pure-model creation score.

Contract (checker semantics): both component polynomials must be nonzero
and vanish at t0; when `distinct` is required the two components must not
be scalar multiples of each other as polynomials (projective distinctness,
not mere tuple inequality).

Canonical witnesses (t0 = p/q):
  p0(t) = q*t - p                     -> (0, q, -p)
  p1(t) = p0(t) + distinct*t*p0(t)     -> (distinct*q, q-distinct*p, -p)
All coefficients are integers, both are nonzero, both vanish exactly at
t0, and p1 is not a scalar multiple of p0 when distinct is required (for
distinct=0, p1 = p0 is permitted).  The checker accepts ANY valid
witness; the canonical match is only a diagnostic.
"""

from __future__ import annotations

import math
import os
import sys
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M1"))
sys.path.insert(0, os.path.join(REPO, "tools", "prm"))

import feature_extractor as FE  # noqa: E402
import verifier5 as V  # noqa: E402

ALGO = next(a for a in FE.ALGORITHMS if a.name == "poly_vector_create")


def frac_str(x: F) -> str:
    return str(x)


def prompt_for(t0: F, distinct: int) -> str:
    ts = frac_str(t0)
    if distinct:
        return ("create a new vector of two distinct nonzero polynomials "
                f"which zeroes at t = {ts}; the components must not be "
                "scalar multiples of each other")
    return ("create a new vector of two nonzero polynomials which zeroes "
            f"at t = {ts}")


def canonical_coeffs(p: int, q: int, distinct: int):
    """Canonical integer-coefficient witness for t0 = p/q."""
    p0 = (F(0), F(q), F(-p))
    if distinct:
        p1 = (F(q), F(q - p), F(-p))
    else:
        p1 = p0
    return p0 + p1


def canonical_multipliers(distinct: int):
    """Multiplier coefficients (m0,n0,m1,n1) for the canonical witness."""
    return (F(0), F(1), F(distinct), F(1))


def expand_factor(p: int, q: int, mult):
    """Expand (q*t - p)*(m0*t + n0) and (q*t - p)*(m1*t + n1)."""
    m0, n0, m1, n1 = (F(x) for x in mult)
    pf, qf = F(p), F(q)
    p0 = (qf * m0, qf * n0 - pf * m0, -pf * n0)
    p1 = (qf * m1, qf * n1 - pf * m1, -pf * n1)
    return p0 + p1


def format_poly(coef) -> str:
    """Render a degree <= 2 rational polynomial in the expanded text
    grammar accepted by FE._parse_candidate_vector."""
    a, b, c = (F(x) for x in coef)
    terms = []
    for q, var in ((a, "t^2"), (b, "t"), (c, "")):
        if q == 0:
            continue
        sign = "-" if q < 0 else "+"
        mag = abs(q)
        if var == "":
            body = (str(mag.numerator) if mag.denominator == 1
                    else f"{mag.numerator}/{mag.denominator}")
        elif mag == 1:
            body = var
        else:
            coefstr = (str(mag.numerator) if mag.denominator == 1
                       else f"{mag.numerator}/{mag.denominator}")
            body = f"{coefstr}*{var}"
        terms.append((sign, body))
    if not terms:
        return "0"
    out = ""
    for i, (sign, body) in enumerate(terms):
        if i == 0:
            out += ("-" if sign == "-" else "") + body
        else:
            out += sign + body
    return out


def format_candidate(coeffs) -> str:
    p0 = format_poly(coeffs[0:3])
    p1 = format_poly(coeffs[3:6])
    return f"Final answer: <{p0}, {p1}>"


def snap_coeffs(raw, snap_den: int):
    """Fixed-grid rounding: nearest multiple of 1/snap_den (half up)."""
    return tuple(F(int(math.floor(float(x) * snap_den + 0.5)), snap_den)
                 for x in raw)


def decode_raw(raw, snap_den: int):
    coeffs = snap_coeffs(raw, snap_den)
    return coeffs, format_candidate(coeffs)


def decode_factor(raw, p: int, q: int, snap_den: int):
    mult = snap_coeffs(raw, snap_den)
    coeffs = expand_factor(p, q, mult)
    return coeffs, format_candidate(coeffs), mult


def _slog(x: float) -> float:
    if x == 0.0:
        return 0.0
    return math.copysign(math.log1p(abs(x)), x)


def features(p: int, q: int, distinct: int):
    """Scale-aware input features: signed log t0, signed log p, log q,
    distinct.  Exact rationals are still used by the factor decoder;
    the features only need to classify/scale the model."""
    t0 = float(F(p, q))
    return [_slog(t0), _slog(float(p)), math.log1p(float(q)),
            float(distinct)]


def poly_is_zero(c) -> bool:
    return all(F(x) == 0 for x in c)


def poly_proportional(c0, c1) -> bool:
    """True iff c0 and c1 are nonzero scalar multiples (same projective
    class).  Zero components are proportional only to each other."""
    z0, z1 = poly_is_zero(c0), poly_is_zero(c1)
    if z0 or z1:
        return z0 and z1
    i = next(k for k, x in enumerate(c0) if F(x) != 0)
    k = F(c1[i]) / F(c0[i])
    return all(F(y) == k * F(x) for x, y in zip(c0, c1))


def check_candidate(candidate: str, t0: F, distinct: int):
    """Run the real exact construction contract on candidate text.

    Contract: both components are nonzero and vanish at t0; with
    distinct=1 they are not scalar multiples of each other.
    Returns a dict: parse_ok, accepted, comps, rep, chk.
    """
    params = {"t0": F(t0), "distinct": int(distinct)}
    steps = FE._steps_polyvec_create(params)
    comps = FE._parse_candidate_vector(candidate)
    if comps is None:
        return {"parse_ok": False, "accepted": False, "comps": None,
                "rep": None, "chk": None}
    rep = [a * F(t0) * F(t0) + b * F(t0) + c for (a, b, c) in comps]
    rep.append(F(0) if not poly_is_zero(comps[0]) else F(1))
    rep.append(F(0) if not poly_is_zero(comps[1]) else F(1))
    if params["distinct"]:
        rep.append(F(0) if not poly_proportional(comps[0], comps[1]) else F(1))
    chk = V.check(ALGO, params, steps, rep, {})
    accepted = bool(chk["final_exact"] and chk["n_wrong"] == 0)
    return {"parse_ok": True, "accepted": accepted, "comps": comps,
            "rep": rep, "chk": chk}
