#!/usr/bin/env python3
"""Shared task spec for 2MC3 wild creation: rational `poly_vector_create`.

A *wild* task is an instruction that the real parser maps to an exact
(t0 = p/q, distinct) spec, drawn from phrasing templates and parameter
groups that are split by template/parameter group rather than by row.

The generator never decides acceptance: every candidate goes through the
exact contract (`polyvec_common.check_candidate`, which calls the real
feature extractor steps + verifier5.check).
"""

from __future__ import annotations

import os
import sys
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
CREATION = os.path.join(REPO, "generation_2", "2MC", "2MC2", "creation",
                       "scripts")
sys.path.insert(0, CREATION)
sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M1"))
sys.path.insert(0, os.path.join(REPO, "tools", "prm"))

import polyvec_common as C  # noqa: E402

# Template families.  Each returns a prompt string; the parser decides
# whether it is valid, so every generated task is audited by re-parsing.
TEMPLATES = {
    "canonical": lambda t, d: (
        f"create a new vector of two distinct nonzero polynomials which "
        f"zeroes at t = {t}; neither component is a scalar multiple of the "
        f"other" if d else
        f"create a new vector of two nonzero polynomials which zeroes at "
        f"t = {t}"),
    "component_note": lambda t, d: (
        f"Create a vector zero at t = {t}; the components must be nonzero "
        f"and not identical or scalar multiples of each other" if d else
        f"Create a vector zero at t = {t}; both components must be nonzero "
        f"polynomials"),
    "angle": lambda t, d: (
        f"give me a vector <p(t), q(t)> of two distinct nonzero polynomials "
        f"zero at t = {t} that are not scalar multiples of each other" if d else
        f"give me a vector <p(t), q(t)> of two nonzero polynomials zero at "
        f"t = {t}"),
    "unequal": lambda t, d: (
        f"construct a vector with two unequal nonzero polynomials that "
        f"vanish at u = {t} and are not scalar multiples of each other" if d else
        f"construct a vector with two nonzero polynomials that vanish at "
        f"u = {t}"),
    "separate": lambda t, d: (
        f"make a vector whose components are nonzero, different, not scalar "
        f"multiples of each other, and zero at T = {t}" if d else
        f"make a vector whose components are nonzero polynomials and zero "
        f"at T = {t}"),
    "not_same": lambda t, d: (
        f"create two nonzero polynomials which are not the same and zero at "
        f"t = {t}, with neither a scalar multiple of the other" if d else
        f"create two nonzero polynomials which are zero at t = {t}"),
    "spaced_sign": lambda t, d: (
        f"create two separate nonzero polynomials zero at t = {t}, not "
        f"scalar multiples of each other" if d else
        f"create two nonzero polynomials zero at t = {t}"),
    "decimal": lambda t, d: (
        f"create two different nonzero polynomials zero at t = {t} that "
        f"are not scalar multiples of each other" if d else
        f"create a vector of two nonzero polynomials zero at t = {t}"),
}

TEMPLATE_ORDER = list(TEMPLATES)

# Parameter groups: (name, list of (p, q, distinct) representatives).
def _params():
    seen, interp, extrap, huge, zero = [], [], [], [], []
    for q in (1, 2, 3, 5, 6):
        for p in (-7, -2, 1, 4, 11):
            for d in (0, 1):
                seen.append((p, q, d))
    for q in (7, 8, 9, 11, 12):
        for p in (-5, 2, 9):
            for d in (0, 1):
                interp.append((p, q, d))
    for p in (-60, -31, 25, 41):
        for q in (1, 3, 4):
            for d in (0, 1):
                extrap.append((p, q, d))
    for p, q in ((999983, 1000), (-12345, 17), (-1000000, 101), (13, 101)):
        for d in (0, 1):
            huge.append((p, q, d))
    for q in (1, 13, 1000):
        for d in (0, 1):
            zero.append((0, q, d))
    return {"seen": seen, "interp": interp, "extrap": extrap,
            "huge": huge, "zero": zero}


PARAM_GROUPS = _params()

# Split assignment: template family x parameter group.
SPLITS = {
    "train": (("canonical", "component_note"), ("seen",)),
    "val": (("angle",), ("seen",)),
    "test_interp": (("unequal", "separate"), ("seen", "interp")),
    "test_wild": (("not_same", "spaced_sign", "decimal"),
                  ("interp", "extrap", "huge", "zero")),
    "test_adversarial": (("canonical", "angle"),
                         ("huge", "zero")),  # near-miss prompts, see audit
}


def frac_text(t0: F, decimal: bool = False) -> str:
    if decimal and t0.denominator in (1, 2, 4, 5, 8, 10):
        v = float(t0)
        s = f"{v:.4f}".rstrip("0").rstrip(".")
        return s if "." in s else f"{s}.0"
    return str(t0)


def parse_prompt(prompt: str):
    """Audit a prompt with the real parser; returns (t0, distinct) or None."""
    params = C.FE.parse_params_from_problem(prompt, "poly_vector_create")
    if not params:
        return None
    t0 = params.get("t0")
    if t0 is None or not isinstance(t0, F):
        return None
    return t0, int(params.get("distinct", 0))


def build_tasks():
    tasks = []
    tid = 0
    for split, (tmpls, groups) in SPLITS.items():
        for ti, tmpl in enumerate(tmpls):
            for group in groups:
                for (p, q, d) in PARAM_GROUPS[group]:
                    t0 = F(p, q)
                    t = frac_text(t0, decimal=(tmpl == "decimal"))
                    prompt = TEMPLATES[tmpl](t, d)
                    parsed = parse_prompt(prompt)
                    tid += 1
                    tasks.append({
                        "id": tid, "split": split, "template": tmpl,
                        "group": group, "p": p, "q": q, "distinct": d,
                        "t0": str(t0), "prompt": prompt,
                        "parsed": (None if parsed is None
                                   else [str(parsed[0]), parsed[1]]),
                        "parse_audit": (parsed is not None
                                        and parsed[0] == t0
                                        and parsed[1] == d),
                    })
    # Adversarial: unsupported prompts must fail closed (no fabricated t0).
    for prompt in ("create a vector zero at t = sqrt(2)",
                   "create a vector zero at t = pi",
                   "create a vector zero at t = 1/0"):
        parsed = parse_prompt(prompt)
        tid += 1
        tasks.append({
            "id": tid, "split": "test_adversarial", "template": "unsupported",
            "group": "irrational", "p": None, "q": None, "distinct": None,
            "t0": None, "prompt": prompt,
            "parsed": (None if parsed is None
                       else [str(parsed[0]), parsed[1]]),
            "parse_audit": parsed is None, "expect_reject": True,
        })
    return tasks


def check_candidate(candidate: str, t0: F, distinct: int):
    return C.check_candidate(candidate, t0, distinct)


def normalize_poly(coef):
    """Canonical form of a rational coefficient triple (up to scale)."""
    c = [F(x) for x in coef]
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    nz = next((x for x in c if x != 0), F(0))
    if nz == 0:
        return (F(0),)
    return tuple(x / nz for x in c)


def grid_candidates(coef_range=2):
    """Expanded integer coefficient pairs, simple polynomials first."""
    vals = [(a, b, c) for a in range(-coef_range, coef_range + 1)
            for b in range(-coef_range, coef_range + 1)
            for c in range(-coef_range, coef_range + 1)]
    vals.sort(key=lambda v: (sum(abs(x) for x in v),
                             sum(x != 0 for x in v), v))
    pairs = [(c0, c1) for c0 in vals for c1 in vals]
    pairs.sort(key=lambda pr: (sum(abs(x) for x in pr[0])
                               + sum(abs(x) for x in pr[1]), pr))
    return pairs


def canonical_coeffs(p: int, q: int, distinct: int):
    return C.canonical_coeffs(p, q, distinct)
