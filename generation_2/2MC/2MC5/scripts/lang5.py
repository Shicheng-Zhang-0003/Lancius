#!/usr/bin/env python3
"""2MC5 shared exact expression language, task registry and exact checkers.

Four construction grammars share one typed exact language and one program
interpreter.  Nothing is decided in floating point; every acceptance test is
exact rational arithmetic (`fractions.Fraction`).

Shared token language (prefix form)
-----------------------------------
leaves  0 1 2 | task parameter leaves (env) | t (polynomial tasks only)
ops     add sub mul pow2 | div (exact, b != 0) | sqrt (exact rational root)
library A0(a,b) = a*t + b        (school abstraction from 2MC3 M5)
        A1(a,b) = A0(a,b)*(1+t)
Polynomial evaluation truncates at degree 2 (the task witness degree) and
maps every token to an exact (c2, c1, c0) triple of Fractions.  Scalar
evaluation maps tokens to an exact Fraction.  A 512-bit size guard raises
ValueError for oversized rationals at every operator and at the output.

Grammars (witness, exact acceptance)
------------------------------------
poly_vector_create  witness <p0, p1>, two nonzero degree <= 2 rational
                    polynomials with p0(t0) = p1(t0) = 0; when distinct = 1
                    they are not scalar multiples.  The checker is the real
                    2MC2/2MC3 contract (`polyvec_common.check_candidate`).
poly_vector_zero    witness t, a rational common root of the two quadratics
                    in the prompt.  The checker is the real extractor
                    acceptable-value set (`feature_extractor` steps).
poly_vector_value   witness <p0, p1>, two nonzero degree <= 2 rational
                    polynomials with p0(t0) = u and p1(t0) = v; when
                    distinct = 1 they are not scalar multiples.  Exact
                    checker implemented here.
matrix_spectrum     witness (a, b, c, d), a rational 2x2 matrix with
                    a + d = trace, a*d - b*c = determinant and b != 0,
                    c != 0.  Exact checker implemented here.

Every task carries the parsed spec, the prompt, an audit flag, its leaf
environment and its vocabulary.  Non-adversarial tasks except the
`poly_vector_zero` value tasks carry a declared tool-assisted seed
program (expert): 722 of 821 tasks (G2 has no program seed yet, and the
3 adversarial prompts have no spec).  `check_witness` is the only
acceptance path.

Usage:
  python3 generation_2/2MC/2MC5/scripts/lang5.py     # builds + audits
"""

from __future__ import annotations

import math
import os
import re
import sys
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
for _p in (
    os.path.join(REPO, "generation_2", "2MC", "2MC3", "scripts"),
    os.path.join(REPO, "generation_2", "2MC", "2MC2", "creation", "scripts"),
    os.path.join(REPO, "generation_2", "2M", "2M1"),
    os.path.join(REPO, "tools", "prm"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import polyvec_common as C  # noqa: E402
import wild_common as W  # noqa: E402
import wild_polyzero as PZ  # noqa: E402
import program_policy as PP  # noqa: E402

BIT_LIMIT = 512
CONST = {"0": F(0), "1": F(1), "2": F(2)}
POLY_OPS = {"add": 2, "sub": 2, "mul": 2, "pow2": 1, "A0": 2, "A1": 2}
FRAC_OPS = {"add": 2, "sub": 2, "mul": 2, "pow2": 1, "div": 2, "sqrt": 1}
GRAMMARS = ("poly_vector_create", "poly_vector_zero",
            "poly_vector_value", "matrix_spectrum")

T_POLY = (F(0), F(1), F(0))
ONE_PLUS_T = (F(0), F(1), F(1))  # 1 + t, stored as (c2, c1, c0)
BASE_VOCAB = ["t", "p", "np", "q", "0", "1", "2",
              "add", "sub", "mul", "pow2"]
G3_VOCAB = BASE_VOCAB + ["u", "v", "A0", "A1"]
G4_VOCAB = ["0", "1", "2", "tr", "det", "add", "sub", "mul", "pow2",
            "div", "sqrt"]


# ---------------------------------------------------------------- exact ops
def _bitlen(x: F) -> int:
    return max(abs(x.numerator).bit_length(), x.denominator.bit_length())


def _guard(v) -> None:
    if isinstance(v, tuple):
        for x in v:
            if _bitlen(x) > BIT_LIMIT:
                raise ValueError("overflow")
    elif _bitlen(v) > BIT_LIMIT:
        raise ValueError("overflow")


def _p_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _p_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _p_mul(a, b):
    return (a[0] * b[2] + a[1] * b[1] + a[2] * b[0],
            a[1] * b[2] + a[2] * b[1],
            a[2] * b[2])


def _p_pow2(a):
    return _p_mul(a, a)


def _exact_sqrt(a: F) -> F:
    if a < 0:
        raise ValueError("sqrt of negative")
    n = math.isqrt(a.numerator)
    d = math.isqrt(a.denominator)
    if n * n != a.numerator or d * d != a.denominator:
        raise ValueError("non-exact sqrt")
    return F(n, d)


def _apply_poly(tok: str, args):
    if tok == "add":
        return _p_add(args[0], args[1])
    if tok == "sub":
        return _p_sub(args[0], args[1])
    if tok == "mul":
        return _p_mul(args[0], args[1])
    if tok == "pow2":
        return _p_pow2(args[0])
    if tok == "A0":
        return _p_add(_p_mul(args[0], T_POLY), args[1])
    if tok == "A1":
        return _p_mul(_p_add(_p_mul(args[0], T_POLY), args[1]), ONE_PLUS_T)
    raise ValueError(f"unknown poly op: {tok}")


def _apply_frac(tok: str, args):
    if tok == "add":
        return args[0] + args[1]
    if tok == "sub":
        return args[0] - args[1]
    if tok == "mul":
        return args[0] * args[1]
    if tok == "pow2":
        return args[0] * args[0]
    if tok == "div":
        if args[1] == 0:
            raise ValueError("division by zero")
        return args[0] / args[1]
    if tok == "sqrt":
        return _exact_sqrt(args[0])
    raise ValueError(f"unknown frac op: {tok}")


def arity_of(tok: str, env: dict, mode: str):
    """Arity for a token, or None when the token is not allowed in `mode`."""
    tok = str(tok)
    if tok in CONST or tok in env:
        return 0
    if mode == "poly" and tok == "t":
        return 0
    ops = POLY_OPS if mode == "poly" else FRAC_OPS
    return ops.get(tok)


def split_prefix(tokens, n: int, env: dict, mode: str):
    """Split a flat token stream into n complete prefix expressions."""
    out, i, L = [], 0, len(tokens)
    for _ in range(n):
        start, need = i, 1
        while need > 0:
            if i >= L:
                return None
            ar = arity_of(tokens[i], env, mode)
            if ar is None:
                return None
            i += 1
            need += ar - 1
        out.append([str(x) for x in tokens[start:i]])
    if i != L:
        return None
    return out


def eval_prefix(tokens, env: dict, mode: str):
    """Evaluate one exact prefix expression.  Raises ValueError on error."""
    pos = 0

    def parse():
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("truncated expression")
        tok = str(tokens[pos])
        pos += 1
        if tok in CONST:
            val = CONST[tok]
            return val if mode == "frac" else (F(0), F(0), val)
        if tok in env:
            val = F(env[tok])
            return val if mode == "frac" else (F(0), F(0), val)
        if mode == "poly" and tok == "t":
            return T_POLY
        ops = POLY_OPS if mode == "poly" else FRAC_OPS
        ar = ops.get(tok)
        if ar is None:
            raise ValueError(f"token not allowed: {tok}")
        args = [parse() for _ in range(ar)]
        res = _apply_poly(tok, args) if mode == "poly" else \
            _apply_frac(tok, args)
        _guard(res)
        return res

    v = parse()
    if pos != len(tokens):
        raise ValueError("trailing tokens")
    _guard(v)
    return v


def apply_op(mode: str, tok: str, args):
    """Apply one operator with already-evaluated exact arguments."""
    res = _apply_poly(tok, args) if mode == "poly" else \
        _apply_frac(tok, args)
    _guard(res)
    return res


def poly_at(c, t: F) -> F:
    return c[0] * t * t + c[1] * t + c[2]


def poly_nonzero(c) -> bool:
    return any(F(x) != 0 for x in c)


_G2_ACC = {}


def _g2_acceptable(prompt: str) -> set:
    """Recompute the real extractor's acceptable-root set for a G2 prompt."""
    if prompt not in _G2_ACC:
        _params, acc = PZ.acceptable(prompt)
        _G2_ACC[prompt] = set(acc or [])
    return _G2_ACC[prompt]


def proj(c):
    """Projective key of a polynomial (normalized by its first nonzero coeff)."""
    nz = next((F(x) for x in c if F(x) != 0), F(0))
    if nz == 0:
        return (F(0),)
    return tuple(F(x) / nz for x in c)


MAXTOK = 16
NCOMP_BY_GRAMMAR = {"poly_vector_create": 2, "poly_vector_zero": 1,
                    "poly_vector_value": 2, "matrix_spectrum": 4}
MODE_BY_GRAMMAR = {"poly_vector_create": "poly",
                   "poly_vector_zero": "frac",
                   "poly_vector_value": "poly",
                   "matrix_spectrum": "frac"}


def grammar_meta(task: dict) -> dict:
    """Shared token/arity/mode metadata for a task."""
    g = task["grammar"]
    mode = MODE_BY_GRAMMAR[g]
    vocab = list(task["vocab"])
    arity = {}
    for tok in vocab:
        a = arity_of(tok, task["env"], mode)
        arity[tok] = 0 if a is None else a
    return {"grammar": g, "mode": mode, "ncomp": NCOMP_BY_GRAMMAR[g],
            "vocab": vocab, "arity": arity}


def witness_key(grammar: str, witness):
    """Canonical accepted-witness key (projective for polynomial pairs)."""
    if grammar in ("poly_vector_create", "poly_vector_value"):
        c0, c1 = witness
        return (proj(c0), proj(c1))
    if grammar == "poly_vector_zero":
        return witness
    return tuple(witness)


# ---------------------------------------------------------------- checkers
def check_residual(task: dict, witness):
    """Exact residual used by the G3/G4 checker (None for 2MC3 grammars).

    poly_vector_value: (p0(t0) - u, p1(t0) - v)
    matrix_spectrum:  (a + d - trace, a*d - b*c - det)
    """
    g = task["grammar"]
    spec = task["spec"]
    if g == "poly_vector_value":
        c0, c1 = witness
        t0, u, v = F(spec["t0"]), F(spec["u"]), F(spec["v"])
        return (poly_at(c0, t0) - u, poly_at(c1, t0) - v)
    if g == "matrix_spectrum":
        a, b, c, d = witness
        T, D = F(spec["trace"]), F(spec["det"])
        return (a + d - T, a * d - b * c - D)
    return None


def check_witness(task: dict, witness) -> bool:
    g = task["grammar"]
    spec = task["spec"]
    if g == "poly_vector_create":
        c0, c1 = witness
        return bool(C.check_candidate(
            C.format_candidate(c0 + c1), F(spec["t0"]),
            int(spec["distinct"]))["accepted"])
    if g == "poly_vector_zero":
        return F(witness) in _g2_acceptable(task["prompt"])
    if g == "poly_vector_value":
        c0, c1 = witness
        if not poly_nonzero(c0) or not poly_nonzero(c1):
            return False
        if check_residual(task, witness) != (0, 0):
            return False
        if int(spec["distinct"]) and C.poly_proportional(c0, c1):
            return False
        return True
    if g == "matrix_spectrum":
        a, b, c, d = witness
        if b == 0 or c == 0:
            return False
        return check_residual(task, witness) == (0, 0)
    return False


def evaluate_program(task: dict, token_lists):
    """Evaluate token lists as the task's witness.  Returns (ok, witness, err)."""
    g = task["grammar"]
    env = {k: F(v) for k, v in task["env"].items()}
    try:
        if g in ("poly_vector_create", "poly_vector_value"):
            if len(token_lists) != 2:
                return False, None, "need two component programs"
            w = (eval_prefix(token_lists[0], env, "poly"),
                 eval_prefix(token_lists[1], env, "poly"))
        elif g == "poly_vector_zero":
            if len(token_lists) != 1:
                return False, None, "need one value program"
            w = eval_prefix(token_lists[0], env, "frac")
        elif g == "matrix_spectrum":
            if len(token_lists) != 4:
                return False, None, "need four entry programs"
            w = tuple(eval_prefix(t, env, "frac") for t in token_lists)
        else:
            return False, None, "unknown grammar"
    except ValueError as e:
        return False, None, str(e)
    return check_witness(task, w), w, None


def run_expert(task: dict):
    """Return (ok, err) for the declared expert program (None = no expert)."""
    if task.get("expert") is None:
        return None, "no expert"
    ok, _w, err = evaluate_program(task, task["expert"])
    return ok, err


# ---------------------------------------------------------------- parsers
_FR = r"([-+]?\d+(?:\s*/\s*\d+)?)"


def parse_frac_text(s: str) -> F:
    s = s.replace(" ", "")
    if "/" in s:
        a, b = s.split("/", 1)
        return F(int(a), int(b))
    return F(int(s))


def parse_prompt_g3(prompt: str):
    """Parse a poly_vector_value prompt; returns spec dict or None."""
    mp = re.search(r"p\(\s*([^)]+?)\s*\)\s*=\s*" + _FR, prompt)
    mq = re.search(r"q\(\s*([^)]+?)\s*\)\s*=\s*" + _FR, prompt)
    if not mp or not mq:
        return None
    t_p, u_s = mp.group(1), mp.group(2)
    t_q, v_s = mq.group(1), mq.group(2)
    if t_p.replace(" ", "") != t_q.replace(" ", ""):
        return None
    try:
        t0 = parse_frac_text(t_p)
        u = parse_frac_text(u_s)
        v = parse_frac_text(v_s)
    except (ValueError, ZeroDivisionError):
        return None
    low = prompt.lower()
    neg = ("may be scalar multiple", "can be scalar multiple",
           "may be equal", "can be equal", "may be identical",
           "may coincide", "need not", "not required",
           "not necessarily", "may be zero", "can be zero",
           "may vanish identically", "may be proportional",
           "allowed to be scalar")
    if any(k in low for k in neg):
        return None
    distinct = 1 if any(k in low for k in (
        "scalar multiple", "distinct", "not equal", "non-proportional",
        "not identical", "not the same")) else 0
    return {"t0": t0, "u": u, "v": v, "distinct": distinct}


def parse_prompt_g4(prompt: str):
    """Parse a matrix_spectrum prompt; returns spec dict or None."""
    low = prompt.lower()
    # "not zero" means nonzero; any remaining word "zero" asks for a zero
    # entry and contradicts the grammar, so reject it.
    nz = low.replace("not zero", "nonzero")
    if re.search(r"\bzero\b", nz):
        return None
    if not (("2x2" in low or "2 by 2" in low) and
            ("off-diagonal" in low or "top-right" in low) and
            "nonzero" in nz):
        return None
    mt = re.search(r"trace\s+T\s*=\s*" + _FR, prompt)
    md = re.search(r"determinant\s+D\s*=\s*" + _FR, prompt)
    if not mt or not md:
        return None
    try:
        tr = parse_frac_text(mt.group(1))
        det = parse_frac_text(md.group(1))
    except (ValueError, ZeroDivisionError):
        return None
    return {"trace": tr, "det": det}


# ---------------------------------------------------------------- tasks
def _finish_spec(task: dict) -> dict:
    g = task["grammar"]
    if g == "poly_vector_value":
        task["spec"] = {k: (str(v) if not isinstance(v, int) else v)
                        for k, v in task["spec"].items()}
        parsed = parse_prompt_g3(task["prompt"])
        got = None if parsed is None else {
            "t0": str(parsed["t0"]), "u": str(parsed["u"]),
            "v": str(parsed["v"]), "distinct": parsed["distinct"]}
        task["parse_audit"] = (got == task["spec"])
    elif g == "matrix_spectrum":
        task["spec"] = {k: str(v) for k, v in task["spec"].items()}
        parsed = parse_prompt_g4(task["prompt"])
        got = None if parsed is None else {
            "trace": str(parsed["trace"]), "det": str(parsed["det"])}
        task["parse_audit"] = (got == task["spec"])
    return task


TEMPLATES3 = {
    "value": lambda t, u, v, d: (
        "create a vector of two " + ("distinct " if d else "") +
        "nonzero polynomials p and q with p(" + t + ") = " + u +
        " and q(" + t + ") = " + v +
        ("; the components must not be scalar multiples of each other"
         if d else "")),
    "eval": lambda t, u, v, d: (
        "give two " + ("distinct " if d else "") +
        "nonzero polynomials p and q such that p(" + t + ") = " + u +
        " and q(" + t + ") = " + v +
        ("; the components must not be scalar multiples of each other"
         if d else "")),
    "construct": lambda t, u, v, d: (
        "construct a vector <p(t), q(t)> of two " +
        ("distinct " if d else "") +
        "nonzero polynomials where p(" + t + ") = " + u +
        " and q(" + t + ") = " + v +
        ("; the components must not be scalar multiples of each other"
         if d else "")),
}

TEMPLATES4 = {
    "matrix": lambda tr, det: (
        f"create a 2x2 rational matrix with trace T = {tr} and determinant "
        f"D = {det}; the two off-diagonal entries must be nonzero"),
    "entries": lambda tr, det: (
        f"find a 2 by 2 matrix with rational entries with trace T = {tr} "
        f"and determinant D = {det}, and nonzero off-diagonal entries"),
    "construct": lambda tr, det: (
        f"construct a 2x2 matrix of rational numbers with trace T = {tr} "
        f"and determinant D = {det}, where the top-right and bottom-left "
        f"entries are not zero"),
}

# Parameter groups are disjoint across splits: each group belongs to exactly
# one split.  test_wild adds unseen templates on the held-out extrap group
# only (large / huge rationals).  Every wild spec is used by exactly one
# template, so every task has a unique spec.
GROUPS3 = {
    "seen": (["1/2", "-1/2", "2", "-3", "5/2"],
             [("1", "1"), ("1", "-1"), ("2/3", "-5/4"), ("-2", "3/4")]),
    "val": (["3/2", "-5/2", "4"],
            [("3/4", "1/2"), ("-2/3", "5/2"), ("1/4", "-3")]),
    "interp": (["7/3", "-9/4", "11/6", "-13/5"],
               [("3/7", "-4/5"), ("5/3", "-7/2"), ("-11/6", "9/4")]),
    "extrap": (["-60", "41", "31/7", "999983/1000", "-12345/17"],
               [("13/5", "-17/6"), ("-23/4", "19/9"),
                ("999983/1000", "-17/9"), ("7/3", "-11/8")]),
}
SPLITS3 = {
    "train": (("value",), ("seen",)),
    "val": (("value",), ("val",)),
    "test_interp": (("value",), ("interp",)),
    "test_wild": (("eval", "construct"), ("extrap",)),
}
GROUPS4 = {
    "seen": (["1", "-2", "3/2", "0", "5"], ["1", "-2", "3", "-5/2"]),
    "val": (["4", "-3/2", "7/2"], ["2/3", "-4/5", "5"]),
    "interp": (["7/3", "-9/4", "11/5"], ["4/7", "-5/3", "7/2"]),
    "extrap": (["-60", "41", "31/7", "1000000/101", "-13/101"],
               ["13/5", "-17/9", "-12345/17", "999983/1000"]),
}
SPLITS4 = {
    "train": (("matrix",), ("seen",)),
    "val": (("matrix",), ("val",)),
    "test_interp": (("matrix",), ("interp",)),
    "test_wild": (("entries", "construct"), ("extrap",)),
}

REJECT_PROMPTS = {
    "poly_vector_value": [
        "create two nonzero polynomials p and q with p(sqrt(2)) = 1 and "
        "q(sqrt(2)) = 2",
        "create two nonzero polynomials p and q with p(1/0) = 1 and "
        "q(1/0) = 2",
        "create a vector with no values at all",
        "create a vector of two nonzero polynomials p and q with "
        "p(5/2) = 1 and q(5/2) = 1; the components may be scalar multiples "
        "of each other",
        "create a vector of two nonzero polynomials p and q with "
        "p(5/2) = 1 and q(5/2) = 1; the components need not be distinct",
    ],
    "matrix_spectrum": [
        "create a 2x2 rational matrix with trace T = sqrt(2) and determinant "
        "D = 1; the two off-diagonal entries must be nonzero",
        "create a 2x2 rational matrix with trace T = 1/0 and determinant "
        "D = 1; the two off-diagonal entries must be nonzero",
        "create a matrix",
        "create a 2x2 rational matrix with trace T = 5 and determinant "
        "D = 6; the off-diagonal entries must be nonzero but the top-right "
        "entry must be zero",
        "create a 2x2 rational matrix with trace T = 5 and determinant "
        "D = 6; the off-diagonal entries may be zero",
    ],
}


def _g1_tasks(tid: int):
    tasks = []
    PP.set_library(True)
    for t in W.build_tasks():
        tid += 1
        base = {
            "id": tid, "grammar": "poly_vector_create", "split": t["split"],
            "template": t["template"], "group": t["group"],
            "prompt": t["prompt"], "parse_audit": bool(t["parse_audit"]),
            "expect_reject": bool(t.get("expect_reject", False)),
            "vocab": list(PP.VOCAB), "expert": None,
        }
        if t.get("t0") is None:
            base.update({"spec": None, "env": {}})
            base["expect_reject"] = True
            tasks.append(base)
            continue
        t0 = F(t["t0"])
        p, q = t0.numerator, t0.denominator
        env = {"p": F(p), "q": F(q), "np": F(-p)}
        tokens = PP.expert_tokens(t)
        parts = split_prefix(tokens, 2, env, "poly")
        base.update({
            "spec": {"t0": str(t0), "distinct": int(t["distinct"])},
            "env": {k: str(v) for k, v in env.items()},
            "expert": parts, "src_id": t["id"],
            "expect_reject": False,
        })
        tasks.append(base)
    return tasks, tid


def _g2_tasks(tid: int):
    tasks = []
    for t in PZ.build_tasks():
        tid += 1
        tasks.append({
            "id": tid, "grammar": "poly_vector_zero", "split": t["split"],
            "template": t["template"], "group": t["group"],
            "prompt": t["prompt"],
            "parse_audit": bool(t["parse_audit"]),
            "expect_reject": False,
            "spec": {"t0": t.get("t0")},
            "env": {}, "vocab": [], "expert": None, "src_id": t["id"],
        })
    return tasks, tid


def _wild_plan(split, tmpls, specs):
    """(template, spec) pairs: wild uses each spec once (template cycles);
    other splits use the single seen template for every spec."""
    if split == "test_wild":
        return [(tmpls[i % len(tmpls)], spec)
                for i, spec in enumerate(specs)]
    return [(tmpl, spec) for tmpl in tmpls for spec in specs]


def _g3_tasks(tid: int):
    tasks = []
    for split, (tmpls, grps) in SPLITS3.items():
        specs = []
        for grp in grps:
            t0s, uvs = GROUPS3[grp]
            for t_s in t0s:
                for u_s, v_s in uvs:
                    for d in (0, 1):
                        specs.append((grp, t_s, u_s, v_s, d))
        for tmpl, (grp, t_s, u_s, v_s, d) in _wild_plan(split, tmpls, specs):
            tid += 1
            t0 = F(t_s)
            u, v = F(u_s), F(v_s)
            prompt = TEMPLATES3[tmpl](t_s, u_s, v_s, d)
            env = {"p": F(t0.numerator), "q": F(t0.denominator),
                   "np": F(-t0.numerator), "u": u, "v": v}
            p0 = ["add", "A0", "q", "np", "u"]
            p1 = (["add", "A1", "q", "np", "v"] if d else
                  ["add", "A0", "q", "np", "v"])
            task = {
                "id": tid, "grammar": "poly_vector_value",
                "split": split, "template": tmpl, "group": grp,
                "prompt": prompt,
                "spec": {"t0": str(t0), "u": str(u), "v": str(v),
                         "distinct": d},
                "env": {k: str(x) for k, x in env.items()},
                "vocab": list(G3_VOCAB), "expert": [p0, p1],
                "expect_reject": False,
            }
            tasks.append(_finish_spec(task))
    return tasks, tid


def _g4_tasks(tid: int):
    tasks = []
    for split, (tmpls, grps) in SPLITS4.items():
        specs = []
        for grp in grps:
            trs, dets = GROUPS4[grp]
            for tr_s in trs:
                for det_s in dets:
                    specs.append((grp, tr_s, det_s))
        for tmpl, (grp, tr_s, det_s) in _wild_plan(split, tmpls, specs):
            tid += 1
            prompt = TEMPLATES4[tmpl](tr_s, det_s)
            env = {"tr": F(tr_s), "det": F(det_s)}
            expert = [["0"], ["1"], ["sub", "0", "det"], ["tr"]]
            task = {
                "id": tid, "grammar": "matrix_spectrum",
                "split": split, "template": tmpl, "group": grp,
                "prompt": prompt,
                "spec": {"trace": tr_s, "det": det_s},
                "env": {k: str(x) for k, x in env.items()},
                "vocab": list(G4_VOCAB), "expert": expert,
                "expect_reject": False,
            }
            tasks.append(_finish_spec(task))
    return tasks, tid


def build_all():
    tasks, tid = [], 0
    for builder in (_g1_tasks, _g2_tasks, _g3_tasks, _g4_tasks):
        part, tid = builder(tid)
        tasks += part
    return tasks


def main() -> int:
    tasks = build_all()
    by = {}
    for t in tasks:
        by.setdefault((t["grammar"], t["split"]), 0)
        by[(t["grammar"], t["split"])] += 1
    for (g, s), n in sorted(by.items()):
        print(f"{g:20s} {s:14s} {n}")
    bad = [t for t in tasks if not t["parse_audit"]]
    print(f"tasks={len(tasks)} parse_audit_failures={len(bad)}")
    exp_bad, exp_n = [], 0
    for t in tasks:
        if t.get("expert") is None:
            continue
        exp_n += 1
        ok, err = run_expert(t)
        if not ok:
            exp_bad.append((t["grammar"], t["id"], err))
    print(f"expert_programs={exp_n} failures={len(exp_bad)}")
    for b in exp_bad[:5]:
        print("  FAIL", b)
    return 1 if bad or exp_bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
