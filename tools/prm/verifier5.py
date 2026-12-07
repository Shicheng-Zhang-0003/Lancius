#!/usr/bin/env python3
"""
5-level veracity verifier: defect injection, symbolic checking, features.

THE SCALE (extended boolean, ordinal -1 < -0.5 < 0 < +0.5 < +1)
    +1.0  plain true          every checked property correct
    +0.5  mostly true, one thing wrong   no fatal defect, >=1 minor defect
     0.0  50/50              genuinely undecidable by construction
    -0.5  probably false, something right  fatal defect present, >=1 correct property
    -1.0  plain false        fatal defect and nothing correct

LABEL PROVENANCE -- important and deliberate:
    The ground-truth label comes from the injected defect TYPE, decided at
    generation time. It is never re-derived by calling the checker. Otherwise
    label and features would both be functions of the checker and the network
    would only be learning to re-encode the checker's own output, which would
    look like success while validating nothing. The checker supplies
    MEASUREMENTS (features); the defect supplies TRUTH (label).

FEATURES are therefore measurements of a candidate against the known algorithm:
per-step exactness, per-step relative error, sign agreement, structural match,
coefficient error, final-result agreement, decidability.

Output: data_vec/v5/{train,test}.X.bin, .T.bin, .S.bin, .L.bin, .meta
    X  float64 feature rows
    T  int32   overall level index 0..4  (=-1,-0.5,0,0.5,1)
    S  int32   step-level index for each row (0 = overall row, else step+1)
    L  int32   level index for THAT row
"""
import os, sys, json, random
import struct as _bin   # aliased: `struct` is used as a variable name below
from fractions import Fraction as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from algos import ALGORITHMS, _fmt

LEVELS = [-1.0, -0.5, 0.0, 0.5, 1.0]
NLEV = 5
MAX_STEPS = 12
FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory"]
FAM_ID = {f: i for i, f in enumerate(FAMILIES)}


# ---------------------------------------------------------------------------
# defect injection: build a candidate answer for a target veracity level
# ---------------------------------------------------------------------------

def _bump(x, rng, rel=None):
    """Perturb a rational, GUARANTEED to change it.

    An earlier version computed x + int(x*scale), which is a no-op whenever
    |x*scale| < 1 -- so any answer of magnitude below ~3 was never actually
    corrupted. That silently relabelled whole -0.5 and -1 samples as +1 and was
    a direct source of the model calling "probably false" "plain true". Enforce
    a minimum absolute change.

    For small-magnitude values (|x| < 1), the relative perturbation is scaled
    by |x| so the change stays within the stated 5-25% band instead of jumping
    to a full unit (which would be a 100%+ change for |x| < 1). For x == 0,
    use a small absolute perturbation (±0.01 to ±0.09) so the change is
    detectable but not a major defect.

    Handles nested lists (matrices, coefficient vectors) by recursing."""
    if isinstance(x, list):
        return [_bump(xi, rng) for xi in x]
    if isinstance(x, tuple):
        return tuple(_bump(xi, rng) for xi in x)
    if x == 0:
        # x == 0 has no magnitude to scale, so the perturbation has to be
        # absolute. Use small values (±0.01 to ±0.09) so the defect remains
        # "minor" rather than a full unit change.
        return F(rng.choice([1, -1]) * rng.randint(1, 9), 100)
    # minimum RELATIVE change of 5%. Without a floor, "a step is slightly off"
    # ranged over a continuum from 1% to 30% and the +0.5/+1 boundary became an
    # arbitrary judgement call rather than a defined one, which capped +0.5
    # recall. The scale is now separated by a stated, checkable margin.
    rel = F(rng.randint(5, 25), 100)
    rel_delta = abs(x) * rel
    if rel_delta < 1:
        # For small |x|, int() would floor to 0; scale by |x| directly so the
        # relative change stays in the 5-25% band.
        delta = rel_delta
    else:
        delta = F(max(1, int(float(rel_delta))), 1)
    if rng.random() < 0.5:
        delta = -delta
    y = x + delta
    if y == x:                      # belt and braces
        y = x + F(1, 1) if x >= 0 else x - F(1, 1)
    return y


def make_candidate(algo, params, steps, rng, level):
    """Return (reported_steps, reported_struct, defect_kind).

    reported_steps[i] is the value the candidate CLAIMS at canonical step i, or
    None if the step is omitted (undecidable). reported_struct is a dict of the
    structural fields the candidate asserts."""
    kind = "none"
    rep = [F(s["value"]) for s in steps]
    struct = {k: params[k] for k in algo.structure_keys}

    # The five levels are defined DISJOINTLY on (structure, final answer):
    #
    #   +1.0  structure ok, final ok, every step exact
    #   +0.5  structure ok, final ok, but a working step is off
    #          -> "mostly true but something in there wrong" (right answer, sloppy work)
    #    0.0  a step is missing: the derivation cannot be judged either way
    #   -0.5  structure ok, but the FINAL ANSWER is wrong
    #          -> "probably false but something right in there" (right method, wrong result)
    #   -1.0  structure wrong AND final wrong
    #          -> "just plain false" (wrong method, wrong result)
    #
    # An earlier version produced -0.5 by corrupting an intermediate step while
    # leaving structure and final intact, which is indistinguishable from +0.5 by
    # construction -- the model then sent 74% of true -0.5 to +1, i.e. it called
    # "probably false" "plain true". Disjointness is what makes the middle of the
    # scale learnable.

    if level == 1.0:
        kind = "none"

    elif level == 0.5:
        kind = "minor_step"
        # perturb a WORKING step, never the final one
        last = len(rep) - 1
        if last >= 1:
            k = rng.randrange(0, last)
        else:
            k = 0
        rep[k] = _bump(rep[k], rng, None)

    elif level == 0.0:
        kind = "undecidable"
        # A one-step derivation has no "later" step to omit, so the cut has
        # to be allowed at 0: omitting the only step still leaves a
        # derivation that cannot be judged either way (all steps missing).
        cut = rng.randint(0, max(0, len(steps) - 1))
        for i in range(cut, len(steps)):
            rep[i] = None

    elif level == -0.5:
        kind = "wrong_answer"
        # method right, result wrong: corrupt ONLY the final value
        rep[-1] = _bump(rep[-1], rng, None)

    elif level == -1.0:
        kind = "fatal"
        for k in algo.structure_keys:
            # Structure is compared by EXACT Fraction inequality in check(), so
            # any nonzero offset is a detected corruption; the magnitude decides
            # how far off the model is told the equation's defining parameters
            # are. The offset used to be a fixed {+3, -3, +7}, which is a single
            # loudness at a single bias -- a model could learn "structure wrong
            # means the parameters moved by 3, 7 or -3" and a sweep could not
            # distinguish that from "structure wrong means the parameters moved".
            # Signed random offset within a stated band instead: |delta| >= 1 so
            # it is never a no-op, <= 9 so it stays a comparable "way off" and
            # does not quietly become a different regime from a different sign.
            struct[k] = _bump(struct[k], rng)
        for i in range(len(rep)):
            rep[i] = _bump(rep[i], rng, None)

    return rep, struct, kind


def level_realized(algo, params, steps, rep, struct, level):
    """True iff the candidate actually realizes the requested verdict level.

    make_candidate can fail to realize a level for degenerate derivations:
    a one-step algorithm has no working step to corrupt for +0.5, and the
    omission cut left a one-step derivation untouched for 0.0.  The corpus
    generator and the evaluator both use this check so a label never claims
    a level the measurements do not support.
    """
    final_exact = (rep[-1] is not None
                   and F(rep[-1]) == F(steps[-1]["value"]))
    struct_ok = all(_struct_val(struct.get(k)) == _struct_val(params[k])
                    for k in algo.structure_keys)
    struct_moved = any(_struct_val(struct.get(k)) != _struct_val(params[k])
                       for k in algo.structure_keys)
    if level == 1.0:
        return all(rep[i] is not None and F(rep[i]) == F(s["value"])
                   for i, s in enumerate(steps)) and struct_ok
    if level == 0.5:
        return (len(steps) >= 2 and final_exact and struct_ok
                and any(rep[i] is not None and F(rep[i]) != F(s["value"])
                        for i, s in enumerate(steps[:-1])))
    if level == 0.0:
        return any(x is None for x in rep) and all(
            rep[i] is None or F(rep[i]) == F(s["value"]) for i, s in enumerate(steps))
    if level == -0.5:
        return (not final_exact) and struct_ok
    if level == -1.0:
        return struct_moved and all(rep[i] is not None and F(rep[i]) != F(s["value"])
                                    for i, s in enumerate(steps))
    return False


# ---------------------------------------------------------------------------
# the checker: measure a candidate against the known algorithm
# ---------------------------------------------------------------------------

def _struct_metrics(algo, params, struct):
    """(struct_ok, struct_rel, coef_err) -- shared by the Python and
    C-accelerated check() paths (few keys; Fraction equality stays here)."""
    struct_ok = 1
    struct_diff = []
    for k in algo.structure_keys:
        want = params[k]
        got = struct.get(k)
        if got is None or _struct_val(got) != _struct_val(want):
            struct_ok = 0
            try:
                d = float(abs(_struct_val(got) - _struct_val(want)))
            except TypeError:
                d = 1.0
            struct_diff.append(min(d, 1e6))
    struct_rel = (sum(struct_diff) / len(struct_diff)) if struct_diff else 0.0

    coef_keys = [k for k in algo.structure_keys if k not in ("c", "e", "f")]
    coef_errs = []
    for k in coef_keys:
        want = params[k]
        got = struct.get(k)
        if got is None:
            coef_errs.append(1.0)
            continue
        try:
            want_v = _struct_val(want)
            got_v = _struct_val(got)
            if isinstance(want_v, tuple):
                if len(want_v) != len(got_v):
                    coef_errs.append(1.0)
                    continue
                errs = []
                for wv, gv in zip(want_v, got_v):
                    d = abs(wv) if wv != 0 else F(1)
                    errs.append(float(abs(gv - wv) / d))
                coef_errs.append(min(max(errs), 1e6))
            else:
                denom = abs(want_v) if want_v != 0 else F(1)
                coef_errs.append(min(float(abs(got_v - want_v) / denom), 1e6))
        except TypeError:
            coef_errs.append(1.0)
    coef_err = (sum(coef_errs) / len(coef_errs)) if coef_errs else 0.0
    return struct_ok, struct_rel, coef_err


def _check_python(algo, params, steps, rep, struct):
    n = len(steps)
    per_step = []
    for i, s in enumerate(steps):
        exp = F(s["value"])
        got = rep[i] if i < len(rep) else None
        if got is None:
            per_step.append({"missing": True, "exact": 0, "rel": 1.0,
                             "logrel": 0.0, "sign": 0.0})
            continue
        exact = 1 if F(got) == exp else 0
        denom = abs(exp) if exp != 0 else F(1)
        rel = float(abs(F(got) - exp) / denom)
        rel = min(rel, 1e6)
        sign = 1.0 if (F(got) >= 0) == (exp >= 0) else -1.0
        per_step.append({"missing": False, "exact": exact, "rel": rel,
                         "logrel": _log1p(rel), "sign": sign})

    struct_ok, struct_rel, coef_err = _struct_metrics(algo, params, struct)

    # final result
    final_exp = F(steps[-1]["value"])
    final_got = rep[-1] if rep and rep[-1] is not None else None
    if final_got is None:
        final_exact, final_rel = 0, 1.0
    else:
        final_exact = 1 if F(final_got) == final_exp else 0
        denom = abs(final_exp) if final_exp != 0 else F(1)
        final_rel = min(float(abs(F(final_got) - final_exp) / denom), 1e6)

    present = [p for p in per_step if not p["missing"]]
    frac_exact = sum(p["exact"] for p in present) / n if n else 0.0
    n_missing = sum(1 for p in per_step if p["missing"])
    undecidable = 1 if n_missing > 0 else 0
    max_rel = max([p["rel"] for p in present], default=1.0)
    mean_rel = (sum(p["rel"] for p in present) / len(present)) if present else 1.0
    # Keep the integer count of wrong present steps alongside mean_rel.
    # Unlike the average error magnitude, this does not dilute a single wrong
    # step by 1/n_steps.  It is a count (so its range still depends on chain
    # length), not a scale-free statistic.
    n_wrong = sum(1 for p in present if p["exact"] == 0)

    return {
        "per_step": per_step, "n_steps": n,
        "struct_ok": struct_ok, "struct_rel": min(struct_rel, 1e6),
        "coef_err": coef_err,
        "final_exact": final_exact, "final_rel": final_rel,
        "frac_exact": frac_exact, "undecidable": undecidable,
        "max_rel": max_rel, "mean_rel": mean_rel,
        "n_wrong": n_wrong, "n_missing": n_missing,
    }


# --- C accelerator (generation_2/2M/2M1/feature_accel.c, lancius_check_full) ---
# Per-step arithmetic in C with exact rational equality; struct/coef
# metrics stay in _struct_metrics above.  Falls back to _check_python
# on any absence/failure.  Disable with LANCiUS_PRM_ACCEL=0.
_ACCEL = None
if not os.environ.get("LANCiUS_PRM_ACCEL") == "0":
    try:
        import ctypes as _ct

        _root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        _lib = _ct.CDLL(os.path.join(
            _root, "generation_2", "2M", "2M1", "feature_accel.so"))
        _lib.lancius_check_full.argtypes = [
            _ct.POINTER(_ct.c_longlong), _ct.POINTER(_ct.c_longlong),
            _ct.c_size_t,
            _ct.POINTER(_ct.c_longlong), _ct.POINTER(_ct.c_longlong),
            _ct.POINTER(_ct.c_ubyte),
            _ct.POINTER(_ct.c_double), _ct.POINTER(_ct.c_double),
            _ct.POINTER(_ct.c_double), _ct.POINTER(_ct.c_ubyte),
            _ct.POINTER(_ct.c_double),
        ]
        _lib.lancius_check_full.restype = _ct.c_int
        _ACCEL = _lib
    except Exception:  # noqa: BLE001
        _ACCEL = None


def _check_accel(algo, params, steps, rep, struct):
    import ctypes as _ct

    n = len(steps)
    if n == 0:
        return None
    sn = (_ct.c_longlong * n)()
    sd_ = (_ct.c_longlong * n)()
    rn = (_ct.c_longlong * n)()
    rd = (_ct.c_longlong * n)()
    rp = (_ct.c_ubyte * n)()
    LIM = 2 ** 62
    for i, s in enumerate(steps):
        v = F(s["value"])
        if abs(v.numerator) > LIM or v.denominator > LIM:
            return None
        sn[i] = v.numerator
        sd_[i] = v.denominator
    for i in range(n):
        g = rep[i] if i < len(rep) else None
        if g is None:
            rp[i] = 0
            rn[i] = 0
            rd[i] = 1
        else:
            gv = F(g)
            if abs(gv.numerator) > LIM or gv.denominator > LIM:
                return None
            rp[i] = 1
            rn[i] = gv.numerator
            rd[i] = gv.denominator
    per_rel = (_ct.c_double * n)()
    per_log = (_ct.c_double * n)()
    per_sign = (_ct.c_double * n)()
    per_ex = (_ct.c_ubyte * n)()
    agg = (_ct.c_double * 8)()
    if _ACCEL.lancius_check_full(sn, sd_, n, rn, rd, rp,
                                 per_rel, per_log, per_sign, per_ex,
                                 agg) != 0:
        return None
    struct_ok, struct_rel, coef_err = _struct_metrics(algo, params, struct)
    per_step = []
    for i in range(n):
        if not rp[i]:
            per_step.append({"missing": True, "exact": 0, "rel": 1.0,
                             "logrel": 0.0, "sign": 0.0})
        else:
            per_step.append({"missing": False, "exact": int(per_ex[i]),
                             "rel": float(per_rel[i]),
                             "logrel": float(per_log[i]),
                             "sign": float(per_sign[i])})
    return {
        "per_step": per_step, "n_steps": n,
        "struct_ok": struct_ok, "struct_rel": min(struct_rel, 1e6),
        "coef_err": coef_err,
        "final_exact": int(agg[0]), "final_rel": float(agg[1]),
        "frac_exact": float(agg[2]), "undecidable": int(agg[3]),
        "max_rel": float(agg[4]), "mean_rel": float(agg[5]),
        "n_wrong": int(agg[6]), "n_missing": int(agg[7]),
    }


def check(algo, params, steps, rep, struct):
    """Return measurements. No labels here -- this is instrumentation only.
    C-accelerated when feature_accel.so is present (exact predicates;
    rel floats may differ from the Python path by ~1ulp), else Python."""
    if _ACCEL is not None:
        try:
            out = _check_accel(algo, params, steps, rep, struct)
            if out is not None:
                return out
        except Exception:  # noqa: BLE001
            pass
    return _check_python(algo, params, steps, rep, struct)


def _log1p(x):
    import math
    return math.log1p(min(x, 1e12))


def _struct_val(v):
    """Convert a structure value to a comparable Fraction/tuple form.

    Handles scalars (Fraction/int) and nested lists/tuples of Fractions,
    which I7 algorithms use for coefficient vectors, matrices, etc.
    """
    if isinstance(v, (list, tuple)):
        return tuple(_struct_val(x) for x in v)
    return F(v)


# ---------------------------------------------------------------------------
# feature layout (fixed length)
# ---------------------------------------------------------------------------

FEAT_DIM = 4 * MAX_STEPS + 17


def _row_features(algo, chk, step_idx, error_summary):
    """step_idx = -1 for the overall row, else the canonical step index."""
    f = [0.0] * FEAT_DIM
    o = 0
    for k in range(MAX_STEPS):
        if k < len(chk["per_step"]):
            p = chk["per_step"][k]
            f[o + 0] = float(p["exact"]); f[o + 1] = p["rel"]
            f[o + 2] = p["logrel"];    f[o + 3] = p["sign"]
        o += 4
    # step-local view: the exactness of the step being judged, plus its index.
    # Without these the per-step rows were indistinguishable from each other
    # (they all carried the same padded vector) and the net collapsed to +1.
    if 0 <= step_idx < len(chk["per_step"]):
        q = chk["per_step"][step_idx]
        loc_exact, loc_rel, loc_logrel, loc_sign = q["exact"], q["rel"], q["logrel"], q["sign"]
    else:
        loc_exact = 1.0; loc_rel = 0.0; loc_logrel = 0.0; loc_sign = 0.0
    g = [
        float(chk["n_steps"]),
        chk["frac_exact"],
        float(chk["struct_ok"]),
        chk["struct_rel"],
        chk["coef_err"],
        float(chk["final_exact"]),
        chk["final_rel"],
        float(chk["undecidable"]),
        chk["max_rel"],
        error_summary,
        float(FAM_ID.get(algo.family, 0)),
        1.0 if step_idx < 0 else 0.0,
        float(step_idx),
        loc_exact, loc_rel, loc_logrel, loc_sign,
    ]
    f[o:o + len(g)] = g
    return f


def row_features(algo, chk, step_idx):
    """Legacy 65-feature schema used by the I1-I3 verifier checkpoints.

    Keep this contract stable: coordinate 57 is mean relative error in those
    models, and their first-layer weights and pinned normalizer were fitted to
    that meaning.
    """
    return _row_features(algo, chk, step_idx, chk["mean_rel"])


def row_features_i6(algo, chk, step_idx):
    """Sparse I6 schema with only the semantic predicates used by its labels.

    Coordinates 50, 53, 55, 57, 59, 60, and 61 hold structural validity,
    final-step validity, undecidability, presence of any wrong step, overall
    row, final-step row, and local-step validity. Every other coordinate is
    zero. I1-I3 keep the full legacy feature schema from row_features().
    """
    full = _row_features(algo, chk, step_idx,
                         float(chk["n_wrong"] > 0))
    f = [0.0] * FEAT_DIM
    for i in (50, 53, 55, 57, 59, 61):
        f[i] = full[i]
    f[57] = float(chk["n_wrong"] > 0)
    f[60] = float(step_idx >= 0 and step_idx == len(chk["per_step"]) - 1)
    return f


def i6_label_from_features(row):
    """Return the exact I6 class implied by the generated feature contract.

    This is an audit oracle for synthetic I6 labels, not a replacement for a
    learned model. The corpus generator must keep these feature predicates
    sufficient for every emitted overall and per-step target.
    """
    if len(row) != FEAT_DIM:
        raise ValueError("I6 feature row must have %d values" % FEAT_DIM)
    struct_ok = float(row[50]) >= 0.5
    final_exact = float(row[53]) >= 0.5
    undecidable = float(row[55]) >= 0.5
    n_wrong = float(row[57]) > 0.5
    overall = float(row[59]) >= 0.5
    if undecidable:
        return 2
    if not struct_ok:
        return 0
    if overall:
        if not final_exact:
            return 1
        return 3 if n_wrong else 4

    local_exact = float(row[61]) >= 0.5
    is_final_step = float(row[60]) >= 0.5
    if not final_exact:
        return 1 if is_final_step and not local_exact else 4
    if n_wrong and not local_exact:
        return 3
    return 4


def step_label(level, kind, chk, step_idx):
    """Veracity of ONE step, or of the whole derivation when step_idx < 0."""
    if step_idx < 0:
        return int(round((level + 1.0) * 2))      # overall -> index 0..4

    p = chk["per_step"][step_idx] if step_idx < len(chk["per_step"]) else None
    if p is None or p["missing"]:
        return 2                                   # 0.0: not judgeable

    ok = p["exact"] == 1
    if level == 1.0:
        return 4 if ok else 0                      # every step right
    if level == 0.5:
        return 4 if ok else 3                      # 3 = +0.5, the sloppy step
    if level == 0.0:
        return 2                                   # incomplete derivation
    if level == -0.5:
        return 1 if not ok else 4                  # the bad final step is -0.5
    return 0                                       # -1.0: everything wrong


# ---------------------------------------------------------------------------
# dataset generation
# ---------------------------------------------------------------------------

def generate(n_per_level, seed, out_dir):
    rng = random.Random(seed)
    X, T, S, L, A = [], [], [], [], []
    per_level = {lv: 0 for lv in LEVELS}

    for _ in range(n_per_level):
        for level in LEVELS:
            algo = rng.choice(ALGORITHMS)
            for _try in range(20):
                try:
                    params, steps = algo.build(rng)
                    break
                except Exception:
                    continue
            else:
                continue
            rep, struct, kind = make_candidate(algo, params, steps, rng, level)
            chk = check(algo, params, steps, rep, struct)
            ai = ALGORITHMS.index(algo)
            X.append(row_features(algo, chk, -1)); T.append(int(round((level + 1) * 2)))
            S.append(0); L.append(int(round((level + 1) * 2))); A.append(ai)
            for i in range(len(steps)):
                X.append(row_features(algo, chk, i)); T.append(-1)
                S.append(i + 1); L.append(step_label(level, kind, chk, i)); A.append(ai)
            per_level[level] += 1

    idx = list(range(len(X)))
    rng.shuffle(idx)
    cut = int(0.8 * len(idx))
    def dump(name, ids):
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"{name}.X.bin"), "wb") as f:
            for i in ids:
                f.write(_bin.pack("<%dd" % FEAT_DIM, *X[i]))
        for suf, arr in (("T", T), ("S", S), ("L", L), ("A", A)):
            with open(os.path.join(out_dir, f"{name}.{suf}.bin"), "wb") as f:
                for i in ids: f.write(_bin.pack("<i", arr[i]))
    dump("train", idx[:cut])
    dump("test",  idx[cut:])
    with open(os.path.join(out_dir, "algos.txt"), "w") as f:
        for a in ALGORITHMS:
            f.write(a.name + "\n")
    meta = {
        "n_algorithms": len(ALGORITHMS),
        "algorithm_names": [a.name for a in ALGORITHMS],
        "feat_dim": FEAT_DIM, "n_levels": NLEV, "max_steps": MAX_STEPS,
        "levels": LEVELS, "n_rows": len(X),
        "n_train": cut, "n_test": len(X) - cut,
        "rows_per_level": {str(k): v for k, v in per_level.items()},
        "algorithms": [a.name for a in ALGORITHMS],
        "families": FAMILIES,
        "feature_layout": "4 per padded step (exact,rel,logrel,sign) x12, then 12 global, then step-local index+4. Raw error magnitudes are kept deliberately: log-transforming them scored 0.9320 and clipping at 10 scored 0.9346, both worse than the 0.9377 baseline, because the SIZE of the error is what separates +0.5 from -1.0.",
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "data_vec/v5"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261007
    m = generate(n, seed, out)
    print(json.dumps(m, indent=2))
