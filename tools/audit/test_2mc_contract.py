#!/usr/bin/env python3
"""2MC contract gate: checker semantics, wild prompts, GRPO gradient sign,
conformal stopping calibration, and the 2MC4 round-trip oracle.

Pure Python + NumPy; the C parity block compiles feature_full.c from source
with gcc into a temp directory.  Exit 0 iff every check passes.  Run with
`make check-2mc` (also part of `make check`).
"""

from __future__ import annotations

import os
import sys
from fractions import Fraction as F

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", ".."))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2MC", "2MC2", "creation",
                                "scripts"))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2MC", "2MC3",
                                "scripts"))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2MC", "2MC4",
                                "scripts"))

import polyvec_common as C  # noqa: E402
import wild_common as W  # noqa: E402

CHECKS = 0
FAILS = 0


def check(cond, what: str) -> None:
    global CHECKS, FAILS
    CHECKS += 1
    if not cond:
        FAILS += 1
        print(f"  FAIL: {what}")


def contract_semantics() -> None:
    print("[1/7] checker semantics (nonzero components, projective distinct)")
    t0 = F(5, 2)
    cases = [
        ("Final answer: <2*t-5, 2*t^2-5*t>", 0, True, "valid d0"),
        ("Final answer: <2*t-5, 2*t^2-5*t>", 1, True, "non-proportional d1"),
        ("Final answer: <2*t-5, 2*t-5>", 0, True, "equal components allowed d0"),
        ("Final answer: <2*t-5, 2*t-5>", 1, False, "equal components rejected d1"),
        ("Final answer: <2*t-5, 4*t-10>", 1, False, "scalar multiple rejected d1"),
        ("Final answer: <2*t-5, 4*t-10>", 0, True, "scalar multiple allowed d0"),
        ("Final answer: <2*t-5, 6*t-15>", 1, False, "3x scalar multiple rejected d1"),
        ("Final answer: <0, 2*t-5>", 0, False, "zero p0 rejected d0"),
        ("Final answer: <0, 2*t-5>", 1, False, "zero p0 rejected d1"),
        ("Final answer: <2*t-5, 0>", 0, False, "zero p1 rejected d0"),
        ("Final answer: <0, 0>", 0, False, "zero vector rejected d0"),
        ("Final answer: <2*t-5, 4*t^2-8*t-5>", 1, True,
         "factored non-proportional d1"),
    ]
    FE = C.FE
    for text, d, want, name in cases:
        res = C.check_candidate(text, t0, d)
        check(res["parse_ok"] and res["accepted"] == want, f"checker {name}")
    # Step layout: eval0, eval1, nonzero0, nonzero1 [, distinct].
    st0 = FE._steps_polyvec_create({"t0": t0, "distinct": 0})
    st1 = FE._steps_polyvec_create({"t0": t0, "distinct": 1})
    check([s["name"] for s in st0] == ["eval0", "eval1", "nonzero0", "nonzero1"],
          "d0 step layout")
    check([s["name"] for s in st1] ==
          ["eval0", "eval1", "nonzero0", "nonzero1", "distinct"], "d1 step layout")
    # The checker's rep matches the step count on every verdict.
    for text, d, want, name in cases:
        res = C.check_candidate(text, t0, d)
        check(len(res["rep"]) == (5 if d else 4), f"rep length {name}")
    # Projective helper agrees with direct reasoning.
    check(C.poly_proportional((F(2), F(0), F(-5)), (F(4), F(0), F(-10))),
          "poly_proportional true for scalar multiple")
    check(not C.poly_proportional((F(2), F(0), F(-5)), (F(2), F(1), F(-5))),
          "poly_proportional false for non-proportional pair")
    check(C.poly_proportional((F(2), F(0), F(-5)), (F(2), F(0), F(-5))),
          "poly_proportional true for equal nonzero pair")
    check(not C.poly_proportional((F(0), F(0), F(0)), (F(2), F(0), F(-5))),
          "poly_proportional false when one component is zero")
    # Prompt template for the canonical witness parses back exactly.
    for d in (0, 1):
        pr = C.prompt_for(t0, d)
        parsed = FE.parse_params_from_problem(pr, "poly_vector_create")
        check(parsed is not None and parsed["t0"] == t0
              and int(parsed["distinct"]) == d, f"prompt_for parses back d={d}")
        check("nonzero" in pr, f"prompt_for states nonzero d={d}")
        if d:
            check("scalar multiple" in pr, "prompt_for states non-proportional")
        canon = C.canonical_coeffs(5, 2, d)
        check(C.check_candidate(C.format_candidate(canon), t0, d)["accepted"],
              f"canonical witness accepted d={d}")


def prompts_and_tasks() -> None:
    print("[2/7] wild task spec and prompt audit")
    tasks = W.build_tasks()
    check(len(tasks) == 545, "build_tasks returns 545 tasks")
    check(all(t["parse_audit"] for t in tasks), "every task prompt parses exactly")
    bad_wording = []
    for t in tasks:
        if not t.get("t0"):
            continue
        p = t["prompt"].lower()
        if "nonzero" not in p:
            bad_wording.append(t["id"])
        if int(t["distinct"]) == 1 and "scalar multiple" not in p:
            bad_wording.append(t["id"])
    check(not bad_wording, f"every solvable prompt states nonzero/non-proportional "
          f"(bad: {bad_wording[:5]})")
    # Supports and splits stay intact.
    splits = {}
    for t in tasks:
        splits[t["split"]] = splits.get(t["split"], 0) + 1
    check(splits == {"train": 100, "val": 50, "test_interp": 160,
                     "test_wild": 204, "test_adversarial": 31},
          f"split sizes {splits}")


def _eval_tokens(tokens, task, pp):
    """Evaluate a two-component prefix program with the policy's exact ops."""
    p = F(task["t0"]).numerator
    q = F(task["t0"]).denominator
    pos = 0

    def parse():
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        if tok == "t":
            return (F(0), F(1), F(0))
        if tok == "p":
            return (F(0), F(0), F(p))
        if tok == "np":
            return (F(0), F(0), F(-p))
        if tok == "q":
            return (F(0), F(0), F(q))
        if tok in ("0", "1", "2"):
            return (F(0), F(0), F(int(tok)))
        args = [parse() for _ in range(pp.ARITY[tok])]
        return pp.apply_op(tok, args)

    c0 = parse()
    c1 = parse()
    check(pos == len(tokens), "expert seed consumes every token")
    return c0, c1


def expert_seeds() -> None:
    print("[3/7] expert seed programs are checker-accepted (both grammars)")
    import program_policy as pp
    tasks = [t for t in W.build_tasks() if t.get("t0")]
    bad = []
    for lib in (False, True):
        pp.set_library(lib)
        for task in tasks:
            toks = pp.expert_tokens(task)
            c0, c1 = _eval_tokens(toks, task, pp)
            coef = c0 + c1
            res = W.check_candidate(C.format_candidate(coef),
                                    F(task["t0"]), task["distinct"])
            if not (res["parse_ok"] and res["accepted"]):
                bad.append((lib, task["id"], task["t0"], task["distinct"]))
    pp.set_library(False)
    check(not bad, f"all expert seeds accepted in both grammars "
          f"(bad: {bad[:4]})")
    # The t0 = 0 distinct base-grammar seed uses p0 + t^2 (not p0 + t).
    pp.set_library(False)
    zero_task = next(t for t in tasks
                     if t["t0"] == "0" and t["distinct"] == 1)
    toks = pp.expert_tokens(zero_task)
    c0, c1 = _eval_tokens(toks, zero_task, pp)
    check(C.poly_is_zero(c0) is False and C.poly_is_zero(c1) is False
          and not C.poly_proportional(c0, c1), "t0=0 distinct seed valid")


def _probs(pol, x, mask):
    _z1, _h1, _z2, _h2, logits = pol.forward(x)
    logits = np.where(mask, logits, -1e30)
    z = logits - logits.max()
    pr = np.exp(z)
    return pr / pr.sum()


def policy_grad_sign() -> None:
    print("[4/7] GRPO policy gradient: sign, entropy and KL finite differences")
    import program_policy as pp
    pp.set_library(False)
    tasks = [t for t in W.build_tasks()
             if t.get("t0") and t["split"] == "train" and t["distinct"] == 1]
    task = tasks[0]
    rng = np.random.default_rng(7)
    pol = pp.Policy(pp.NIN, 8, len(pp.VOCAB), 3)
    states = pp.build_forced(pol, task, pp.expert_tokens(task))
    check(bool(states), "forced expert trace builds")
    ref = pp.Policy(pp.NIN, 8, len(pp.VOCAB), 11)
    rng.shuffle(states)
    states = states[:12]
    adv = [0.8 if i % 2 == 0 else -0.5 for i in range(len(states))]
    beta = 0.25

    def loss(p):
        tot = 0.0
        for (x, mask, a), ad in zip(states, adv):
            pr = _probs(p, x, mask)
            pref = _probs(ref, x, mask)
            H = -float(np.sum(pr * np.log(pr + 1e-20)))
            kl = float(np.sum(pr * (np.log(pr + 1e-20)
                                    - np.log(pref + 1e-20))))
            tot += -ad * np.log(pr[a] + 1e-20) - 0.01 * H + beta * kl
        return tot

    grads = pp.policy_grad(pol, states, adv, ref, beta)
    eps = 1e-6
    for key, idx in (("W1", (0, 0)), ("W1", (3, 2)), ("b1", (1,)),
                     ("W2", (2, 1)), ("b2", (0,)), ("W3", (4, 2)),
                     ("b3", (5,))):
        orig = pol.params[key][idx]
        pol.params[key][idx] = orig + eps
        lp = loss(pol)
        pol.params[key][idx] = orig - eps
        lm = loss(pol)
        pol.params[key][idx] = orig
        num = (lp - lm) / (2 * eps)
        ana = float(grads[key][idx])
        check(abs(num - ana) <= 1e-5 * (1.0 + abs(num)),
              f"finite-difference grad {key}{idx}: ana={ana:.8f} num={num:.8f}")
    # Descent step on this gradient must increase log pi(a) for +advantage.
    x, mask, a = states[0]
    g = pp.policy_grad(pol, [states[0]], [1.0], None, 0.0)
    lp0 = float(np.log(_probs(pol, x, mask)[a] + 1e-20))
    p2 = pol.copy()
    p2.params = {k: v - 0.01 * g[k] for k, v in pol.params.items()}
    lp1 = float(np.log(_probs(p2, x, mask)[a] + 1e-20))
    check(lp1 > lp0, "descent step increases log pi(a) for positive advantage")


def conformal() -> None:
    print("[5/7] conformal cap calibration and stopping report")
    import program_policy as pp
    check(pp.conformal_cap([[True, True], [True, False], [True, True]]) == 1,
          "K=1 when all calibration prompts accept at sample 1")
    all_miss = [[False] * 4 for _ in range(20)]
    check(pp.conformal_cap(all_miss, alpha=0.05) == 4,
          "K clipped to sample window when calibration prompts miss")
    val_seqs = [[True, True, True]] * 19 + [[False, False, False]]
    check(pp.conformal_cap(val_seqs, alpha=0.05) == 3,
          "one calibration miss forces K to window cap at alpha=0.05")
    test_seqs = [[False, False, True], [True, True, True], [False, False, False]]
    r = pp.stopping_report(test_seqs, 2)
    check(r["conformal_K"] == 2, "stopping_report uses the supplied K")
    check(r["fixed_solved"] == round(2 / 3, 4), "fixed solved rate")
    check(r["conformal_missed"] == 1, "missed counts first-accept > K only")
    check(r["conformal_mean_samples"] == round((2 + 1 + 2) / 3, 3),
          "conformal mean samples uses min(first_accept, K)")
    # A different K changes the report without recalibration.
    r2 = pp.stopping_report(test_seqs, 1)
    check(r2["conformal_K"] == 1 and r2["conformal_missed"] == 1,
          "K=1 applied unchanged")


def roundtrip_oracle() -> None:
    print("[6/7] 2MC4 proposal filters, independent oracle and repair")
    import creation_roundtrip as CR
    import eval_wild_generator as EG
    import eval_world_repair as EW
    t0 = F(5, 2)
    coefs = [
        (F(0), F(0), F(0), F(2), F(0), F(-5)),
        (F(2), F(0), F(-5), F(0), F(0), F(0)),
        (F(2), F(0), F(-5), F(4), F(0), F(-10)),
        (F(2), F(0), F(-5), F(4), F(-8), F(-5)),
        (F(2), F(0), F(-5), F(2), F(0), F(-5)),
        (F(1), F(1), F(-1), F(2), F(0), F(-5)),
        (F(0), F(1), F(0), F(0), F(1), F(0)),
        (F(0), F(1), F(0), F(1), F(0), F(0)),
    ]
    for coef in coefs:
        for d in (0, 1):
            want = W.check_candidate(C.format_candidate(coef), t0, d)["accepted"]
            check(CR._oracle_ok(coef, t0, d) == want,
                  f"oracle agrees with checker d={d} coef={coef}")
    # Residual subtraction then repair preserves the root and satisfies the
    # contract (repair is defined on post-residual drafts).
    for coef in coefs:
        r0 = coef[0] * t0 * t0 + coef[1] * t0 + coef[2]
        r1 = coef[3] * t0 * t0 + coef[4] * t0 + coef[5]
        post = (coef[0], coef[1], coef[2] - r0, coef[3], coef[4], coef[5] - r1)
        for d in (0, 1):
            fixed = CR._repair(post, t0, d)
            check(CR._oracle_ok(fixed, t0, d),
                  f"repair yields contract-valid pair d={d} from {coef}")
    # Root candidates for distinct=1 never contain proportional pairs.
    bad_root = 0
    for i, (m0, n0, m1, n1) in enumerate(EG._root_candidates(5, 2, 1, 4)):
        if (m0 == 0 and n0 == 0) or (m1 == 0 and n1 == 0) or m0 * n1 == m1 * n0:
            bad_root += 1
        if i >= 600:
            break
    check(bad_root == 0, "root candidates skip zero and proportional pairs")
    pairs = EW.proposal_pairs(2)
    check(all(v0 != (0, 0) and v1 != (0, 0) for v0, v1 in pairs),
          "world-repair proposals exclude zero components")
    # End-to-end round trip on a small task sample.
    cands = W.grid_candidates(2)
    tasks = [t for t in W.build_tasks() if t.get("t0")][:12]
    for task in tasks:
        r = CR.run_task(task, cands, 8, 3)
        check(r["final"] and r["false_accept"] == 0 and r["false_reject"] == 0,
              f"round trip final/oracle clean task {task['id']}")


def c_extractor_parity() -> None:
    print("[7/7] C feature_full.c parity (compiled from source with gcc)")
    import ctypes
    import shutil
    import subprocess
    import tempfile
    FE = C.FE
    src = os.path.join(REPO, "generation_2", "2M", "2M1", "feature_full.c")
    tmp = tempfile.mkdtemp(prefix="2mc_fullc_")
    so = os.path.join(tmp, "feature_full.so")
    try:
        proc = subprocess.run(
            ["gcc", "-O2", "-shared", "-fPIC", "-o", so, src, "-lm"],
            capture_output=True, text=True)
        built = proc.returncode == 0 and os.path.exists(so)
        check(built, "feature_full.c compiles "
              f"(rc={proc.returncode}: {proc.stderr.strip()[:200]})")
        if not built:
            return
        lib = ctypes.CDLL(so)
        lib.lancius_extract_features.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.lancius_extract_features.restype = ctypes.c_int
        fam = FE.I7_FAM_ID.get("algebra", 0)
        p_d1 = "create two distinct polynomials that zero at t = 5/2"
        p_d0 = ("create a new vector of two nonzero polynomials which zeroes "
                "at t = 5/2")
        cases = [
            (p_d1, "Final answer: <2*t-5, 2*t^2-5*t>"),
            (p_d1, "Final answer: <0, 2*t-5>"),
            (p_d1, "Final answer: <2*t-5, 0>"),
            (p_d1, "Final answer: <0, 0>"),
            (p_d1, "Final answer: <2*t-5, 4*t-10>"),
            (p_d0, "Final answer: <0, 2*t-5>"),
            (p_d0, "Final answer: <2*t-5, 0>"),
            (p_d0, "Final answer: <0, 0>"),
            (p_d0, "Final answer: <2*t-5, 2*t^2-5*t>"),
        ]
        prev = FE._FULLC
        try:
            for inst, cand in cases:
                FE._FULLC = None
                py = FE.extract_features(inst, cand, "algebra",
                                         "poly_vector_create")
                out = (ctypes.c_double * FE.FEAT_DIM)()
                rc = lib.lancius_extract_features(
                    inst.encode("utf-8"), cand.encode("utf-8"), fam,
                    FE.MU.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    FE.SD.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), out)
                cc = np.array([out[i] for i in range(FE.FEAT_DIM)],
                              dtype=np.float64)
                diff = float(np.max(np.abs(py - cc)))
                check(rc == 0 and diff == 0.0,
                      f"C/Python parity rc={rc} diff={diff:.3e} {cand} :: {inst}")
        finally:
            FE._FULLC = prev
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    contract_semantics()
    prompts_and_tasks()
    expert_seeds()
    policy_grad_sign()
    conformal()
    roundtrip_oracle()
    c_extractor_parity()
    print(f"\n2MC CONTRACT GATE: {CHECKS} checks, {FAILS} failures")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
