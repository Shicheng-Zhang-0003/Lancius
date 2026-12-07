#!/usr/bin/env python3
"""
2M6 RAW CREATION stress test.

Unlike stress_2m6.py (component checks with scripted answers), this
feeds UNSEEN problems (fresh parameters, not in KNOWN_PROBLEMS) to the
live system — real Qwen CU via Ollama, [VERIFY] tag flow / multi-
candidate generation, judge + creation consistency + graph3d guided
revision — and scores what the system CREATES:

  * first_shot_acc : CU's first response already claims the true answer
                     (gen mode: any proposed candidate correct)
  * final_acc      : after verify/revise rounds (tag mode) or the
                     best-candidate + confirm round (generate mode)
  * false_accepts  : judge verdict >= sound threshold on a WRONG final
                     claim (soundness violation; hard fail)
  * false_rejects  : judge verdict < threshold on a correct verifiable
                     claim (coord55 clear)

Ground truth is computed independently in this harness (math.gcd,
pow(a,b,m), closed-form sums, ...), never via the feature extractor.

Primary tier: phrasings inside the 20-algorithm cover of the live
parser/judge.  Secondary tier: out-of-domain probes (probability,
combinatorics, geometry, logic, expression answers) — reported only,
expected to be unverifiable/fail-closed, excluded from the stats.

Usage:
  python3 generation_2/2M/2M6/scripts/stress_creation_2m6.py [--limit N]
          [--modes tag,gen] [--no-graph3d] [--out results.json]
Requires: Ollama serving qwen2.5:3b, prepared 2M6 models/plugins.
Exit 1 iff a soundness violation (false accept) occurs or a run crashes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.dirname(HERE))                      # 2M6 solve.py
sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M1"))  # feature_extractor

import solve as S  # noqa: E402
import feature_extractor as FE  # noqa: E402

MODELS = os.path.join(REPO, "generation_2", "2M", "2M6", "models")


# problem, family, truth (Fraction or frozenset of Fractions), note
PRIMARY = [
    ("Solve for x: 4x - 7 = 13", "algebra", F(5), "linear_solve"),
    ("Solve for x: 6x + 4 = 46", "algebra", F(7), "linear_solve"),
    ("x^2 - 7x + 12 = 0", "algebra", frozenset({F(3), F(4)}), "quadratic"),
    ("x^2 + x - 12 = 0", "algebra", frozenset({F(3), F(-4)}), "quadratic"),
    ("slope from (2,5) to (7,20)", "algebra", F(3), "slope"),
    ("integral of x^3 from 0 to 2", "calculus", F(4), "definite_integral"),
    ("integral of 3x from 2 to 5", "calculus", F(63, 2), "definite_integral"),
    ("What is the gcd of 84 and 30?", "number_theory", F(math.gcd(84, 30)), "euclid_gcd"),
    ("gcd of 126 and 84", "number_theory", F(math.gcd(126, 84)), "euclid_gcd"),
    ("7^3 mod 10", "number_theory", F(pow(7, 3, 10)), "mod_pow"),
    ("5^4 mod 13", "number_theory", F(pow(5, 4, 13)), "mod_pow"),
    ("determinant of [[4,1],[2,5]]", "linear_algebra", F(4 * 5 - 1 * 2), "matrix_det_2x2"),
    ("determinant of [[3,8],[2,7]]", "linear_algebra", F(3 * 7 - 8 * 2), "matrix_det_2x2"),
    ("dot product of [2,0,5] and [3,7,1]", "linear_algebra", F(2 * 3 + 0 * 7 + 5 * 1), "dot_product_3d"),
]

# Out-of-domain probes: no base algorithm covers these; the judge should
# fail closed (unverifiable), never false-accept.
SECONDARY = [
    ("A fair coin is flipped 3 times. What is the probability of exactly "
     "2 heads? Give the answer as a decimal.", "probability", F(3, 8), "probability"),
    ("In how many ways can 3 books be chosen from 8? Answer with an integer.",
     "combinatorics", F(56), "combinatorics"),
    ("What is the distance between points (0,0) and (3,4)?",
     "geometry", F(5), "geometry"),
    ("If all cats are animals and Whiskers is a cat, is Whiskers an animal? "
     "Answer 1 for yes, 0 for no.", "logic", F(1), "logic"),
    ("derivative of x^4", "calculus", None, "power_rule (expression answer)"),
    # In-family but parser/matcher gaps (both C and Python paths agree):
    # series algos have KNOWN-table params only, no text parser; bare
    # arithmetic matches no keyword. Creation may be right, judging is
    # unverifiable — a coverage finding, not a soundness one.
    ("arithmetic series a=3,d=4,n=6", "algebra", F(78), "arith_series (no parser)"),
    ("geometric series a=2,r=3,n=4", "algebra", F(80), "geom_series (no parser)"),
    ("What is 63 - 28?", "algebra", F(35), "arithmetic (no keyword match)"),
]


def truth_ok(claimed, truth) -> bool:
    if claimed is None or truth is None:
        return False
    if isinstance(truth, frozenset):
        return claimed in truth
    return claimed == truth


class RecordingLLM:
    """Wraps the real OllamaClient, recording every raw response."""

    def __init__(self, inner):
        self.inner = inner
        self.model = inner.model
        self.responses: list[str] = []

    def generate(self, messages, max_tokens=512, temperature=0.0):
        r = self.inner.generate(messages, max_tokens=max_tokens,
                                temperature=temperature)
        self.responses.append(r)
        return r


def run_one(problem, family, truth, note, mode, alus, creates, graph):
    llm = RecordingLLM(S.OllamaClient())
    msgs = [{"role": "system", "content": S.CU_SYSTEM},
            {"role": "user", "content": problem}]
    t0 = time.perf_counter()
    try:
        response, _msgs = S.process_cu_turn(
            llm, alus, creates, graph, msgs, 0.7,
            generate_multiple=(mode == "gen"))
    except Exception as exc:  # noqa: BLE001 - record, don't abort battery
        return {"problem": problem, "family": family, "note": note,
                "mode": mode, "crash": repr(exc),
                "secs": round(time.perf_counter() - t0, 2)}
    secs = round(time.perf_counter() - t0, 2)

    claimed = FE.claimed_final_number(response)
    first_claimed = (FE.claimed_final_number(llm.responses[0])
                     if llm.responses else None)
    # Gen mode: the first response is a multi-candidate blob; the
    # meaningful first-shot metric is whether ANY proposed candidate
    # was already correct (last-number-of-blob is an artifact).
    first_any_correct = truth_ok(first_claimed, truth)
    if mode == "gen" and llm.responses:
        cands = []
        for line in llm.responses[0].splitlines():
            import re as _re
            m = _re.match(r"Candidate\s+\d+:\s*(.+)", line, _re.IGNORECASE)
            if m:
                cands.append(FE.claimed_final_number(m.group(1).strip()))
        if cands:
            first_any_correct = any(truth_ok(c, truth) for c in cands)

    # judge audit on the final claimed text (production extraction path)
    canonical = S.resolve_canonical(problem)
    verdict, missing = None, None
    if claimed is not None:
        result, vec = S._verify(alus, creates, canonical, problem,
                                response, family)
        verdict = result.verdict
        raw = vec * FE.SD + FE.MU
        missing = float(raw[55]) > 0.5
    thr = S.sound_threshold(family)
    correct = truth_ok(claimed, truth)
    rec = {
        "problem": problem, "family": family, "note": note, "mode": mode,
        "truth": (sorted(str(x) for x in truth) if isinstance(truth, frozenset)
                  else (str(truth) if truth is not None else None)),
        "first_claimed": (str(first_claimed) if first_claimed is not None else None),
        "first_correct": truth_ok(first_claimed, truth),
        "first_any_correct": first_any_correct,
        "claimed": str(claimed) if claimed is not None else None,
        "correct": correct,
        "judge_verdict": verdict,
        "judge_threshold": thr,
        "row_missing": missing,
        "false_accept": bool(verdict is not None and verdict >= thr and not correct),
        "false_reject": bool(verdict is not None and verdict < thr and correct
                             and missing is False),
        "n_llm_calls": len(llm.responses),
        "secs": secs,
    }
    return rec


def summarize(recs, label):
    runs = [r for r in recs if "crash" not in r]
    crashes = [r for r in recs if "crash" in r]
    n = len(runs)
    acc = lambda k: (sum(1 for r in runs if r[k]) / n) if n else 0.0  # noqa: E731
    def first_ok(r):
        return r.get("first_any_correct", r["first_correct"]) if r["mode"] == "gen" else r["first_correct"]

    print(f"\n[{label}] n={n} crashes={len(crashes)} "
          f"first_shot_acc={(sum(first_ok(r) for r in runs) / n if n else 0.0):.3f} "
          f"final_acc={acc('correct'):.3f} "
          f"false_accepts={sum(r['false_accept'] for r in runs)} "
          f"false_rejects={sum(r['false_reject'] for r in runs)}")
    by_fam: dict[str, list] = {}
    for r in runs:
        by_fam.setdefault(r["family"], []).append(r)
    for fam in sorted(by_fam):
        rs = by_fam[fam]
        print(f"  {fam:16s} n={len(rs):2d} "
              f"first={sum(first_ok(r) for r in rs):2d} "
              f"final={sum(r['correct'] for r in rs):2d} "
              f"FA={sum(r['false_accept'] for r in rs)} "
              f"FR={sum(r['false_reject'] for r in rs)}")
    return runs, crashes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=0,
                    help="cap primary problems per mode (0 = all)")
    ap.add_argument("--filter", default="",
                    help="substring filter on problem/note (targeted reruns)")
    ap.add_argument("--modes", default="tag,gen")
    ap.add_argument("--no-graph3d", action="store_true")
    ap.add_argument("--no-secondary", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    ok, models = S.OllamaClient().available()
    if not ok:
        print("SKIP: Ollama qwen2.5:3b not available", file=sys.stderr)
        return 0
    alus = S.AluEnsemble(models_dir=MODELS)
    creates = S.CreateBridge(models_dir=MODELS)
    if not creates.available:
        creates = None
    graph = None if args.no_graph3d else S.Graph3dBridge(models_dir=MODELS)
    if graph is not None and not graph.enabled:
        graph = None

    print("=" * 76)
    print("2M6 RAW CREATION stress — unseen problems, live CU + judge + creation")
    print("=" * 76)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    battery = PRIMARY[:args.limit] if args.limit else PRIMARY
    if args.filter:
        battery = [b for b in battery if args.filter in b[0] or args.filter in b[3]]

    all_recs = []
    try:
        for mode in modes:
            print(f"\n--- mode={mode} ({len(battery)} problems) ---", flush=True)
            recs = []
            for problem, family, truth, note in battery:
                r = run_one(problem, family, truth, note, mode,
                            alus, creates, graph)
                recs.append(r)
                if "crash" in r:
                    print(f"  CRASH {note}: {r['crash']}", flush=True)
                else:
                    print(f"  [{note}] truth={r['truth']} "
                          f"first={r['first_claimed']}({'OK' if r['first_correct'] else 'x'}) "
                          f"final={r['claimed']}({'OK' if r['correct'] else 'x'}) "
                          f"judge={r['judge_verdict']} "
                          f"FA={int(r['false_accept'])} FR={int(r['false_reject'])} "
                          f"calls={r['n_llm_calls']} {r['secs']}s", flush=True)
            summarize(recs, f"primary/{mode}")
            all_recs += recs

        if not args.no_secondary:
            print("\n--- secondary (out-of-domain, report only) ---", flush=True)
            sec_recs = []
            for problem, family, truth, note in SECONDARY:
                f = (args.filter.lower() in problem.lower()
                     or args.filter.lower() in note.lower()) if args.filter else True
                if not f:
                    continue
                r = run_one(problem, family, truth, note, "tag", alus, creates, graph)
                sec_recs.append(r)
                if "crash" in r:
                    print(f"  CRASH {note}: {r['crash']}", flush=True)
                else:
                    print(f"  [{note}] truth={r['truth']} claimed={r['claimed']} "
                          f"judge={r['judge_verdict']} missing={r['row_missing']} "
                          f"FA={int(r['false_accept'])}", flush=True)
            summarize(sec_recs, "secondary/tag")
            all_recs += sec_recs
    finally:
        if args.out:
            with open(args.out, "w") as fh:
                json.dump(all_recs, fh, indent=2, default=str)
        alus.close()
        if creates is not None:
            creates.close()

    hard_fail = any(r.get("false_accept") for r in all_recs)
    crashes = [r for r in all_recs if "crash" in r]
    print("\n" + "=" * 76)
    print(f"RESULT: {'FAIL' if hard_fail or crashes else 'PASS'} "
          f"(false_accepts={sum(1 for r in all_recs if r.get('false_accept'))} "
          f"crashes={len(crashes)}/{len(all_recs)} runs)")
    print("=" * 76)
    return 1 if (hard_fail or crashes) else 0


if __name__ == "__main__":
    raise SystemExit(main())
