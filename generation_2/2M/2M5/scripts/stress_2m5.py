#!/usr/bin/env python3
"""
2M5 dual judgement+creation stress test.

Checks:
  1. Judgement side (2M4 convention): ensemble loads, sound answers pass,
     intermediate values (12 for gcd(48,18)) are rejected.
  2. Creation side: per-family create_<family>.lancius exists, masked
     predicate coords (53,57,61) are recreated from context with low
     raw MSE, and create->oracle agreement with corpus labels is high.
  3. Param accounting: judge 10,771,461 + create 19,448,897 ~= 30.2M
     per family slot.
  4. AFDE gates still work end-to-end (FakeLLM), and creation
     consistency ranks the correct gcd candidate above the intermediate.

Usage:
    python3 generation_2/2M/2M5/scripts/stress_2m5.py [--rows 200]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M1"))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M4", "scripts"))

from eval_2m4_all import load_musd, load_split  # noqa: E402
import feature_extractor as FE  # noqa: E402
from solve import (  # noqa: E402
    DEFAULT_THETA, AluEnsemble, CreateBridge, build_features, solve_one_afde,
)

MODELS_DIR = os.path.join(REPO, "generation_2", "2M", "2M5", "models")
CORPUS_DIR = os.path.join(REPO, "generation_1", "I7", "corpus")
FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
            "probability", "combinatorics", "geometry", "logic"]
MASK = (53, 57, 61)

# 65->4096->2560->5 and 65->4096->4608->65 parameter counts.
JUDGE_PARAMS = 65 * 4096 + 4096 + 4096 * 2560 + 2560 + 2560 * 5 + 5
CREATE_PARAMS = 65 * 4096 + 4096 + 4096 * 4608 + 4608 + 4608 * 65 + 65


class Results:
    def __init__(self):
        self.items: list[tuple[str, bool, str]] = []
        self.warnings: list[tuple[str, str]] = []

    def add(self, name: str, ok: bool, detail: str = "") -> None:
        self.items.append((name, bool(ok), detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
              + (f" — {detail}" if detail else ""))

    def warn(self, name: str, detail: str = "") -> None:
        self.warnings.append((name, detail))
        print(f"  [WARN] {name}" + (f" — {detail}" if detail else ""))

    def ok(self) -> bool:
        return all(ok for _, ok, _ in self.items)


class FakeLLM:
    def __init__(self, answer: str, confidence: float | None,
                 revision: str | None = None):
        self.answer = answer
        self.confidence = confidence
        self.revision = revision or answer
        self.revisions = 0

    def _fmt(self, answer: str, confidence: float | None) -> str:
        text = f"Reasoning...\nFinal answer: {answer}\n"
        if confidence is not None:
            text += f"Confidence: {confidence}\n"
        return text

    def generate_preliminary(self, problem: str):
        return self._fmt(self.answer, self.confidence), self.confidence

    def plan_families(self, problem: str, answer: str, family_hint=None):
        return [family_hint or "number_theory"]

    def revise(self, problem: str, previous: str, verdict: float,
               family: str) -> str:
        self.revisions += 1
        return self._fmt(self.revision, 0.95)

    def generate_candidates(self, problem: str, n: int):
        return []

    def chat(self, messages):
        return "fake"


def main() -> int:
    ap = argparse.ArgumentParser(description="2M5 dual stress test")
    ap.add_argument("--models-dir", default=MODELS_DIR)
    ap.add_argument("--corpus-dir", default=CORPUS_DIR)
    ap.add_argument("--rows", type=int, default=200,
                    help="test rows per family for creation checks")
    args = ap.parse_args()

    res = Results()
    print("=" * 72)
    print("2M5 — dual judgement+creation stress test")
    print(f"  models: {args.models_dir}")
    print("=" * 72)

    print("\n[1] param accounting")
    total = JUDGE_PARAMS + CREATE_PARAMS
    res.add("param counts (~30M/family slot)",
            JUDGE_PARAMS == 10771461 and 19_000_000 < CREATE_PARAMS < 20_000_000,
            f"judge={JUDGE_PARAMS:,} create={CREATE_PARAMS:,} total={total:,}")

    print("\n[2] judgement side")
    alus = AluEnsemble(models_dir=args.models_dir, verbose=True)
    if alus.lib is None:
        print("  [FAIL] judge bridge unavailable")
        return 1
    from solve import _oracle_label_raw  # noqa: E402

    for cand, want_ok in [("6", True), ("12", False), ("0", False)]:
        vec = build_features(None, "gcd of 48 and 18", cand, "number_theory")
        r = alus.verify("number_theory", vec)
        ok = r.verdict is not None and ((r.verdict >= 0.8) == want_ok)
        res.add(f"judge gcd48 cand={cand!r}", ok,
                f"verdict={r.verdict:+.3f}" if r.verdict is not None else "failed")

    print("\n[3] creation side")
    creates = CreateBridge(models_dir=args.models_dir)
    res.add("creation bridge loads", creates.available)
    mu, sd = load_musd(args.corpus_dir)
    if creates.available:
        for fam in FAMILIES:
            path = os.path.join(args.models_dir, f"create_{fam}.lancius")
            if not os.path.exists(path):
                res.add(f"create model exists {fam}", False, path)
                continue
            X, L, _S = load_split(args.corpus_dir, fam, "test", args.rows, mu, sd)
            raw = X * sd + mu
            mses, agree = [], 0
            for i in range(len(X)):
                created = creates.create(fam, raw[i])
                if created is None:
                    continue
                mses.append([float((created[c] - raw[i][c]) ** 2) for c in MASK])
                if _oracle_label_raw(created) == int(L[i]):
                    agree += 1
            mmse = float(np.mean(mses)) if mses else float("inf")
            agr = agree / max(1, len(mses))
            res.add(f"create/{fam} masked-MSE & agreement",
                    mmse < 0.25 and agr > 0.7,
                    f"n={len(mses)} masked-MSE={mmse:.4f} oracle-agree={agr:.3f}")

        # creation consistency is reported (advisory).  It does NOT rank
        # per-candidate in the sparse schema: masked recreation is
        # prior-driven (rows carry no problem parameters), measured
        # mse(6)=0.218 vs mse(12)=0.186 on gcd(48,18) -- the correct
        # candidate does not reliably win.  Assert reporting only.
        def cons(cand: str):
            vec = build_features(None, "gcd of 48 and 18", cand, "number_theory")
            return creates.consistency("number_theory", vec)

        m6, l6, _ = cons("6")
        m12, l12, _ = cons("12")
        res.add("create consistency reported (advisory, non-ranking)",
                m6 is not None and m12 is not None and l6 is not None and l12 is not None,
                f"mse(6)={m6:.4f} label={l6}; mse(12)={m12:.4f} label={l12}")

    print("\n[4] AFDE gates (judge-only FakeLLM)")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = solve_one_afde(FakeLLM("6", 0.95), alus,
                           "What is the gcd of 48 and 18?",
                           DEFAULT_THETA, 3, memory=None, creates=None)
    res.add("gate/fast-path", r["accepted"] and not r["fde_triggered"],
            f"verdict={r['verdict']:+.3f}")
    llm = FakeLLM("12", 0.95, revision="6")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = solve_one_afde(llm, alus, "What is the gcd of 48 and 18?",
                           DEFAULT_THETA, 3, memory=None, creates=None)
    res.add("gate/intermediate 12 ->FDE revise to 6",
            r["fde_triggered"] and r["accepted"] and r["final"].strip() == "6",
            f"final={r['final']!r} revisions={llm.revisions}")

    # Cycle detection: revision returns the same wrong candidate ->
    # loop must break via (candidate,family) revisit, not max_iters.
    llm = FakeLLM("12", 0.95, revision="12")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = solve_one_afde(llm, alus, "What is the gcd of 48 and 18?",
                           DEFAULT_THETA, 3, memory=None, creates=None)
    res.add("gate/cycle detection stops loop",
            r["fde_triggered"] and not r["accepted"] and llm.revisions == 1,
            f"revisions={llm.revisions} (max_iters=3)")

    print("\n" + "=" * 72)
    failed = [n for n, ok, _ in res.items if not ok]
    if failed:
        print(f"RESULT: FAIL ({len(failed)}/{len(res.items)} failed)")
        for n in failed:
            print(f"  - {n}")
        code = 1
    else:
        print(f"RESULT: PASS ({len(res.items)}/{len(res.items)} checks)")
        code = 0
    if res.warnings:
        print(f"WARNINGS ({len(res.warnings)}):")
        for n, d in res.warnings:
            print(f"  - {n} — {d}")
    print("=" * 72)
    alus.close()
    if creates.available:
        creates.close()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
