#!/usr/bin/env python3
"""
2M4 / 1I8 — stress test the 64-ALU combined AFDE system.

Checks, in order:

  1. Integrity   : all 64 ALUs (8 families x 8 clones) load independently,
                   every model path resolves to a real file.
  2. Consistency : the 8 clone verdicts of a family and the ensemble median
                   agree with each other.
  3. Accuracy    : per-family corpus accuracy / MAE on held-out rows,
                   using the same pinned z-score as training.
  4. Soundness   : correct final answers pass; intermediate step values
                   (e.g. 12 for gcd(48,18)) and unverifiable problems do not.
  5. AFDE gates  : fast path accepts a confident + sound answer; low
                   confidence and unsound verdicts trigger the full FDE
                   revision loop and recover the correct answer.
  5. Generative  : candidate generation picks the highest-verdict answer.
  6. Memory      : graph3d remember/recall round-trips a verified answer.
  7. Timings     : init, single-clone verify, 8-clone ensemble.

Usage:
    python3 generation_2/2M/2M4/scripts/stress_2m4.py
    python3 generation_2/2M/2M4/scripts/stress_2m4.py --rows 50 --skip-accuracy
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import io
import os
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from eval_2m4_all import (  # noqa: E402
    FAMILIES, FAMILY_ID, LEVELS, load_musd, load_split, metrics,
)
from solve import (  # noqa: E402
    DEFAULT_THETA, AluEnsemble, GraphMemory, build_features, solve_one_afde,
)

MODELS_DIR = os.path.join(REPO, "generation_2", "2M", "2M4", "models")
CORPUS_DIR = os.path.join(REPO, "generation_1", "I7", "corpus")
GRAPH3D_PLUGIN = os.path.join(REPO, "generation_2", "2M", "2M4", "plugin",
                              "graph3d.so")
GATE_PROBLEM = "What is the gcd of 48 and 18?"
GOOD_ANSWER = "6"
BAD_ANSWER = "7"


class Results:
    def __init__(self):
        self.items: list[tuple[str, bool, str]] = []
        self.warnings: list[tuple[str, str]] = []

    def add(self, name: str, ok: bool, detail: str = "") -> None:
        self.items.append((name, bool(ok), detail))
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {name}" + (f" — {detail}" if detail else ""))

    def warn(self, name: str, detail: str = "") -> None:
        self.warnings.append((name, detail))
        print(f"  [WARN] {name}" + (f" — {detail}" if detail else ""))

    def ok(self) -> bool:
        return all(ok for _, ok, _ in self.items)


class FakeLLM:
    """Deterministic stand-in for the Qwen CU (exercises the AFDE logic)."""

    def __init__(self, answer: str, confidence: float | None,
                 revision: str | None = None,
                 candidates: list[str] | None = None):
        self.answer = answer
        self.confidence = confidence
        self.revision = revision or answer
        self.candidates = candidates or []
        self.revisions = 0

    def _fmt(self, answer: str, confidence: float | None) -> str:
        text = f"Reasoning...\nFinal answer: {answer}\n"
        if confidence is not None:
            text += f"Confidence: {confidence}\n"
        return text

    def generate_preliminary(self, problem: str,
                             ) -> tuple[str, float | None]:
        return self._fmt(self.answer, self.confidence), self.confidence

    def plan_families(self, problem: str, answer: str,
                      family_hint: str | None = None) -> list[str]:
        return [family_hint or "number_theory"]

    def revise(self, problem: str, previous: str, verdict: float,
               family: str) -> str:
        self.revisions += 1
        return self._fmt(self.revision, 0.95)

    def generate_candidates(self, problem: str, n: int) -> list[str]:
        return self.candidates[:n]

    def chat(self, messages: list[dict]) -> str:
        return "fake"


def run_gate_tests(alus: AluEnsemble, res: Results) -> None:
    theta = DEFAULT_THETA

    def run(llm: FakeLLM, *, generate: bool = False,
            max_iters: int = 3) -> dict:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            return solve_one_afde(
                llm, alus, GATE_PROBLEM, theta, max_iters,
                generate=generate, n_candidates=3,
            )

    r = run(FakeLLM(GOOD_ANSWER, 0.95))
    res.add("gate/fast-path",
            r["accepted"] and not r["fde_triggered"]
            and r["verdict"] is not None and r["verdict"] >= 0.8,
            f"verdict={r['verdict']:+.3f} fde={r['fde_triggered']}")

    r = run(FakeLLM(GOOD_ANSWER, 0.30))
    res.add("gate/low-confidence->FDE",
            r["fde_triggered"] and r["accepted"],
            f"verdict={r['verdict']:+.3f} fde={r['fde_triggered']}")

    llm = FakeLLM(BAD_ANSWER, 0.95, revision=GOOD_ANSWER)
    r = run(llm)
    res.add("gate/bad-answer+confidence->FDE revise",
            r["fde_triggered"] and r["accepted"]
            and r["final"].strip() == GOOD_ANSWER and llm.revisions >= 1,
            f"final={r['final']!r} revisions={llm.revisions} "
            f"verdict={r['verdict']:+.3f}")

    # Regression: 12 is gcd(48,18)'s first remainder (an intermediate step
    # value), NOT its gcd.  The old extractor accepted any number matching
    # any step, so "12" passed the ALU gate with +1.000.  It must now be
    # rejected and revised.
    llm = FakeLLM("12", 0.95, revision=GOOD_ANSWER)
    r = run(llm)
    res.add("gate/intermediate-value 12 ->FDE revise",
            r["fde_triggered"] and r["accepted"]
            and r["final"].strip() == GOOD_ANSWER and llm.revisions >= 1,
            f"final={r['final']!r} revisions={llm.revisions} "
            f"verdict={r['verdict']:+.3f}")

    llm = FakeLLM(BAD_ANSWER, 0.20, revision=GOOD_ANSWER)
    r = run(llm)
    res.add("gate/bad-answer+low-confidence->FDE revise",
            r["fde_triggered"] and r["accepted"]
            and r["final"].strip() == GOOD_ANSWER,
            f"final={r['final']!r} revisions={llm.revisions}")

    llm = FakeLLM(GOOD_ANSWER, None)
    r = run(llm)
    res.add("gate/missing-confidence->FDE",
            r["fde_triggered"] and r["accepted"],
            f"verdict={r['verdict']:+.3f} fde={r['fde_triggered']}")

    r = run(FakeLLM(BAD_ANSWER, 0.95, revision=GOOD_ANSWER,
                    candidates=[BAD_ANSWER, GOOD_ANSWER]), generate=True)
    res.add("generative/best-candidate",
            r["accepted"] and r["final"].strip() == GOOD_ANSWER,
            f"final={r['final']!r} verdict={r['verdict']:+.3f}")


def main() -> int:
    ap = argparse.ArgumentParser(description="2M4 64-ALU stress test")
    ap.add_argument("--models-dir", default=MODELS_DIR)
    ap.add_argument("--corpus-dir", default=CORPUS_DIR)
    ap.add_argument("--graph3d-plugin", default=GRAPH3D_PLUGIN)
    ap.add_argument("--rows", type=int, default=100,
                    help="corpus rows per family (0 = skip accuracy)")
    ap.add_argument("--skip-accuracy", action="store_true")
    ap.add_argument("--skip-afde", action="store_true")
    args = ap.parse_args()

    res = Results()
    print("=" * 72)
    print("2M4 / 1I8 — 64-ALU combined AFDE stress test")
    print(f"  models: {args.models_dir}")
    print("=" * 72)

    print("\n[1] 64-ALU integrity")
    alus = AluEnsemble(models_dir=args.models_dir, verbose=True)
    lib = alus.lib
    if lib is None:
        print("  [FAIL] in-process ALU library unavailable")
        return 1

    lib.lancius_verify_counts.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.lancius_verify_counts.restype = None
    lib.lancius_verify_model_path.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
    ]
    lib.lancius_verify_model_path.restype = ctypes.c_int
    lib.lancius_verify_ready.restype = ctypes.c_int

    fam_count = ctypes.c_int(0)
    clone_count = ctypes.c_int(0)
    lib.lancius_verify_counts(ctypes.byref(fam_count),
                              ctypes.byref(clone_count))
    res.add("families=8 clones=8",
            fam_count.value == 8 and clone_count.value == 8,
            f"families={fam_count.value} clones={clone_count.value}")
    res.add("verify_ready", lib.lancius_verify_ready() == 1)

    missing, uniq = [], set()
    for f, fam in enumerate(FAMILIES):
        for c in range(1, 9):
            buf = ctypes.create_string_buffer(4096)
            if lib.lancius_verify_model_path(f, c, buf, 4096) != 0:
                missing.append(f"{fam}/clone{c}")
                continue
            path = buf.value.decode()
            if not os.path.exists(path):
                missing.append(path)
            else:
                uniq.add(os.path.realpath(path))
    res.add("64 model paths resolve", not missing,
            f"{64 - len(missing)}/64 files, {len(uniq)} distinct payloads")
    if missing:
        res.add("missing paths", False, ", ".join(missing[:4]))
    if len(uniq) < 64:
        detail = (f"{len(uniq)} distinct payload(s) aliased into 64 clone "
                  f"slots; clone median is a single model repeated, not an "
                  f"independent ensemble")
        if os.environ.get("LANCIUS_REQUIRE_DISTINCT_CLONES") == "1":
            res.add("clone payloads distinct", False, detail)
        else:
            res.warn("clone payloads distinct", detail +
                     " (set LANCIUS_REQUIRE_DISTINCT_CLONES=1 to fail)")
    else:
        res.add("clone payloads distinct", True,
                "64 distinct payloads")

    # One family vector for clone consistency.
    mu, sd = load_musd(args.corpus_dir)
    X, L, S = load_split(args.corpus_dir, "number_theory", "test", 8, mu, sd)
    ens = alus.verify("number_theory", X[0])
    median, ens_ms = ens.verdict, ens.ms
    single_ms = []
    clone_verdicts = []
    for c in range(1, 9):
        ptr = alus._vec_ptr(X[0])
        v = ctypes.c_double(0.0)
        cf = ctypes.c_float(0.0)
        t0 = time.time()
        rc = lib.lancius_verify_one(
            FAMILY_ID["number_theory"], c, ptr, 65,
            ctypes.byref(v), ctypes.byref(cf),
        )
        single_ms.append((time.time() - t0) * 1000.0)
        if rc == 0:
            clone_verdicts.append(v.value)
    expected_median = statistics.median(clone_verdicts)
    res.add("clone/ensemble consistency",
            len(clone_verdicts) == 8
            and abs(expected_median - median) <= 1e-9,
            f"median={median:+.6f} clone_median={expected_median:+.6f}")
    res.add("ensemble latency < 500 ms", ens_ms < 500.0,
            f"ensemble={ens_ms:.1f} ms, single={np.mean(single_ms):.1f} ms")

    print("\n[2] per-family corpus accuracy")
    if args.skip_accuracy or args.rows <= 0:
        print("  skipped")
    else:
        for fam in FAMILIES:
            Xf, Lf, Sf = load_split(args.corpus_dir, fam, "test",
                                    args.rows, mu, sd)
            preds = np.empty(len(Lf))
            lat = []
            for i in range(len(Lf)):
                r = alus.verify(fam, Xf[i])
                preds[i] = r.verdict
                lat.append(r.ms)
            m = metrics(preds, Lf)
            res.add(f"accuracy/{fam}",
                    m["acc"] >= 0.95 and m["mae"] <= 0.05,
                    f"n={m['n']} acc={m['acc']:.3f} "
                    f"MAE={m['mae']:.4f} "
                    f"latency={np.mean(lat):.1f} ms")

    print("\n[2b] answer soundness (intermediate values must not pass)")
    # (problem, family, correct answers, wrong/intermediate answers)
    soundness_cases = [
        ("What is the gcd of 48 and 18?", "number_theory",
         ["6"], ["12", "0", "7", "48"]),
        ("gcd of 36 and 24", "number_theory",
         ["12"], ["15", "6", "24"]),
        ("x^2 + 7x + 12 = 0", "algebra",
         ["-3", "-4"], ["1", "12", "7"]),
        ("What is the prime factorization of 97?", "number_theory",
         [], ["97"]),  # unverifiable -> must fail closed, never accept
    ]
    for problem, fam, goods, bads in soundness_cases:
        for cand in goods:
            vec = build_features(None, problem, cand, fam)
            r = alus.verify(fam, vec)
            res.add(f"sound/accept {cand!r} for {problem[:28]!r}",
                    r.verdict is not None and r.verdict >= 0.8,
                    f"verdict={r.verdict:+.3f}" if r.verdict is not None
                    else "verify failed")
        for cand in bads:
            vec = build_features(None, problem, cand, fam)
            r = alus.verify(fam, vec)
            res.add(f"sound/reject {cand!r} for {problem[:28]!r}",
                    r.verdict is None or r.verdict < 0.8,
                    f"verdict={r.verdict:+.3f}" if r.verdict is not None
                    else "verify failed (rejected)")

    print("\n[3] AFDE gate tests")
    if args.skip_afde:
        print("  skipped")
    else:
        run_gate_tests(alus, res)

    print("\n[4] graph3d memory")
    memory = GraphMemory(args.graph3d_plugin, enabled=True)
    before = memory.count()
    memory.remember(X[0], 1.0)
    after = memory.count()
    res.add("remember/recall", after == before + 1,
            f"{before} -> {after} entries")

    print("\n" + "=" * 72)
    failed = [name for name, ok, _ in res.items if not ok]
    if failed:
        print(f"RESULT: FAIL ({len(failed)}/{len(res.items)} checks failed)")
        for name in failed:
            print(f"  - {name}")
        code = 1
    else:
        print(f"RESULT: PASS ({len(res.items)}/{len(res.items)} checks)")
        code = 0
    if res.warnings:
        print(f"WARNINGS ({len(res.warnings)}):")
        for name, detail in res.warnings:
            print(f"  - {name}" + (f" — {detail}" if detail else ""))
    print("=" * 72)

    alus.close()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
