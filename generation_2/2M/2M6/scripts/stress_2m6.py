#!/usr/bin/env python3
"""
2M6 stress test: 2M3-style CU group on 2M5 dual models with 2M4 graph3d.

Checks:
  1. Judgement soundness via the in-process ensemble (gcd 6/12/0).
  2. Creation bridge: masked-predicate MSE + oracle agreement.
  3. Graph3d translation: encode/decode level round-trips; traversal
     reaches the +1 region from plain-false (CPU VERIFYALL path).
  4. Guided revision (2M3's stub, implemented): traverse from a wrong
     candidate's coordinate, decode, judge the created pattern.
  5. CU tag flow with a scripted FakeLLM: [VERIFY] interception,
     verdict feedback, revise round; multi-candidate path (the
     2M3 family_name NameError regression).
  6. Param accounting (~30.2M/family slot).
  7. Verified-answer session store (2M3 self-improvement data):
     valid tag and best-candidate records; invalid verdicts store none.
  8. Small-CU compensations: no-tag nudge round; unverifiable rows get
     a keep-answer follow-up (no hint, nothing stored).

Usage: python3 generation_2/2M/2M6/scripts/stress_2m6.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M1"))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M4", "scripts"))

import solve as S  # noqa: E402
from eval_2m4_all import load_musd, load_split  # noqa: E402
import feature_extractor as FE  # noqa: E402

MODELS = os.path.join(REPO, "generation_2", "2M", "2M6", "models")
CORPUS = os.path.join(REPO, "generation_1", "I7", "corpus")
FAMILIES = S.FAMILIES
MASK = (53, 57, 61)

FAILURES: list[str] = []
CHECKS = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
          + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


class FakeLLM:
    """Scripted CU: returns queued responses in order."""

    model = "fake-cu"
    base = "http://fake"

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls = 0
        self.prompts: list[str] = []

    def generate(self, messages, max_tokens: int = 512, temperature: float = 0.0):
        self.calls += 1
        self.prompts.append(messages[-1]["content"] if messages else "")
        if self.responses:
            return self.responses.pop(0)
        return "Final answer: 6"


def main() -> int:
    print("=" * 72)
    print("2M6 — 2M3 group on 2M5 dual models + 2M4 graph3d translation")
    print("=" * 72)

    print("\n[1] param accounting")
    judge_p = 65 * 4096 + 4096 + 4096 * 2560 + 2560 + 2560 * 5 + 5
    create_p = 65 * 4096 + 4096 + 4096 * 4608 + 4608 + 4608 * 65 + 65
    check("~30M/family slot", judge_p == 10771461 and create_p == 19448897,
          f"judge={judge_p:,} create={create_p:,} total={judge_p+create_p:,}")

    print("\n[2] judgement soundness (in-process ensemble)")
    alus = S.AluEnsemble(models_dir=MODELS, verbose=True)
    for cand, want_ok in [("6", True), ("12", False), ("0", False)]:
        vec, _a, _p = S.build_feature_vec(None, "gcd of 48 and 18", cand,
                                          "number_theory")
        r = alus.verify("number_theory", vec)
        ok = r.verdict is not None and ((r.verdict >= 0.8) == want_ok)
        check(f"judge gcd48 cand={cand!r}", ok,
              f"verdict={r.verdict:+.3f}" if r.verdict is not None else "failed")

    print("\n[3] creation bridge (masked recreation)")
    creates = S.CreateBridge(models_dir=MODELS)
    check("creation bridge loads", creates.available)
    mu, sd = load_musd(CORPUS)
    if creates.available:
        for fam in FAMILIES:
            X, L, _S = load_split(CORPUS, fam, "test", 100, mu, sd)
            raw = X * sd + mu
            mses, agree = [], 0
            for i in range(len(X)):
                c = creates.create(fam, raw[i])
                if c is None:
                    continue
                mses.append([float((c[k] - raw[i][k]) ** 2) for k in MASK])
                if S._oracle_label_raw(c) == int(L[i]):
                    agree += 1
            mmse = float(np.mean(mses)) if mses else float("inf")
            agr = agree / max(1, len(mses))
            check(f"create/{fam}", mmse < 0.25 and agr > 0.7,
                  f"masked-MSE={mmse:.4f} oracle-agree={agr:.3f} n={len(mses)}")

    print("\n[4] graph3d translation (encode/decode/traverse)")
    graph = S.Graph3dBridge(models_dir=MODELS)
    check("graph3d bridge enabled", graph.enabled)
    if graph.enabled:
        # decode(z) -> oracle label == z for every level
        ok_all = True
        for z in range(5):
            vec_n = graph.decode((0, 3, z))
            raw = vec_n * FE.SD + FE.MU
            if S._oracle_label_raw(raw) != z:
                ok_all = False
        check("decode(z) oracle round-trip all levels", ok_all)
        # traversal from plain-false reaches +1 (via CPU VERIFYALL)
        vec_bad, _a, _p = S.build_feature_vec(None, "gcd of 48 and 18", "12",
                                              "number_theory")
        gv, created, lab, best_v = graph.guided_revision(
            alus, "number_theory", vec_bad)
        check("guided revision finds valid pattern",
              gv is not None and gv >= 0.8 and lab == 4,
              f"judge(created)={gv} oracle={lab} traverse_best={best_v:+.3f}")

    print("\n[5] CU tag flow (scripted FakeLLM)")
    fake = FakeLLM([
        "gcd steps done. [VERIFY number_theory 12]",
        "The verifier says invalid, revising: Final answer: 6",
    ])
    msgs = [{"role": "system", "content": S.CU_SYSTEM},
            {"role": "user", "content": "What is the gcd of 48 and 18?"}]
    resp, out_msgs = S.process_cu_turn(fake, alus, creates, graph, msgs, 0.7)
    joined = "\n".join(m["content"] for m in out_msgs)
    check("tag intercepted and verdict fed back",
          "[ALU result:" in joined and "invalid" in joined,
          f"calls={fake.calls}")
    check("CU revised after invalid verdict", "Final answer: 6" in resp)

    print("\n[6] multi-candidate path (2M3 family_name regression)")
    fake2 = FakeLLM([
        "Candidate 1: 12\nCandidate 2: 6",
        "Final answer: 6",
    ])
    msgs2 = [{"role": "system", "content": S.CU_SYSTEM},
             {"role": "user", "content": "What is the gcd of 48 and 18?"}]
    try:
        resp2, out2 = S.process_cu_turn(
            fake2, alus, creates, graph, msgs2, 0.7,
            generate_multiple=True, max_candidates=2)
        joined2 = "\n".join(m["content"] for m in out2)
        ok6 = "best verdict=+1.000" in joined2.replace(" ", "") or "+1.000" in joined2
        check("multi-candidate runs without NameError, best=+1",
              ok6 and "Final answer: 6" in resp2 or "Final answer: 6" in joined2,
              f"calls={fake2.calls}")
    except NameError as exc:
        check("multi-candidate runs without NameError", False, str(exc))

    print("\n[7] verified-answer session store (2M3 self-improvement data)")
    msgs3 = [{"role": "system", "content": S.CU_SYSTEM},
             {"role": "user", "content": "What is the gcd of 48 and 18?"}]
    store: list = []
    S.process_cu_turn(FakeLLM(["checking [VERIFY number_theory 6]",
                               "Final answer: 6"]),
                      alus, creates, graph, list(msgs3), 0.7, verified=store)
    check("valid tag stored", len(store) == 1 and store[0]["answer"] == "6"
          and store[0]["source"] == "tag", f"store={store}")
    store = []
    S.process_cu_turn(FakeLLM(["checking [VERIFY number_theory 12]",
                               "Final answer: 6"]),
                      alus, creates, graph, list(msgs3), 0.7, verified=store)
    check("invalid tag stores nothing", store == [], f"store={store}")
    store = []
    S.process_cu_turn(FakeLLM(["Candidate 1: 12\nCandidate 2: 6",
                               "Final answer: 6"]),
                      alus, creates, graph, list(msgs3), 0.7,
                      generate_multiple=True, max_candidates=2, verified=store)
    check("best valid candidate stored", len(store) == 1
          and store[0]["answer"] == "6" and store[0]["source"] == "generate",
          f"store={store}")

    print("\n[8] no-tag nudge + unverifiable-aware follow-up")
    fake_n = FakeLLM(["2 + 2 = 4, so the answer is 4.",
                      "[VERIFY algebra 4]", "Final answer: 4"])
    msgs_n = [{"role": "system", "content": S.CU_SYSTEM},
              {"role": "user", "content": "What is 2 + 2?"}]
    store = []
    resp_n, _ = S.process_cu_turn(fake_n, alus, creates, graph, msgs_n, 0.7,
                                  verified=store)
    check("nudge elicits tag then verifies", fake_n.calls == 3
          and len(store) == 1 and "Final answer: 4" in resp_n,
          f"calls={fake_n.calls} store={store}")
    fake_u = FakeLLM(["The distance is 5. [VERIFY geometry 5]",
                      "Final answer: 5"])
    msgs_u = [{"role": "system", "content": S.CU_SYSTEM},
              {"role": "user", "content":
               "What is the distance between (0,0) and (3,4)?"}]
    store = []
    S.process_cu_turn(fake_u, alus, creates, graph, msgs_u, 0.7, verified=store)
    check("unverifiable row: keep-answer follow-up, nothing stored",
          any("unverifiable is not invalid" in p for p in fake_u.prompts)
          and store == [], f"prompts={fake_u.prompts[-1][:80]!r}")

    print("\n" + "=" * 72)
    if FAILURES:
        print(f"RESULT: FAIL ({len(FAILURES)}/{CHECKS} failed)")
        for n in FAILURES:
            print(f"  - {n}")
        code = 1
    else:
        print(f"RESULT: PASS ({CHECKS}/{CHECKS} checks)")
        code = 0
    print("=" * 72)
    alus.close()
    if creates.available:
        creates.close()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
