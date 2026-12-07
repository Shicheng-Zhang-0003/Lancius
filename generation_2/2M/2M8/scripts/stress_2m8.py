#!/usr/bin/env python3
"""
2M8 forced-FDE stress (FakeLLM, no Ollama): every mathematical claim
must pass through the ALUs — there is no CU-discretion tag flow and
no AFDE fast path.

Checks:
  1. Param accounting (~30.2M/family slot, as 2M5/2M6).
  2. Accept first try: sound verdict -> ACCEPTED, stored, 1 round.
  3. Revise then accept: wrong draft -> forced revision prompt ->
     corrected draft accepted; store carries the final claim only.
  4. Exhaustion: always-wrong drafts -> NOT ACCEPTED after max
     rounds, nothing stored; repeated claim -> cycle break.
  5. No-claim draft -> forced "Final answer:" demand -> accepted.
  6. Unverifiable problem -> forced check + forced self-check round,
     fail-closed UNVERIFIABLE status, nothing stored. A wrong creation
     draft (<t-5, 1>) is challenged and revised by the self-check.
  7. Conversational turn -> plain reply, no FDE cycles burned.
  8. Generative: all candidates forced through ALUs; best accepted;
     all-wrong round -> forced fresh-candidate round -> accepted.

Usage: python3 generation_2/2M/2M8/scripts/stress_2m8.py
Exit 1 on any failure.
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.dirname(HERE))                      # 2M8 solve.py
sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M1"))

import solve as S  # noqa: E402

MODELS = os.path.join(REPO, "generation_2", "2M", "2M8", "models")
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


def turn(fake, problem, store, **kw):
    msgs = [{"role": "system", "content": S.CU_SYSTEM},
            {"role": "user", "content": problem}]
    return S.fde_turn(fake, ALUS, CREATES, None, msgs,
                      verified=store, **kw)


ALUS = CREATES = None


def main() -> int:
    global ALUS, CREATES
    print("=" * 72)
    print("2M8 forced FDE — no AFDE gate, no CU discretion")
    print("=" * 72)

    print("\n[1] param accounting")
    judge_p = 65 * 4096 + 4096 + 4096 * 2560 + 2560 + 2560 * 5 + 5
    create_p = 65 * 4096 + 4096 + 4096 * 4608 + 4608 + 4608 * 65 + 65
    check("~30M/family slot", judge_p == 10771461 and create_p == 19448897,
          f"judge={judge_p:,} create={create_p:,} total={judge_p+create_p:,}")

    ALUS = S.AluEnsemble(models_dir=MODELS)
    CREATES = S.CreateBridge(models_dir=MODELS)
    check("creation bridge loads", CREATES.available)
    GCD = "What is the gcd of 48 and 18?"

    print("\n[2] accept first try")
    store = []
    fake = FakeLLM(["48 = 18*2 + 12, 18 = 12 + 6.\nFinal answer: 6"])
    text, _m, res = turn(fake, GCD, store)
    check("accepted round 1, stored", res["status"] == "accepted"
          and res["rounds"] == 1 and len(store) == 1
          and store[0]["answer"] == "6" and store[0]["source"] == "fde"
          and "[FDE: ACCEPTED" in text, f"res={res} calls={fake.calls}")

    print("\n[3] revise then accept")
    store = []
    fake = FakeLLM(["48 mod 18 = 12, so gcd is 12.\nFinal answer: 12",
                    "18 mod 12 = 6, 12 mod 6 = 0.\nFinal answer: 6"])
    text, _m, res = turn(fake, GCD, store)
    check("accepted round 2 via forced revision", res["status"] == "accepted"
          and res["rounds"] == 2 and len(store) == 1
          and store[0]["answer"] == "6", f"res={res} store={store}")
    check("revision prompt carried verdict + creation label",
          len(fake.prompts) >= 2 and "FDE verdict" in fake.prompts[1]
          and "creation" in fake.prompts[1].lower(),
          f"prompt={fake.prompts[1][:110]!r}" if len(fake.prompts) > 1 else "n/a")

    print("\n[4] exhaustion + cycle detection")
    store = []
    fake = FakeLLM(["Final answer: 12", "Final answer: 18",
                    "Final answer: 24"])
    text, _m, res = turn(fake, GCD, store)
    check("always-wrong -> NOT ACCEPTED, 3 rounds, nothing stored",
          res["status"] == "invalid" and res["rounds"] == 3
          and store == [] and "NOT ACCEPTED" in text, f"res={res}")
    store = []
    fake = FakeLLM(["Final answer: 12", "Final answer: 12",
                    "Final answer: 12"])
    text, _m, res = turn(fake, GCD, store)
    check("repeated claim -> cycle break before max rounds",
          res["status"] == "invalid" and res["rounds"] == 2
          and fake.calls == 2 and store == [], f"res={res} calls={fake.calls}")

    print("\n[5] no-claim draft -> forced Final answer demand")
    store = []
    fake = FakeLLM(["I think it might be six-ish.",
                    "48 mod 18 = 12, 18 mod 12 = 6.\nFinal answer: 6"])
    text, _m, res = turn(fake, GCD, store)
    check("recovered round 2 and accepted", res["status"] == "accepted"
          and res["rounds"] == 2 and len(store) == 1, f"res={res}")

    print("\n[6] unverifiable problem fails closed (after self-check)")
    store = []
    fake = FakeLLM(["The distance is 5.\nFinal answer: 5",
                    "Rechecked: sqrt(9+16) = 5.\nFinal answer: 5"])
    text, _m, res = turn(fake, "What is the distance between (0,0) and (3,4)?",
                         store)
    check("UNVERIFIABLE after forced self-check round, nothing stored",
          res["status"] == "unverifiable" and res["rounds"] == 2
          and fake.calls == 2 and store == []
          and "UNVERIFIABLE" in text
          and "substitute" in fake.prompts[1].lower(), f"res={res}")

    print("\n[6b] creation draft challenged by forced self-check")
    store = []
    fake = FakeLLM([
        "Use <t - 5, 1>.\nFinal answer: <t - 5, 1>",
        "Component 1 is not zero at t=5. Use <t - 5, t^2 - 25>; both "
        "vanish at t=5.\nFinal answer: <t - 5, t^2 - 25>",
    ])
    text, _m, res = turn(fake, "now, CREATE a new vector which zeroes at t = 5",
                         store)
    # R6: the revised construction is now genuinely verified by the
    # poly_vector_create checker (accepted + stored), not merely
    # self-checked and released as unverifiable.
    check("wrong construction revised under self-check, then ACCEPTED",
          res["status"] == "accepted" and res["rounds"] == 2
          and "t^2 - 25" in text and len(store) == 1
          and store[0]["source"] == "fde", f"res={res} store={store}")

    print("\n[7] conversational turn bypasses the cycle")
    store = []
    fake = FakeLLM(["Hello! Ready when you are."])
    text, _m, res = turn(fake, "hello, are you ready to work?", store)
    check("plain reply, no FDE suffix, one call",
          res["status"] == "conversational" and fake.calls == 1
          and "[FDE:" not in text, f"res={res}")

    print("\n[8] generative: every candidate forced through ALUs")
    store = []
    fake = FakeLLM(["Candidate 1: 12\nCandidate 2: 6\nCandidate 3: 18"])
    text, _m, res = turn(fake, GCD, store, generate_multiple=True,
                         max_candidates=3)
    check("best candidate accepted round 1, stored as generate",
          res["status"] == "accepted" and res["rounds"] == 1
          and len(store) == 1 and store[0]["answer"] == "6"
          and store[0]["source"] == "generate", f"res={res} store={store}")
    store = []
    fake = FakeLLM(["Candidate 1: 12\nCandidate 2: 18",
                    "Candidate 1: 6"])
    text, _m, res = turn(fake, GCD, store, generate_multiple=True,
                         max_candidates=2)
    check("all-wrong round -> fresh candidates -> accepted round 2",
          res["status"] == "accepted" and res["rounds"] == 2
          and len(store) == 1 and store[0]["answer"] == "6",
          f"res={res} calls={fake.calls}")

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
    ALUS.close()
    CREATES.close()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
