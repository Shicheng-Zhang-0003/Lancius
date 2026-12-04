#!/usr/bin/env python3
"""
2M3 solve loop: Asymmetric FDE Cycle — Ollama-native chatbot.

Architecture (AFDE cycle):

    1. FETCH:  Ollama preliminary solve → answer + self-reported confidence (0-1)
    2. EXECUTE: one small ALU pass (1 family × 8 clones, median verdict)
    3. DECODE:  asymmetric decision gate
       - Qwen conf ≥ θ  AND  ALU verdict ≥ +0.8   → ACCEPT (fast path)
       - Qwen conf < θ                              → full 2M2 FDE cycle
       - Qwen conf ≥ θ  AND  ALU verdict < +0.8   → full 2M2 FDE cycle
    4. WRITEBACK: accepted or revised answer

ALUs run exactly once per problem (one small pass), never per instruction.
The expensive 2M2 FDE cycle only fires when Qwen is uncertain or ALU
disagrees with Qwen's answer.

Backends:
  - ollama (default): talks to a local Ollama instance via HTTP API
  - transformers: loads Qwen2.5-3B directly (original 2M2/2M3 backend)

Usage:
    # Chatbot mode via Ollama (interactive REPL)
    python3 generation_2/2M3/solve.py --chat

    # Single problem via Ollama
    python3 generation_2/2M3/solve.py --problem "2x + 3 = 7"

    # Specify Ollama model and host
    python3 generation_2/2M3/solve.py --problem "2x + 3 = 7" \
        --ollama-model qwen2.5:3b --ollama-host localhost:11434

    # Use transformers backend instead
    python3 generation_2/2M3/solve.py --problem "2x + 3 = 7" --backend transformers

    # Adjust confidence threshold
    python3 generation_2/2M3/solve.py --problem "2x + 3 = 7" --threshold 0.8

    # List supported verifier algorithms
    python3 generation_2/2M3/solve.py --list-algos
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from fractions import Fraction as F
from typing import Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
GEN2 = os.path.dirname(HERE)

sys.path.insert(0, os.path.join(GEN2, "2M1"))
sys.path.insert(0, os.path.join(GEN2, "2M2", "scripts"))

from feature_extractor import KNOWN_PROBLEMS, extract_features, save_vector  # noqa: E402
from algos import ALGORITHMS  # noqa: E402

CPU = os.path.join(GEN2, "2M2", "bin", "cpu")
SOUND = 0.8
DEFAULT_THETA = 0.7
DEFAULT_OLLAMA_HOST = "localhost"
DEFAULT_OLLAMA_PORT = 11434
DEFAULT_OLLAMA_MODEL = "qwen3.5:4b"
MAX_NEW_TOKENS = 128
PLAN_TOKENS = 16

# Algorithm -> verifier family.
ALGO_FAMILY = {
    "chain_rule": "calculus",
    "definite_integral": "calculus",
    "power_rule": "calculus",
    "product_rule": "calculus",
    "quotient_rule": "calculus",
    "arithmetic": "algebra",
    "arithmetic_series": "algebra",
    "binomial_expand": "algebra",
    "difference_of_squares": "algebra",
    "linear_solve": "algebra",
    "perfect_square_trinomial": "algebra",
    "quadratic_formula": "algebra",
    "sum_of_cubes": "algebra",
    "slope_from_points": "algebra",
    "substitution_system": "algebra",
    "dot_product_3d": "linear_algebra",
    "gauss_2x2": "linear_algebra",
    "matrix_det_2x2": "linear_algebra",
    "euclid_gcd": "number_theory",
    "mod_pow_fast": "number_theory",
}

FAMILIES = sorted(set(ALGO_FAMILY.values()) | {
    "algebra", "calculus", "combinatorics", "geometry",
    "linear_algebra", "logic", "number_theory", "probability",
})

SOLVE_SYSTEM = (
    "You are a careful mathematical reasoner. Solve the problem with a short, "
    "clear derivation (at most 3 lines), then end with exactly two final lines: "
    "first 'Final answer: <answer>', then 'Confidence: <score>' where <score> "
    "is a number from 0.0 (completely unsure) to 1.0 (completely sure)."
)

# (question asked of LLM, canonical KNOWN_PROBLEMS key, expected answer keywords)
DEMO_PROBLEMS = [
    ("Solve for x: 2x + 3 = 7", "2x + 3 = 7", ["2", "x = 2"]),
    ("Solve x^2 - 5x + 6 = 0", "x^2 - 5x + 6 = 0", ["2", "3"]),
    ("What is the derivative of x^3?", "derivative of x^3", ["3x^2", "3x**2", "3 x^2"]),
    ("What is the gcd of 48 and 18?", "gcd of 48 and 18", ["6"]),
    ("What is the determinant of [[1,2],[3,4]]?",
     "determinant of [[1,2],[3,4]]", ["-2"]),
    ("What is 2^4 mod 7?", "2^4 mod 7", ["2"]),
]


# ---------------------------------------------------------------------------
# Ollama HTTP client
# ---------------------------------------------------------------------------

class OllamaClient:
    """Minimal HTTP client for a local Ollama instance."""

    def __init__(self, host: str = DEFAULT_OLLAMA_HOST,
                 port: int = DEFAULT_OLLAMA_PORT,
                 model: str = DEFAULT_OLLAMA_MODEL):
        self.host = host
        self.port = port
        self.model = model
        self.base = f"http://{host}:{port}"

    def available(self) -> tuple[bool, list[str]]:
        """Return (model_available, list_of_all_models)."""
        try:
            req = urllib.request.Request(f"{self.base}/api/tags")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read())
            models = [m.get("name", "") for m in data.get("models", [])]
            return self.model in models, models
        except Exception:
            return False, []

    def generate(self, messages: list[dict],
                 max_tokens: int = MAX_NEW_TOKENS,
                 temperature: float = 0.0) -> str:
        """Generate via Ollama /api/chat. Returns the assistant text."""
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            },
        }
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            f"{self.base}/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                result = json.loads(resp.read())
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Cannot connect to Ollama at {self.base}. "
                f"Is Ollama running? Try: ollama serve\n"
                f"Underlying error: {exc}"
            ) from exc
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Ollama request failed: {exc}"
            ) from exc
        return result.get("message", {}).get("content", "") or ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def resolve_canonical(problem: str) -> Optional[str]:
    if problem in KNOWN_PROBLEMS:
        return problem
    text = _norm(problem)
    candidates = [text]
    for prefix in (
        "solve for x ", "solve for ", "solve ",
        "what is the ", "what is ", "find the ", "find ",
        "calculate ", "compute ",
    ):
        if text.startswith(prefix):
            candidates.append(text[len(prefix):])
    stripped = [c.rstrip(" ?") for c in candidates]
    candidates.extend(stripped)
    keys = {_norm(key): key for key in KNOWN_PROBLEMS}
    for cand in candidates:
        if cand in keys:
            return keys[cand]
    matches = [(len(k), key) for k, key in keys.items() if k and k in text]
    if matches:
        return max(matches)[1]
    return None


def canonical_info(canonical: Optional[str]):
    if canonical is None or canonical not in KNOWN_PROBLEMS:
        return None, None, None
    algo_name, params = KNOWN_PROBLEMS[canonical]
    family = ALGO_FAMILY.get(algo_name, "algebra")
    return algo_name, params, family


def parse_confidence(text: str) -> Optional[float]:
    m = re.search(r"Confidence:\s*([0-9]*\.?[0-9]+)", text, re.IGNORECASE)
    if not m:
        return None
    try:
        val = float(m.group(1))
        if 0.0 <= val <= 1.0:
            return val
    except ValueError:
        pass
    return None


def final_answer_text(answer: str) -> str:
    match = re.search(r"Final answer:\s*(.+)", answer, re.IGNORECASE | re.DOTALL)
    if match:
        extracted = match.group(1).strip()
        lines = extracted.splitlines()
        return lines[0] if lines else ""
    # Fallback: use the last number-like token in the text.
    nums = re.findall(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?", answer)
    if nums:
        return nums[-1]
    return answer.strip()


def parse_families(plan_text: str, family_hint: Optional[str] = None) -> list[str]:
    fams = re.findall(r"VERIFYALL\s+R0\s*,\s*([a-z_]+)", plan_text)
    if not fams:
        fams = re.findall(r"VERIFY\s+R0\s*,\s*([a-z_]+)", plan_text)
    seen = []
    for fam in fams:
        if fam in FAMILIES and fam not in seen:
            seen.append(fam)
    return seen or [family_hint or "algebra"]


def verify_once(cpu: str, workdir: str, family: str, vec: np.ndarray):
    """Run ONE ALU verification pass (8 clones, median verdict).

    Returns (verdict, cpu_ms) or (None, None) on failure.
    """
    vec_path = os.path.join(workdir, "vector.bin")
    asm_path = os.path.join(workdir, "verify.asm")
    save_vector(vec, vec_path)
    with open(asm_path, "w") as fh:
        fh.write(f"LOAD R0, 0x100\nVERIFYALL R0, {family}\nHALT\n")

    t_cpu = time.time()
    proc = subprocess.run(
        [cpu, "--asm-file", asm_path, "--feature-file", vec_path,
         "--max-cycles", "10"],
        cwd=REPO, capture_output=True, text=True, timeout=300,
    )
    cpu_ms = (time.time() - t_cpu) * 1000.0
    output = proc.stdout + proc.stderr
    m = re.search(
        r"VERIFYALL\s+verdict=([+-]?\d+(?:\.\d+)?)", output,
    )
    if not m:
        m = re.search(r"VERIFY\s+verdict=([+-]?\d+(?:\.\d+)?)", output)
    if not m:
        return None, None
    return float(m.group(1)), cpu_ms


# ---------------------------------------------------------------------------
# Unified LLM interface (Ollama or transformers)
# ---------------------------------------------------------------------------

class LLM:
    """Unified interface for the CU (Qwen) across Ollama and transformers."""

    def __init__(self, backend: str, **kwargs):
        self.backend = backend
        self.max_new_tokens = kwargs.get("max_new_tokens", MAX_NEW_TOKENS)

        if backend == "ollama":
            host = kwargs.get("ollama_host", DEFAULT_OLLAMA_HOST)
            port = kwargs.get("ollama_port", DEFAULT_OLLAMA_PORT)
            model = kwargs.get("ollama_model", DEFAULT_OLLAMA_MODEL)
            self.client = OllamaClient(host=host, port=port, model=model)
            ok, models = self.client.available()
            if not ok:
                raise RuntimeError(
                    f"Ollama model '{model}' not available at "
                    f"{self.client.base}.\n"
                    f"Available models: {', '.join(models) if models else '(none)'}\n"
                    f"Try: ollama pull {model}  (and: ollama serve)"
                )
            self.system_prompt = kwargs.get("system_prompt", SOLVE_SYSTEM)
            self.model = None
            self.tokenizer = None
            self.solve_prefix = None
            self.plan_prefix = None

        elif backend == "transformers":
            import torch  # noqa: F401
            from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: F401
            import qwen_cu  # noqa: F402
            import solve as solve2m2  # noqa: F402

            teacher_dir = qwen_cu.TEACHER_DIR
            dtype = kwargs.get("dtype", "float32")
            self.tokenizer = AutoTokenizer.from_pretrained(
                teacher_dir, trust_remote_code=True,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                teacher_dir, dtype=dtype, trust_remote_code=True,
            )
            self.model.eval()
            self.system_prompt = SOLVE_SYSTEM
            self.client = None
            # Prefilled caches (built lazily on first generate).
            self._solve_prefix = None
            self._plan_prefix = None
            self._torch = torch
            self._qwen_cu = qwen_cu
            self._solve2m2 = solve2m2
        else:
            raise ValueError(f"Unknown backend: {backend}")

    # -- transformers internals ------------------------------------------------

    def _build_solve_prefix(self):
        if self._solve_prefix is None:
            self._solve_prefix = self._solve2m2.build_prefix(
                self.model, self.tokenizer, self.system_prompt,
            )
        return self._solve_prefix

    def _build_plan_prefix(self):
        if self._plan_prefix is None:
            self._plan_prefix = self._qwen_cu.make_prefix_cache(
                self.model, self.tokenizer,
            )
        return self._plan_prefix

    # -- unified generation ---------------------------------------------------

    def generate_preliminary(self, problem: str) -> tuple[str, Optional[float]]:
        """Qwen preliminary solve → (answer_text, confidence)."""
        if self.backend == "ollama":
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": f"Problem:\n{problem}"},
            ]
            text = self.client.generate(messages, self.max_new_tokens)
        else:
            prefix = self._build_solve_prefix()
            text = self._solve2m2.generate(
                self.model, self.tokenizer, prefix,
                f"Problem:\n{problem}", self.max_new_tokens,
            )
        return text, parse_confidence(text)

    def plan_families(self, problem: str, answer: str,
                      family_hint: Optional[str] = None) -> list[str]:
        """Qwen-as-CU picks verifier families, best first."""
        candidate = final_answer_text(answer)
        if self.backend == "ollama":
            hint = f"The problem is probably {family_hint}." if family_hint else ""
            prompt = (
                f"Problem: {problem}\n"
                f"Candidate answer: {candidate}\n"
                f"{hint}\n"
                f"You are the Control Unit of a 2M2 CPU. Choose up to 3 "
                f"verifier families, best first. Output a plan like:\n"
                f"VERIFYALL R0, algebra\n"
                f"Available families: {', '.join(sorted(FAMILIES))}"
            )
            messages = [
                {"role": "system", "content": "You are a CPU Control Unit."},
                {"role": "user", "content": prompt},
            ]
            plan = self.client.generate(messages, PLAN_TOKENS)
        else:
            prefix = self._build_plan_prefix()
            plan = self._qwen_cu.generate_plan(
                self.model, self.tokenizer, problem, candidate,
                family_hint, True, PLAN_TOKENS, False, prefix,
            )
        return parse_families(plan, family_hint)

    def revise(self, problem: str, previous: str, verdict: float,
               family: str, expected: Optional[list[F]] = None) -> str:
        """Ask Qwen to correct its previous answer given the ALU verdict."""
        candidate = final_answer_text(previous)
        ef = ""
        if expected:
            ef = f"Expected final value(s): {', '.join(str(v) for v in expected)}."

        if self.backend == "ollama":
            prompt = (
                f"Problem: {problem}\n"
                f"Previous answer: {candidate}\n"
                f"Verifier ({family} family) verdict: {verdict:+.3f} "
                f"(+1 fully valid, 0 uncertain, -1 invalid).\n"
                f"{ef}\n"
                f"The answer is probably wrong. Check each step and provide a "
                f"corrected answer. End with 'Final answer: ...' and "
                f"'Confidence: ...'."
            )
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ]
            return self.client.generate(messages, self.max_new_tokens)
        else:
            prefix = self._build_solve_prefix()
            return self._solve2m2.generate(
                self.model, self.tokenizer, prefix,
                (
                    "Problem:\n" + problem +
                    "\n\nPrevious answer:\n" + previous +
                    f"\n\nVerifier ({family} family) verdict: {verdict:+.3f} "
                    "(+1 fully valid, 0 uncertain, -1 invalid).\n"
                    f"{ef}\n"
                    "The answer is probably wrong. Check each step and provide a "
                    "corrected answer. End with 'Final answer: ...' and "
                    "'Confidence: ...'."
                ),
                self.max_new_tokens,
            )


# ---------------------------------------------------------------------------
# AFDE solve core
# ---------------------------------------------------------------------------

def solve_one_afde(llm: LLM, cpu: str, workdir: str, problem: str,
                   canonical: Optional[str], theta: float = DEFAULT_THETA,
                   max_iters: int = 3) -> dict:
    t_total = time.time()
    trace = []
    algo_name, params, family_hint = canonical_info(canonical)
    calibrated = canonical is not None and algo_name is not None

    # Expected final value(s) for calibrated problems (used in revision feedback).
    expected_final = None
    if calibrated and params is not None and algo_name is not None:
        for a in ALGORITHMS:
            if a.name == algo_name:
                steps = a._steps(params)
                expected_final = [F(s["value"]) for s in steps]
                break

    # --- FETCH: Qwen preliminary solve ---
    t_qwen = time.time()
    answer, confidence = llm.generate_preliminary(problem)
    t_qwen = time.time() - t_qwen

    candidate = final_answer_text(answer)
    conf_str = f"{confidence:.2f}" if confidence is not None else "n/a"
    raw_disp = answer[:120].replace("\n", " \\ ")
    print(f"  Qwen: {candidate[:80]}  conf={conf_str} ({t_qwen:.1f}s)  raw='{raw_disp}'")

    # --- EXECUTE: one small ALU pass ---
    if family_hint:
        gate_family = family_hint
    else:
        families = llm.plan_families(problem, candidate, None)
        gate_family = families[0]

    if algo_name is not None and params is not None:
        vec = extract_features(canonical, candidate, gate_family,
                               algo_name, params)
    else:
        vec = extract_features(problem, candidate, gate_family)

    t_alu = time.time()
    verdict, alu_cpu_ms = verify_once(cpu, workdir, gate_family, vec)
    t_alu = time.time() - t_alu
    verdict_str = f"{verdict:+.3f}" if verdict is not None else "n/a"
    print(f"  ALU gate: {gate_family} verdict={verdict_str} "
          f"({t_alu:.1f}s, {alu_cpu_ms:.0f}ms CPU)")
    trace.append({"stage": "alu_gate", "family": gate_family,
                  "verdict": verdict, "cpu_ms": alu_cpu_ms})

    # --- DECODE: asymmetric gate ---
    conf_ok = (confidence is not None and confidence >= theta)
    alu_ok = (verdict is not None and verdict >= SOUND)

    fde_triggered = False
    final_verdict = verdict
    final_answer = candidate

    if conf_ok and alu_ok:
        # Fast path: Qwen confident AND ALU agrees → accept immediately.
        conf_disp = f"{confidence:.2f}" if confidence is not None else "n/a"
        print(f"  GATE: ACCEPT (fast path: conf={conf_disp} ≥ θ={theta}, "
              f"verdict={verdict:+.3f} ≥ +0.8)")
    elif not conf_ok:
        # Qwen uncertain → full 2M2 FDE cycle.
        conf_disp = f"{confidence:.2f}" if confidence is not None else "n/a"
        print(f"  GATE: TRIGGER 2M2 FDE (conf={conf_disp} < θ={theta})")
        fde_triggered = True
        final_verdict, final_answer = _run_fde(
            llm, cpu, workdir, problem, canonical, candidate,
            gate_family, verdict, expected_final, max_iters, trace,
        )
    else:
        # Qwen confident but ALU disagrees → ALU caught an error → full FDE.
        conf_disp = f"{confidence:.2f}" if confidence is not None else "n/a"
        print(f"  GATE: TRIGGER 2M2 FDE (ALU verdict={verdict:+.3f} < +0.8 "
              f"despite conf={conf_disp} ≥ θ={theta})")
        fde_triggered = True
        final_verdict, final_answer = _run_fde(
            llm, cpu, workdir, problem, canonical, candidate,
            gate_family, verdict, expected_final, max_iters, trace,
        )

    accepted = (final_verdict is not None and final_verdict >= SOUND)
    elapsed = time.time() - t_total
    return {
        "problem": problem,
        "canonical": canonical,
        "qwen_answer": answer,
        "final": final_answer,
        "confidence": confidence,
        "gate_family": gate_family,
        "gate_verdict": verdict,
        "gate_verdict_str": verdict_str,
        "fde_triggered": fde_triggered,
        "accepted": accepted,
        "verdict": final_verdict,
        "trace": trace,
        "seconds": elapsed,
        "qwen_seconds": t_qwen,
        "alu_seconds": t_alu,
        "alu_cpu_ms": alu_cpu_ms,
    }


def _run_fde(llm, cpu, workdir, problem, canonical, initial_candidate,
             initial_family, initial_verdict, expected_final, max_iters,
             trace):
    """Run the full 2M2-style verify-revise loop using the unified LLM."""
    algo_name, params, family_hint = canonical_info(canonical)
    calibrated = canonical is not None and algo_name is not None

    answer = f"Final answer: {initial_candidate}\n"
    best = (initial_verdict or -2.0, initial_family, initial_candidate)

    for it in range(1, max_iters + 1):
        candidate = final_answer_text(answer)

        # Re-plan families each iteration (Qwen-as-CU).
        families = llm.plan_families(problem, candidate, family_hint)
        if family_hint and family_hint not in families:
            families.append(family_hint)

        best_iter = (-2.0, None, None)
        for family in families:
            if algo_name is not None and params is not None:
                vec = extract_features(canonical, candidate, family,
                                       algo_name, params)
            else:
                vec = extract_features(problem, candidate, family)
            verdict, cpu_ms = verify_once(cpu, workdir, family, vec)
            if verdict is None:
                continue
            trace.append({"stage": f"fde_iter{it}", "family": family,
                          "verdict": verdict, "cpu_ms": cpu_ms})
            print(f"    {family}: verdict={verdict:+.3f} ({cpu_ms:.0f}ms)")
            if verdict > best_iter[0]:
                best_iter = (verdict, family, cpu_ms)
            if verdict >= SOUND:
                break

        v, fam, _ = best_iter
        if fam is not None and v >= SOUND:
            return v, candidate

        if not calibrated:
            break
        if it == max_iters:
            break

        # Feed back to Qwen for revision.
        answer = llm.revise(problem, answer, v or -2.0, fam, expected_final)
        print(f"  revision: {final_answer_text(answer)[:80]}")

        if v is not None and v > best[0]:
            best = (v, fam, candidate)

    return best[0] if best[1] is not None else None, final_answer_text(answer)


# ---------------------------------------------------------------------------
# Chatbot (REPL) mode
# ---------------------------------------------------------------------------

def chat_mode(llm: LLM, cpu: str, theta: float,
              max_iters: int, max_new_tokens: int) -> int:
    """Interactive REPL: user types problems, AFDE verifies them."""
    print("2M3 Asymmetric FDE chatbot — Ollama backend")
    print(f"  Model: {llm.client.model if llm.backend == 'ollama' else 'transformers/Qwen2.5-3B'}")
    print(f"  Confidence threshold θ = {theta}")
    print("  Type 'quit', 'exit', or '/quit' to exit. Type '/help' for help.\n")

    with tempfile.TemporaryDirectory(prefix="2m3_chat_") as workdir:
        turn = 0
        while True:
            try:
                user_input = input("Problem: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye.")
                return 0

            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit", "/quit", "/exit"):
                print("Goodbye.")
                return 0
            if user_input in ("/help", "?"):
                print("Commands:")
                print("  /help, ?   Show this help")
                print("  /quit      Exit the chatbot")
                print("  /threshold <n>  Set confidence threshold (default 0.7)")
                print("  Any other text is treated as a math problem.")
                continue
            if user_input.startswith("/threshold"):
                parts = user_input.split()
                if len(parts) == 2:
                    try:
                        theta = float(parts[1])
                        print(f"Threshold set to θ={theta}")
                    except ValueError:
                        print("Invalid threshold value.")
                continue

            turn += 1
            canonical = resolve_canonical(user_input)
            print(f"\n[Turn {turn}] Problem: {user_input}")
            if canonical is None:
                print("  warning: no calibrated KNOWN_PROBLEMS match; "
                      "verdicts are unreliable")

            try:
                result = solve_one_afde(
                    llm, cpu, workdir, user_input, canonical, theta, max_iters,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"  ERROR: {exc}\n")
                continue

            path = "FAST" if not result["fde_triggered"] else "FDE"
            verdict_s = (f"{result['verdict']:+.3f}"
                         if result["verdict"] is not None else "n/a")
            conf_disp = (f"{result['confidence']:.2f}"
                         if result["confidence"] is not None else "n/a")
            print(f"  → [{path}] {result['final']}")
            print(f"     verdict={verdict_s} conf={conf_disp} "
                  f"accepted={result['accepted']} "
                  f"time={result['seconds']:.1f}s\n")

    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def list_algos() -> int:
    print("Supported I7 verifier algorithms (algorithm -> family):")
    for a in ALGORITHMS:
        fam = ALGO_FAMILY.get(a.name, "algebra")
        print(f"  {a.name:28s} -> {fam}")
    print(f"\nVerifier families: {', '.join(sorted(FAMILIES))}")
    print(f"Calibrated KNOWN_PROBLEMS: {len(KNOWN_PROBLEMS)} entries")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="2M3 Asymmetric FDE: Qwen preliminary + ALU gate (Ollama-native)")
    ap.add_argument("--problem", action="append", default=None,
                    help="problem text (repeatable; defaults to the demo set)")
    ap.add_argument("--canonical", default=None,
                    help="KNOWN_PROBLEMS key for feature extraction")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THETA,
                    help="confidence threshold θ (default 0.7)")
    ap.add_argument("--max-iters", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--backend", default="ollama",
                    choices=["ollama", "transformers"],
                    help="LLM backend (default: ollama)")
    ap.add_argument("--ollama-host", default=DEFAULT_OLLAMA_HOST,
                    help=f"Ollama host (default: {DEFAULT_OLLAMA_HOST})")
    ap.add_argument("--ollama-port", type=int, default=DEFAULT_OLLAMA_PORT,
                    help=f"Ollama port (default: {DEFAULT_OLLAMA_PORT})")
    ap.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL,
                    help=f"Ollama model name (default: {DEFAULT_OLLAMA_MODEL})")
    ap.add_argument("--dtype", default="float32",
                    choices=["auto", "float32", "bfloat16", "float16"],
                    help="transformers dtype (only used with --backend transformers)")
    ap.add_argument("--no-revise", action="store_true",
                    help="single pass: no revision loop even on ALU disagreement")
    ap.add_argument("--chat", action="store_true",
                    help="interactive chatbot REPL mode")
    ap.add_argument("--list-algos", action="store_true",
                    help="list supported verifier algorithms and exit")
    args = ap.parse_args()

    if args.list_algos:
        return list_algos()

    if args.chat:
        try:
            llm = LLM(
                backend=args.backend,
                ollama_host=args.ollama_host,
                ollama_port=args.ollama_port,
                ollama_model=args.ollama_model,
                dtype=args.dtype,
                max_new_tokens=args.max_new_tokens,
            )
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        if not os.path.isfile(CPU):
            print(f"ERROR: build 2M2 first: make -C generation_2/2M2 "
                  f"(missing {CPU})", file=sys.stderr)
            return 2
        return chat_mode(llm, CPU, args.threshold, args.max_iters,
                         args.max_new_tokens)

    if args.problem:
        problems = []
        for p in args.problem:
            canonical = args.canonical or resolve_canonical(p)
            problems.append((p, canonical, []))
    else:
        problems = DEMO_PROBLEMS

    try:
        llm = LLM(
            backend=args.backend,
            ollama_host=args.ollama_host,
            ollama_port=args.ollama_port,
            ollama_model=args.ollama_model,
            dtype=args.dtype,
            max_new_tokens=args.max_new_tokens,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if not os.path.isfile(CPU):
        print(f"ERROR: build 2M2 first: make -C generation_2/2M2 "
              f"(missing {CPU})", file=sys.stderr)
        return 2

    results = []
    fast_path_count = 0
    fde_count = 0
    with tempfile.TemporaryDirectory(prefix="2m3_afde_") as workdir:
        for question, canonical, expected in problems:
            print(f"\nProblem: {question}")
            if canonical is None:
                print("  warning: no calibrated KNOWN_PROBLEMS match; "
                      "verdicts are unreliable")
            result = solve_one_afde(
                llm, CPU, workdir, question, canonical, args.threshold,
                args.max_iters,
            )
            if expected:
                answer = _norm(result["final"]).replace(" ", "")
                result["correct"] = any(
                    _norm(k).replace(" ", "") in answer for k in expected
                )
            if result["fde_triggered"]:
                fde_count += 1
            else:
                fast_path_count += 1
            print(f"  final: {result['final']}")
            verdict_s = (f"{result['verdict']:+.3f}"
                         if result["verdict"] is not None else "n/a")
            print(f"  verdict={verdict_s} "
                  f"accepted={result['accepted']} "
                  f"fde={'yes' if result['fde_triggered'] else 'no'} "
                  f"time={result['seconds']:.1f}s "
                  f"(Qwen={result['qwen_seconds']:.1f}s "
                  f"ALU={result['alu_seconds']:.1f}s "
                  f"CPU={result['alu_cpu_ms']:.0f}ms)")
            results.append(result)

    print("\n=== Summary ===")
    for result in results:
        status = "ACCEPT" if result["accepted"] else "REVISE"
        verdict = result["verdict"]
        verdict_s = f"{verdict:+.3f}" if verdict is not None else "n/a"
        path = "FAST" if not result["fde_triggered"] else "FDE"
        extra = ""
        if "correct" in result:
            extra = " correct" if result["correct"] else " WRONG"
        conf_disp = (f"{result['confidence']:.2f}"
                     if result["confidence"] is not None else "n/a")
        print(f"  {status:6s} [{path:4s}] verdict={verdict_s:>6s}{extra}  "
              f"conf={conf_disp:>4s}  "
              f"{result['problem']} -> {result['final'][:60]}")
    print(f"\nPath breakdown: {fast_path_count} fast-path, "
          f"{fde_count} full-FDE out of {len(results)} problems")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
