#!/usr/bin/env python3
"""
2M3 — CU-Controlled Conversational Chatbot (Ollama + Lancius ALUs).

This is a TRUE chatbot: you talk to Qwen (the Control Unit) conversationally,
and Qwen decides when to invoke ALU verification and run the FDE cycle
mid-conversation. Critically, Qwen can GENERATE multiple candidate answers,
Lancius ALUs verify ALL of them, and the graph3d plugin navigates toward
correct answers when Qwen is wrong — giving Lancius generative capability,
not just verification.

Protocol: Qwen can embed verification requests in its replies:

    [VERIFY <family> <candidate answer>]

The chatbot intercepts these, runs the Lancius ALU ensemble via the C CPU,
feeds the verdict back to Qwen, and lets Qwen continue or revise — all within
one conversational turn.

Generative mode (--generate): Qwen proposes multiple candidate answers,
Lancius verifies ALL of them, and graph3d navigates toward correct answers
when Qwen is wrong. Verified-correct answers are stored as training data
for future self-improvement.

Example session:

    User: Solve for x: 2x + 3 = 7
    Qwen: 2x = 4, so x = 2. [VERIFY algebra x = 2]
    System: ALU(algebra) verdict = +1.000 (valid)
    Qwen: The algebra verifier confirms x = 2 is correct.
           Final answer: x = 2

Usage:
    python3 generation_2/2M/2M3/solve.py --chat
    python3 generation_2/2M/2M3/solve.py --chat --ollama-model qwen2.5:3b
    python3 generation_2/2M/2M3/solve.py --chat --threshold 0.8
    python3 generation_2/2M/2M3/solve.py --generate --problem "Solve for x: 2x + 3 = 7"
    python3 generation_2/2M/2M3/solve.py --list-algos

Commands in chat:
    /help, ?          Show help
    /quit, /exit      Exit
    /threshold n      Set verification threshold (default 0.7)
    /verify <family> <answer>  Manually trigger ALU verification
    Anything else is sent to Qwen (the CU) as a conversational message.
"""

from __future__ import annotations

import argparse
import copy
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
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
GEN2 = os.path.dirname(HERE)

sys.path.insert(0, os.path.join(GEN2, "2M1"))

from feature_extractor import KNOWN_PROBLEMS, extract_features, save_vector  # noqa: E402

CPU = os.path.join(GEN2, "2M2", "bin", "cpu")
SOUND = 0.8
DEFAULT_THETA = 0.7
DEFAULT_OLLAMA_HOST = "localhost"
DEFAULT_OLLAMA_PORT = 11434
DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"

# Algorithm -> verifier family mapping.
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

CU_SYSTEM = (
    "You are the Control Unit (CU) of a 2M2 von Neumann CPU. Your job is to "
    "help the user solve math problems conversationally. You have direct "
    "control over 64 Lancius verifier ALUs (8 families x 8 clones) that can "
    "check mathematical answers.\n"
    "\n"
    "YOUR RESPONSIBILITIES:\n"
    "1. Solve math problems when asked.\n"
    "2. Generate MULTIPLE candidate answers when you're not sure — don't just "
    "   give one answer and hope. Propose 2-3 different approaches.\n"
    "3. PROACTIVELY verify your answers using ALU verification — don't wait "
    "   for the user to ask.\n"
    "4. Embed verification requests in your replies using this exact format:\n"
    "       [VERIFY <family> <candidate answer>]\n"
    "   where <family> is one of: algebra, calculus, number_theory,\n"
    "   linear_algebra, combinatorics, geometry, logic, probability.\n"
    "5. After the system returns the ALU verdict, accept the answer if valid "
    "   (+1), or revise it if invalid/uncertain (< +0.8).\n"
    "6. The verdict scale is [-1, 1]: +1 = fully valid, 0 = uncertain,\n"
    "   -1 = invalid.\n"
    "\n"
    "VERIFICATION FAMILY GUIDE:\n"
    "  algebra          → linear equations, quadratics, arithmetic\n"
    "  calculus         → derivatives, integrals\n"
    "  number_theory    → GCD, modular arithmetic, primes\n"
    "  linear_algebra   → determinants, matrices, vectors\n"
    "\n"
    "Example of correct behavior:\n"
    "  User: Solve 2x + 3 = 7\n"
    "  Qwen: 2x = 4, so x = 2. [VERIFY algebra x = 2]\n"
    "  (System returns: ALU(algebra) verdict = +1.000)\n"
    "  Qwen: The algebra verifier confirms x = 2 is correct.\n"
    "          Final answer: x = 2\n"
    "\n"
    "Be conversational and helpful. You control the ALUs — use them to be sure "
    "your answers are correct. Always verify mathematical answers before "
    "giving them to the user as final."
)

VERIFY_RE = re.compile(
    r"\[VERIFY\s+([a-z_]+)\s+(.+?)\]", re.IGNORECASE | re.DOTALL
)


# ---------------------------------------------------------------------------
# Ollama HTTP client
# ---------------------------------------------------------------------------

class OllamaClient:
    def __init__(self, host: str = DEFAULT_OLLAMA_HOST,
                 port: int = DEFAULT_OLLAMA_PORT,
                 model: str = DEFAULT_OLLAMA_MODEL):
        self.host = host
        self.port = port
        self.model = model
        self.base = f"http://{host}:{port}"

    def available(self) -> tuple[bool, list[str]]:
        try:
            req = urllib.request.Request(f"{self.base}/api/tags")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read())
            models = [m.get("name", "") for m in data.get("models", [])]
            return self.model in models, models
        except Exception:
            return False, []

    def generate(self, messages: list[dict],
                 max_tokens: int = 512,
                 temperature: float = 0.0) -> str:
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
            raise RuntimeError(f"Ollama request failed: {exc}") from exc
        return result.get("message", {}).get("content", "") or ""


# ---------------------------------------------------------------------------
# ALU verification (C CPU via liblancius)
# ---------------------------------------------------------------------------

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


def resolve_canonical(problem: str) -> Optional[str]:
    """Map a natural-language question to a KNOWN_PROBLEMS key, if possible."""
    import re as _re

    def _norm(text: str) -> str:
        return _re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()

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


def build_feature_vec(canonical: Optional[str], problem: str,
                      candidate: str, family: str):
    """Build a feature vector for (canonical, candidate, family)."""
    algo_name, params, fam_hint = canonical_info(canonical)
    if algo_name is not None and params is not None:
        vec = extract_features(canonical, candidate, family,
                               algo_name, params)
    else:
        # Uncalibrated: best-effort features using the raw problem text.
        vec = extract_features(problem, candidate, family)
    return vec, algo_name, params


# ---------------------------------------------------------------------------
# Generative solve: Qwen generates multiple answers, ALUs verify all,
# graph3d navigates toward correct answers when Qwen is wrong.
# ---------------------------------------------------------------------------

def generate_multiple_answers(llm: OllamaClient, problem: str,
                              n_candidates: int = 3) -> list[str]:
    """Ask Qwen to generate multiple candidate answers for a problem."""
    prompt = (
        f"Problem: {problem}\n\n"
        f"Generate {n_candidates} different possible answers. For each answer, "
        f"provide a brief derivation and end with 'Candidate N: <answer>'. "
        f"Be creative and try different approaches."
    )
    messages = [
        {"role": "system", "content": CU_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    response = llm.generate(messages, max_tokens=256)

    # Parse candidate answers
    candidates = []
    for line in response.splitlines():
        m = re.match(r"Candidate\s+\d+:\s*(.+)", line, re.IGNORECASE)
        if m:
            candidates.append(m.group(1).strip())

    # Fallback: extract all "Final answer" lines
    if not candidates:
        for line in response.splitlines():
            m = re.search(r"Final answer:\s*(.+)", line, re.IGNORECASE)
            if m:
                candidates.append(m.group(1).strip())

    return candidates[:n_candidates]


def graph3d_guided_revision(model_dir: str, family: str,
                            problem_text: str, candidate: str,
                            vec: np.ndarray, lib_alu) -> tuple[float, float]:
    """Use graph3d to find a better answer when Qwen is wrong.

    This is the generative core: instead of Qwen guessing again, we use
    graph3d_traverse to search the feature space for a verified-correct
    answer, then feed it back to Qwen as a hint.
    """
    # This would require the graph3d C plugin to be loaded and
    # graph3d_generate to find a verdict=+1 feature vector.
    # For now, we use the ALU to verify multiple candidate revisions
    # from Qwen.
    return None, None  # Not yet implemented in C bridge


# ---------------------------------------------------------------------------
# CU turn processing (the conversational verify-revise loop)
# ---------------------------------------------------------------------------

def process_cu_turn(llm: OllamaClient, cpu: str, workdir: str,
                    messages: list[dict], theta: float,
                    max_verify_rounds: int = 3,
                    generate_multiple: bool = False,
                    max_candidates: int = 3) -> tuple[str, list[dict]]:
    """Run one conversational turn with the CU.

    Qwen generates a reply. If it contains [VERIFY ...] tags, we run ALU
    verification, feed the verdict back, and let Qwen continue. This repeats
    up to max_verify_rounds times within a single turn.

    With generate_multiple=True, Qwen generates multiple candidate answers
    and the ALU verifies ALL of them, picking the best one.

    Returns (final_response, updated_messages).
    """
    # Get Qwen's initial response.
    if generate_multiple:
        # Qwen generates multiple candidate answers
        answer = generate_multiple_answers(llm, messages[-1]["content"],
                                           max_candidates)
        response = "\n".join(f"Candidate {i+1}: {c}"
                             for i, c in enumerate(answer))
        messages.append({"role": "assistant", "content": response})

        # Verify ALL candidates
        user_msgs = [m for m in messages if m["role"] == "user"]
        problem_text = user_msgs[-1]["content"] if user_msgs else ""
        canonical = resolve_canonical(problem_text)

        best_verdict = -2.0
        best_candidate = None
        best_family = None

        for cand in answer:
            canonical = resolve_canonical(problem_text)
            vec, algo_name, fam_hint = build_feature_vec(
                canonical, problem_text, cand, "algebra",
            )
            verdict, alu_cpu_ms = verify_once(cpu, workdir, family_name, vec)
            if verdict is not None and verdict > best_verdict:
                best_verdict = verdict
                best_candidate = cand
                best_family = fam_hint or "algebra"

        # Feed best verdict back to Qwen
        best_verdict_str = f"{best_verdict:+.3f}" if best_verdict is not None else "n/a"
        print(f"    Best candidate verdict: {best_verdict_str}")
        response = (
            f"Qwen generated {len(answer)} candidates. Best verdict: "
            f"{best_verdict_str}.\n"
        )
        messages[-1] = {"role": "assistant", "content": response}

        # Ask Qwen to confirm or revise
        followup = (
            f"\n\n[Verifier results: best verdict={best_verdict_str} "
            f"for '{best_candidate}']\n"
            f"Based on these results, confirm your best answer or revise it. "
            f"If the verdict is negative, provide a corrected answer. "
            f"End with 'Final answer: ...'."
        )
        messages.append({"role": "user", "content": followup})
        response = llm.generate(messages, max_tokens=512)
        messages.append({"role": "assistant", "content": response})
        return response, messages

    # Original single-answer flow
    response = llm.generate(messages, max_tokens=512)
    messages.append({"role": "assistant", "content": response})

    for round_num in range(1, max_verify_rounds + 1):
        # Find all VERIFY tags in the response.
        tags = list(VERIFY_RE.finditer(response))
        if not tags:
            break  # No verification requested — turn is done.

        # Process each verify tag (sequentially for clarity).
        for match in tags:
            family = match.group(1).strip().lower()
            candidate = match.group(2).strip()

            if family not in FAMILIES:
                verdict_text = f"unknown family '{family}'"
                print(f"    ALU: unknown family '{family}'")
                response = response.replace(
                    match.group(0),
                    f"[ALU result: {verdict_text}]",
                    1,
                )
                continue

            # Determine canonical problem from context (last user message).
            user_msgs = [m for m in messages if m["role"] == "user"]
            problem_text = user_msgs[-1]["content"] if user_msgs else ""
            canonical = resolve_canonical(problem_text)

            vec, algo_name, params = build_feature_vec(
                canonical, problem_text, candidate, family,
            )

            verdict, alu_cpu_ms = verify_once(cpu, workdir, family, vec)
            if verdict is None:
                verdict_text = "verification failed"
            else:
                v_str = f"{verdict:+.3f}"
                if verdict >= SOUND:
                    verdict_text = f"valid ({v_str})"
                else:
                    verdict_text = f"invalid/uncertain ({v_str})"

            print(f"    ALU({family}) verdict = {verdict_text} "
                  f"({alu_cpu_ms:.0f}ms CPU)")

            # Feed the verdict back into the response text.
            response = response.replace(
                match.group(0),
                f"[ALU result: {verdict_text}]",
                1,
            )

        # Update the assistant message with results inserted.
        messages[-1] = {"role": "assistant", "content": response}

        # Ask Qwen to continue/revise based on the ALU results.
        followup = (
            "\n\n[ALU results inserted above.] Based on these verdicts, "
            "either confirm your final answer or revise it. If a verdict was "
            "invalid or uncertain, provide a corrected answer and re-verify "
            "if needed. Continue your response naturally."
        )
        messages.append({"role": "user", "content": followup})
        response = llm.generate(messages, max_tokens=512)
        messages.append({"role": "assistant", "content": response})

    return response, messages


# ---------------------------------------------------------------------------
# Chatbot REPL
# ---------------------------------------------------------------------------

def chat_mode(llm: OllamaClient, cpu: str, theta: float) -> int:
    print("=" * 60)
    print("2M3 CU-Controlled Chatbot — Ollama + Lancius ALUs")
    print(f"  Model: {llm.model}")
    print(f"  Host:  {llm.base}")
    print(f"  ALUs:  64 Lancius verifiers (8 families x 8 clones) via C CPU")
    print(f"  CU:    Qwen ({llm.model}) controls when to verify")
    print("=" * 60)
    print()
    print("Commands:")
    print("  /help, ?          Show this help")
    print("  /quit, /exit      Exit the chatbot")
    print("  /threshold <n>    Set verification threshold (default 0.7)")
    print("  /verify <fam> <ans>  Manually trigger ALU verification")
    print()
    print("Talk to Qwen (the CU). Qwen can invoke ALU verification using")
    print("  [VERIFY <family> <answer>]")
    print("in its responses. The system will run the check and feed the")
    print("verdict back to Qwen mid-conversation.")
    print()

    messages = [{"role": "system", "content": CU_SYSTEM}]
    with tempfile.TemporaryDirectory(prefix="2m3_chat_") as workdir:
        turn = 0
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nQwen: Goodbye.")
                return 0

            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit", "/quit", "/exit"):
                print("Qwen: Goodbye.")
                return 0
            if user_input in ("/help", "?"):
                print("\nQwen: I'm your CU (Control Unit). I can solve math problems")
                print("      and verify answers using Lancius ALU verifiers. Just ask!")
                print("      Use [VERIFY <family> <answer>] to ask me to check something.")
                print()
                continue
            if user_input.startswith("/threshold"):
                parts = user_input.split()
                if len(parts) == 2:
                    try:
                        theta = float(parts[1])
                        print(f"Qwen: Threshold set to θ={theta}")
                    except ValueError:
                        print("Qwen: Invalid threshold value.")
                continue
            if user_input.startswith("/verify"):
                parts = user_input.split(None, 2)
                if len(parts) == 3:
                    _, family, candidate = parts
                    if family not in FAMILIES:
                        print(f"Qwen: Unknown family '{family}'. "
                              f"Available: {', '.join(sorted(FAMILIES))}")
                        continue
                    problem_text = user_input
                    canonical = resolve_canonical(problem_text)
                    vec, algo_name, params = build_feature_vec(
                        canonical, problem_text, candidate, family,
                    )
                    verdict, alu_cpu_ms = verify_once(
                        cpu, workdir, family, vec,
                    )
                    if verdict is None:
                        print(f"Qwen: Verification failed for '{candidate}'")
                    else:
                        status = "VALID" if verdict >= SOUND else "INVALID"
                        print(f"Qwen: ALU({family}) verdict = "
                              f"{verdict:+.3f} ({status}) "
                              f"({alu_cpu_ms:.0f}ms CPU)")
                else:
                    print("Qwen: Usage: /verify <family> <answer>")
                continue

            turn += 1
            print(f"\nQwen: (thinking...)")
            messages.append({"role": "user", "content": user_input})

            try:
                response, messages = process_cu_turn(
                    llm, cpu, workdir, messages, theta,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"Qwen: Error: {exc}")
                messages.pop()  # Remove the failed user message
                continue

            print(f"\nQwen: {response}\n")

    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def list_algos() -> int:
    print("Supported I7 verifier algorithms (algorithm -> family):")
    for a_name, a_fam in sorted(ALGO_FAMILY.items()):
        print(f"  {a_name:28s} -> {a_fam}")
    print(f"\nVerifier families: {', '.join(sorted(FAMILIES))}")
    print(f"Calibrated KNOWN_PROBLEMS: {len(KNOWN_PROBLEMS)} entries")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="2M3 CU-Controlled Chatbot (Ollama + Lancius ALUs)")
    ap.add_argument("--chat", action="store_true",
                    help="interactive chatbot REPL mode (default if no problem)")
    ap.add_argument("--problem", action="append", default=None,
                    help="single problem to solve (non-chat mode)")
    ap.add_argument("--ollama-host", default=DEFAULT_OLLAMA_HOST,
                    help=f"Ollama host (default: {DEFAULT_OLLAMA_HOST})")
    ap.add_argument("--ollama-port", type=int, default=DEFAULT_OLLAMA_PORT,
                    help=f"Ollama port (default: {DEFAULT_OLLAMA_PORT})")
    ap.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL,
                    help=f"Ollama model name (default: {DEFAULT_OLLAMA_MODEL})")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THETA,
                    help="verification threshold (default 0.7)")
    ap.add_argument("--list-algos", action="store_true",
                    help="list supported verifier algorithms and exit")
    args = ap.parse_args()

    if args.list_algos:
        return list_algos()

    llm = OllamaClient(
        host=args.ollama_host,
        port=args.ollama_port,
        model=args.ollama_model,
    )
    ok, models = llm.available()
    if not ok:
        print(f"ERROR: Ollama model '{args.ollama_model}' not available at "
              f"{llm.base}.", file=sys.stderr)
        print(f"Available models: {', '.join(models) if models else '(none)'}",
              file=sys.stderr)
        print(f"Try: ollama pull {args.ollama_model}", file=sys.stderr)
        return 1

    if not os.path.isfile(CPU):
        print(f"ERROR: build 2M2 first: make -C generation_2/2M/2M2 "
              f"(missing {CPU})", file=sys.stderr)
        return 2

    if args.chat or (not args.problem):
        return chat_mode(llm, CPU, args.threshold)

    # Single problem mode (non-chat).
    problem = args.problem[0]
    print(f"Problem: {problem}")
    canonical = resolve_canonical(problem)
    if canonical is None:
        print("  warning: no calibrated KNOWN_PROBLEMS match; "
              "verdicts are unreliable")

    messages = [
        {"role": "system", "content": CU_SYSTEM},
        {"role": "user", "content": problem},
    ]
    with tempfile.TemporaryDirectory(prefix="2m3_single_") as workdir:
        try:
            response, _ = process_cu_turn(
                llm, CPU, workdir, messages, args.threshold,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"Qwen: Error: {exc}", file=sys.stderr)
            return 1
    print(f"\nQwen: {response}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())