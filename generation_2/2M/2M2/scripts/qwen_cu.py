#!/usr/bin/env python3
"""
2M2 Qwen Control Unit — planner and resident planner server.

Qwen2.5-3B acts as the CPU's Control Unit: given a math problem (and an
optional candidate answer), it chooses which Lancius ALU families to try,
in order, and emits a 2M2 assembly program implementing that strategy.

The C CPU then executes the emitted program at full speed: the deterministic
micro-coded fetch/decode/execute loop drives the 64 Lancius ALUs. This keeps
Qwen out of the per-instruction path, where a 3B CPU model would be far too
slow, while still letting Qwen make the control decisions.

`--serve` keeps the model resident and answers newline-delimited JSON
requests over a Unix socket, so repeated runs skip the model load.

Output (stdout): assembly text, one instruction per line (one-shot mode).
Diagnostics go to stderr so the C side can capture only the program.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import socket
import sys
import time
from typing import Optional

HERE = os.path.dirname(os.path.abspath(__file__))
GEN2 = os.path.dirname(HERE)
TEACHER_DIR = os.path.join(os.path.dirname(GEN2), "2M1", "teacher")

# Canonical I7 corpus order (see feature_extractor.I7_FAMILIES).
FAMILIES = [
    "algebra", "calculus", "linear_algebra", "number_theory",
    "probability", "combinatorics", "geometry", "logic",
]

FLAG_P = 0x04

SYSTEM_PROMPT = (
    "You are the control unit of a CPU whose arithmetic logic units are "
    "specialized mathematical verifiers. Given a math problem, choose up to "
    "three verifier families that are most likely to verify a candidate "
    "answer, best first. Available families: " + ", ".join(FAMILIES) + ". "
    "Reply with JSON only, exactly like: {\"families\": [\"algebra\"]}"
)


def build_plan(families: list[str], ensemble: bool = False) -> str:
    """Emit a 2M2 assembly program that tries each family in order."""
    fams = [f for f in families if f in FAMILIES][:3]
    if not fams:
        fams = ["algebra"]

    op = "VERIFYALL" if ensemble else "VERIFY"
    lines: list[str] = [
        f"; Qwen CU plan: families={','.join(fams)}"
        + (" (8-clone ensemble)" if ensemble else ""),
        "LOAD   R0, 0x100",
    ]

    # Layout: for each family except the last: VERIFY + BRANCH P -> done.
    # done is the final HALT.
    n = len(fams)
    done = 2 * n  # LOAD + n VERIFY + (n-1) BRANCH + HALT
    for i, fam in enumerate(fams):
        lines.append(f"{op} R0, {fam}")
        if i < n - 1:
            lines.append(f"BRANCH 0x{FLAG_P:02x}, {done}")
    lines.append("HALT")
    return "\n".join(lines)


def parse_families(text: str) -> list[str]:
    """Extract an ordered family list from the model output."""
    # Preferred: JSON object.
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            fams = data.get("families", [])
            if isinstance(fams, list):
                out = [str(f).strip().lower() for f in fams]
                out = [f for f in out if f in FAMILIES]
                if out:
                    return out[:3]
        except (json.JSONDecodeError, AttributeError):
            pass

    # Fallback: scan for family names in order of appearance.
    found: list[tuple[int, str]] = []
    lowered = text.lower()
    for fam in FAMILIES:
        idx = lowered.find(fam)
        if idx >= 0:
            found.append((idx, fam))
    found.sort()
    return [fam for _, fam in found][:3]


def _cache_kwarg() -> str:
    """transformers 5 renamed generate's past_key_values argument to cache."""
    import transformers
    major = int(transformers.__version__.split(".")[0])
    return "cache" if major >= 5 else "past_key_values"


def make_prefix_cache(model, tokenizer):
    """Prefill the fixed system + user-header prefix once."""
    import torch
    prefix = (
        "<|im_start|>system\n" + SYSTEM_PROMPT +
        "<|im_end|>\n<|im_start|>user\n"
    )
    ids = tokenizer(prefix, return_tensors="pt",
                    add_special_tokens=False).input_ids
    with torch.inference_mode():
        out = model(ids, use_cache=True)
    cache = getattr(out, "cache", None)
    if cache is None:
        cache = getattr(out, "past_key_values", None)
    return ids, cache


def generate_plan(model, tokenizer, problem: str, candidate: Optional[str],
                  family: Optional[str], ensemble: bool, max_new_tokens: int,
                  dry_run: bool = False, prefix_cache=None) -> str:
    """Return a 2M2 assembly plan for one problem."""
    if dry_run:
        fams = [family] if family in FAMILIES else []
        if not fams:
            fams = ["algebra", "calculus", "number_theory"]
        return build_plan(fams, ensemble=ensemble)

    user_parts = [f"Problem: {problem}"]
    if candidate:
        user_parts.append(f"Candidate answer: {candidate}")
    if family in FAMILIES:
        user_parts.append(f"The problem is probably {family}.")
    user_msg = "\n".join(user_parts)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]

    import torch  # local: dry-run must work without torch installed
    if prefix_cache is None:
        prefix_cache = make_prefix_cache(model, tokenizer)
    prefix_ids, cache = prefix_cache

    t0 = time.time()
    if cache is not None:
        # Reuse the prefilled system prefix; only the user text is new.
        cont = user_msg + "<|im_end|>\n<|im_start|>assistant\n"
        cont_ids = tokenizer(cont, return_tensors="pt",
                             add_special_tokens=False).input_ids
        attention_mask = torch.ones(
            1, prefix_ids.shape[1] + cont_ids.shape[1], dtype=torch.long,
        )
        gen_kwargs = {
            "input_ids": cont_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": tokenizer.eos_token_id,
            _cache_kwarg(): copy.deepcopy(cache),
        }
        with torch.inference_mode():
            out = model.generate(**gen_kwargs)
        prompt_len = cont_ids.shape[1]
    else:
        # Fallback: no usable prefix cache, prefill the full prompt.
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = tokenizer([prompt], return_tensors="pt")
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        prompt_len = inputs["input_ids"].shape[1]

    gen_s = time.time() - t0
    generated = tokenizer.decode(
        out[0][prompt_len:], skip_special_tokens=True,
    )
    print(f"Qwen raw ({gen_s:.2f}s): {generated.strip()!r}", file=sys.stderr)

    fams = parse_families(generated)
    if not fams:
        fams = [family] if family in FAMILIES else ["algebra"]
        print(f"Falling back to families={fams}", file=sys.stderr)

    return build_plan(fams, ensemble=ensemble)


def serve(sock_path: str, model, tokenizer, max_new_tokens: int,
          dry_run: bool) -> int:
    """Serve plans over a Unix socket, keeping the model resident."""
    if os.path.exists(sock_path):
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.connect(sock_path)
        except OSError:
            try:
                os.unlink(sock_path)  # stale socket
            except OSError:
                pass
        else:
            print(f"ERROR: planner already listening on {sock_path}",
                  file=sys.stderr)
            return 1
        finally:
            probe.close()

    prefix_cache = None
    if not dry_run:
        print("Building prefix KV cache ...", file=sys.stderr, flush=True)
        t0 = time.time()
        prefix_cache = make_prefix_cache(model, tokenizer)
        print(f"Prefix cache ready in {time.time()-t0:.2f}s",
              file=sys.stderr, flush=True)

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        srv.bind(sock_path)
        os.chmod(sock_path, 0o600)
        srv.listen(4)
        print(f"Qwen CU server listening on {sock_path}", file=sys.stderr,
              flush=True)

        while True:
            conn, _ = srv.accept()
            with conn:
                reader = conn.makefile("r", encoding="utf-8")
                line = reader.readline()
                if not line:
                    continue
                try:
                    req = json.loads(line)
                    problem = str(req.get("problem", ""))
                    if not problem:
                        raise ValueError("missing problem")
                    candidate = req.get("candidate") or None
                    family = req.get("family") or None
                    ensemble = bool(req.get("ensemble", False))
                    plan = generate_plan(
                        model, tokenizer, problem, candidate, family,
                        ensemble, max_new_tokens, dry_run, prefix_cache,
                    )
                    lines = plan.splitlines()
                    payload = f"OK {len(lines)}\n" + "".join(
                        f"{plan_line}\n" for plan_line in lines
                    )
                    conn.sendall(payload.encode("utf-8"))
                except Exception as exc:  # keep serving after a bad request
                    conn.sendall(f"ERR {exc}\n".encode("utf-8"))
                    print(f"request failed: {exc}", file=sys.stderr)
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()
        try:
            os.unlink(sock_path)
        except OSError:
            pass
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="2M2 Qwen CU planner")
    ap.add_argument("--problem", default=None, help="math problem text")
    ap.add_argument("--candidate", default=None, help="candidate answer text")
    ap.add_argument("--family", default=None, help="hint: preferred family")
    ap.add_argument("--teacher-dir", default=TEACHER_DIR, help="Qwen weights directory")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--dtype", default="float32",
                    choices=["auto", "float32", "bfloat16", "float16"],
                    help="model dtype (float32 is faster on CPUs without BF16)")
    ap.add_argument("--ensemble", action="store_true",
                    help="use all 8 clones per family (VERIFYALL)")
    ap.add_argument("--dry-run", action="store_true",
                    help="skip Qwen; emit a heuristic plan (for testing)")
    ap.add_argument("--serve", action="store_true",
                    help="keep the model resident and serve plans on --socket")
    ap.add_argument("--socket", default="/tmp/2m2_qwen.sock",
                    help="Unix socket path for --serve")
    args = ap.parse_args()

    if not args.serve and not args.problem:
        ap.error("--problem is required unless --serve is used")

    model = tokenizer = None
    if not args.dry_run:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            print(f"ERROR: transformers not available: {exc}", file=sys.stderr)
            return 2

        if not os.path.isdir(args.teacher_dir):
            print(f"ERROR: teacher directory not found: {args.teacher_dir}",
                  file=sys.stderr)
            return 2

        print(f"Loading Qwen CU from {args.teacher_dir} ...", file=sys.stderr,
              flush=True)
        tokenizer = AutoTokenizer.from_pretrained(
            args.teacher_dir, trust_remote_code=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.teacher_dir, dtype=args.dtype, trust_remote_code=True,
        )
        model.eval()

    if args.serve:
        return serve(args.socket, model, tokenizer, args.max_new_tokens,
                     args.dry_run)

    plan = generate_plan(model, tokenizer, args.problem, args.candidate,
                         args.family, args.ensemble, args.max_new_tokens,
                         args.dry_run)
    print(plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

