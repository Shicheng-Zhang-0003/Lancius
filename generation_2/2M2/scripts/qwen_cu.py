#!/usr/bin/env python3
"""
2M2 Qwen Control Unit — one-shot planner.

Qwen2.5-3B acts as the CPU's Control Unit: given a math problem (and an
optional candidate answer), it chooses which Lancius ALU families to try,
in order, and emits a 2M2 assembly program implementing that strategy.

The C CPU then executes the emitted program at full speed: the deterministic
micro-coded fetch/decode/execute loop drives the 64 Lancius ALUs. This keeps
Qwen out of the per-instruction path, where a 3B CPU model would be far too
slow, while still letting Qwen make the control decisions.

Output (stdout): assembly text, one instruction per line.
Diagnostics go to stderr so the C side can capture only the program.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Optional

HERE = os.path.dirname(os.path.abspath(__file__))
GEN2 = os.path.dirname(HERE)
TEACHER_DIR = os.path.join(os.path.dirname(GEN2), "2M1", "teacher")

FAMILIES = [
    "algebra", "calculus", "combinatorics", "geometry",
    "linear_algebra", "logic", "number_theory", "probability",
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


def main() -> int:
    ap = argparse.ArgumentParser(description="2M2 Qwen CU planner")
    ap.add_argument("--problem", required=True, help="math problem text")
    ap.add_argument("--candidate", default=None, help="candidate answer text")
    ap.add_argument("--family", default=None, help="hint: preferred family")
    ap.add_argument("--teacher-dir", default=TEACHER_DIR, help="Qwen weights directory")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--ensemble", action="store_true",
                    help="use all 8 clones per family (VERIFYALL)")
    ap.add_argument("--dry-run", action="store_true",
                    help="skip Qwen; emit a heuristic plan (for testing)")
    args = ap.parse_args()

    if args.dry_run:
        fams = [args.family] if args.family in FAMILIES else []
        if not fams:
            fams = ["algebra", "calculus", "number_theory"]
        print(build_plan(fams, ensemble=args.ensemble))
        return 0

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        print(f"ERROR: transformers not available: {exc}", file=sys.stderr)
        return 2

    if not os.path.isdir(args.teacher_dir):
        print(f"ERROR: teacher directory not found: {args.teacher_dir}", file=sys.stderr)
        return 2

    print(f"Loading Qwen CU from {args.teacher_dir} ...", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(args.teacher_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.teacher_dir, torch_dtype="auto", trust_remote_code=True,
    )
    model.eval()

    user_parts = [f"Problem: {args.problem}"]
    if args.candidate:
        user_parts.append(f"Candidate answer: {args.candidate}")
    if args.family in FAMILIES:
        user_parts.append(f"The problem is probably {args.family}.")
    user_msg = "\n".join(user_parts)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    inputs = tokenizer([prompt], return_tensors="pt")
    out = model.generate(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    generated = tokenizer.decode(
        out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True,
    )
    print(f"Qwen raw: {generated.strip()!r}", file=sys.stderr)

    fams = parse_families(generated)
    if not fams:
        fams = [args.family] if args.family in FAMILIES else ["algebra"]
        print(f"Falling back to families={fams}", file=sys.stderr)

    print(build_plan(fams, ensemble=args.ensemble))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
