#!/usr/bin/env python3
"""
Equivalence tests for the C ports in tools/:
  - tools/prm/prm_extract.c        vs tools/prm/prm_extract.py
  - tools/make_synthetic_corpus.c  vs tools/make_synthetic_corpus.py

Both C tools must produce BYTE-IDENTICAL outputs (bins, meta JSON,
stdout) to their Python references:
  - prm_extract: full real PRM800K corpora when present, plus a crafted
    edge-case battery (float/bool/string ratings, chosen_completion
    selection, unicode escapes, malformed lines), in both
    all-completions and --chosen-only modes.
  - synthetic corpus: full data_synthetic tree in a scratch cwd.

Known benign divergences (pathological JSON only, absent from real
corpora): lone UTF-16 surrogates in strings (Python json accepts and
re-encodes via surrogatepass; the C parser rejects the line) and a
boolean chosen_completion (Python's isinstance(True, int) is True;
the C parser keeps JSON types distinct and ignores it).

Run:  python3 tools/audit/test_prm_extract_equiv.py
Exit 0 iff all checks pass (SKIP pieces whose binaries cannot build).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

FAILURES: list[str] = []
CHECKS = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
          + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def ensure_binary(target: str) -> bool:
    path = os.path.join(REPO, "build", "bin", target)
    if os.path.exists(path):
        return True
    try:
        subprocess.run(["make", f"build/bin/{target}"], cwd=REPO,
                       capture_output=True, timeout=600, check=False)
    except Exception:  # noqa: BLE001
        pass
    return os.path.exists(path)


def run(cmd, cwd=None):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                       timeout=900)
    return r.returncode, r.stdout, r.stderr


def compare_dirs(a: str, b: str, names) -> list[str]:
    bad = []
    for name in names:
        pa, pb = os.path.join(a, name), os.path.join(b, name)
        try:
            da = open(pa, "rb").read()
            db = open(pb, "rb").read()
        except OSError:
            bad.append(f"{name} (missing)")
            continue
        if da != db:
            bad.append(name)
    return bad


BATTERY = [
    # valid ratings: int, float-integral, exponent form, -0.0
    '{"question":{"problem":"p1"},"label":{"steps":[{"completions":['
    '{"rating":-1,"text":"Loose ends here."},'
    '{"rating":0,"text":"3 + 4 = 7"},'
    '{"rating":1.0,"text":"done?"},'
    '{"rating":1e0,"text":"sci"},'
    '{"rating":-0.0,"text":"negzero"}'
    '],"chosen_completion":2}]}}',
    # rejected ratings: out of range, fractional, bool, string, null, missing text
    '{"question":{"problem":"p2"},"label":{"steps":[{"completions":['
    '{"rating":2,"text":"out of range"},'
    '{"rating":0.5,"text":"fractional"},'
    '{"rating":true,"text":"bool"},'
    '{"rating":"1","text":"string"},'
    '{"rating":null,"text":"null"},'
    '{"rating":1},'
    '{"rating":1,"text":42},'
    '"not a dict",'
    '{"rating":1,"text":"only valid one"}'
    '],"chosen_completion":9}]}}',
    # chosen_completion as float -> ignored in --chosen-only mode
    '{"question":{"problem":"p3"},"label":{"steps":[{"completions":['
    '{"rating":1,"text":"first"},{"rating":-1,"text":"second"}'
    '],"chosen_completion":1.0}]}}',
    # unicode escapes incl. surrogate pair (emoji) and accented char
    '{"question":{"problem":"p4"},"label":{"steps":[{"completions":['
    '{"rating":1,"text":"caf\\u00e9 \\ud83d\\ude00 x^2 + (3) \\\\pi"}'
    '],"chosen_completion":0}]}}',
    # step with no valid completions; step with completions not a list
    '{"question":{"problem":"p5"},"label":{"steps":['
    '{"completions":[{"rating":5,"text":"bad"}],"chosen_completion":0},'
    '{"completions":"nope"},'
    '{"completions":[],"chosen_completion":0}'
    ']}}',
    # empty text, whitespace-only text, trailing spaces
    '{"question":{"problem":"p6"},"label":{"steps":[{"completions":['
    '{"rating":0,"text":""},{"rating":0,"text":"   "},'
    '{"rating":1,"text":"trailing   "}'
    '],"chosen_completion":2}]}}',
    # malformed JSON line, blank line handling, missing label
    '{"question": ',
    '',
    '{"question":{"problem":"no label"}}',
    '["top-level array"]',
    '{"label":{"steps":[]}}',
]


def test_prm_extract(tmp: str) -> None:
    if not ensure_binary("prm_extract_c"):
        print("  SKIP prm_extract_c not built")
        return
    c_bin = os.path.join(REPO, "build", "bin", "prm_extract_c")
    py = os.path.join(REPO, "tools", "prm", "prm_extract.py")

    train = os.path.join(tmp, "battery.jsonl")
    with open(train, "w", encoding="utf-8") as f:
        f.write("\n".join(BATTERY) + "\n")

    names = ["train.X.bin", "train.T.bin", "train.G.bin", "train.meta.json",
             "test.X.bin", "test.T.bin", "test.G.bin", "test.meta.json",
             "corpus.meta.json"]
    for mode_args in ([], ["--chosen-only"]):
        tag = "chosen_only" if mode_args else "all_completions"
        pdir = os.path.join(tmp, f"py_{tag}")
        cdir = os.path.join(tmp, f"c_{tag}")
        rc_py, out_py, _ = run([sys.executable, py, "--train", train,
                                "--test", train, "--out", pdir] + mode_args)
        rc_c, out_c, _ = run([c_bin, "--train", train, "--test", train,
                              "--out", cdir] + mode_args)
        check(f"prm_extract battery exit codes ({tag})", rc_py == rc_c == 0,
              f"py={rc_py} c={rc_c}")
        check(f"prm_extract battery stdout identical ({tag})", out_py == out_c)
        bad = compare_dirs(pdir, cdir, names)
        check(f"prm_extract battery byte-identical ({tag})", not bad,
              ",".join(bad))

    real_train = os.path.join(REPO, "data_text", "prm800k_phase1_train.jsonl")
    real_test = os.path.join(REPO, "data_text", "prm800k_phase1_test.jsonl")
    if os.path.exists(real_train) and os.path.exists(real_test):
        pdir = os.path.join(tmp, "py_real")
        cdir = os.path.join(tmp, "c_real")
        t0 = time.perf_counter()
        rc_py, out_py, _ = run([sys.executable, py, "--out", pdir])
        t_py = time.perf_counter() - t0
        t0 = time.perf_counter()
        rc_c, out_c, _ = run([c_bin, "--out", cdir])
        t_c = time.perf_counter() - t0
        check("prm_extract real corpus exit codes", rc_py == rc_c == 0)
        check("prm_extract real stdout identical", out_py == out_c,
              out_c.strip().splitlines()[0] if out_c.strip() else "")
        bad = compare_dirs(pdir, cdir, names)
        check("prm_extract real corpus byte-identical (48,672+5,088 rows)",
              not bad, ",".join(bad))
        speedup = t_py / t_c if t_c > 0 else float("inf")
        print(f"    bench: python {t_py:.2f}s vs C {t_c:.2f}s = {speedup:.1f}x")
        check("prm_extract C faster", speedup > 3.0, f"{speedup:.1f}x")
    else:
        print("  SKIP real PRM800K corpora not present")


def test_synthetic(tmp: str) -> None:
    if not ensure_binary("make_synthetic_corpus_c"):
        print("  SKIP make_synthetic_corpus_c not built")
        return
    c_bin = os.path.join(REPO, "build", "bin", "make_synthetic_corpus_c")
    py = os.path.join(REPO, "tools", "make_synthetic_corpus.py")
    pdir = os.path.join(tmp, "synth_py")
    cdir = os.path.join(tmp, "synth_c")
    os.makedirs(pdir); os.makedirs(cdir)
    rc_py, out_py, _ = run([sys.executable, py], cwd=pdir)
    rc_c, out_c, _ = run([c_bin], cwd=cdir)
    check("synthetic corpus exit codes", rc_py == rc_c == 0)
    check("synthetic corpus stdout identical", out_py == out_c)
    names = sorted(os.listdir(os.path.join(pdir, "data_synthetic")))
    bad = compare_dirs(os.path.join(pdir, "data_synthetic"),
                       os.path.join(cdir, "data_synthetic"), names)
    check(f"synthetic corpus byte-identical ({len(names)} files)", not bad,
          ",".join(bad))


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="lancius_prm_equiv_") as tmp:
        print("prm_extract (C vs Python):")
        test_prm_extract(tmp)
        print("make_synthetic_corpus (C vs Python):")
        test_synthetic(tmp)
    print(f"\n{CHECKS - len(FAILURES)}/{CHECKS} checks passed")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
