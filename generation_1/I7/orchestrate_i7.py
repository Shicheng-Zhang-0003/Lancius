#!/usr/bin/env python3
"""
I7 Training & Evaluation Orchestrator

Runs all 8 family trainers (algebra, calculus, linear_algebra, number_theory,
probability, combinatorics, geometry, logic) sequentially by default (one
trainer at a time, 2 OpenMP threads each), waits for completion, then runs
head-to-head evaluation against the I3 ALU pool using multi-expert dispatch.

Architecture: 65 -> 4096 -> 2560 -> 5 (10,771,461 params) — matching I1/I2/I3
width, trained on the I7 expanded algorithm set (210+ algorithms across 8
families) with the I7 sparse semantic feature schema.

Usage:
    python3 generation_1/I7/orchestrate_i7.py [--cores N] [--epochs N] [--lr L]
                                               [--parallel] [--skip-eval]
                                               [--early-stop-patience N]
                                               [--early-stop-min-delta D]
                                               
Defaults: 2 cores each, 80 epochs, lr 0.002, wide 4096x2560 trunk,
early stopping disabled.

The trainer binary is build/bin/train_i6 (shared with I6); I7 selects the wide
architecture via positional args: train_i6 <dir> 4096 2560 80 256 ...
"""

import os, sys, subprocess, time, argparse, signal, json

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
            "probability", "combinatorics", "geometry", "logic"]

# I7 architecture: 65 -> 4096 -> 2560 -> 5
ARCH = "4096 2560 80 256"   # H1 H2 EPOCHS BATCH
SEED = 20261127
LR = 0.002
MUSD = os.path.join(HERE, "corpus", "mu_sd.txt")

MODELS_DIR = os.path.join(HERE, "models_verified")
RESULTS_DIR = os.path.join(HERE, "results_verified")
CORPUS_DIR = os.path.join(HERE, "corpus")

TRAINER = os.path.join(REPO, "build", "bin", "train_i6")


def find_process(name):
    out = subprocess.run(["pgrep", "-f", name], capture_output=True, text=True)
    if out.returncode != 0:
        return []
    return [int(p) for p in out.stdout.strip().split() if p]


def is_running(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def train_family(family, cores):
    """Launch one trainer subprocess. Returns (Popen, log_file)."""
    corpus_dir = os.path.join(CORPUS_DIR, family)
    model_out = os.path.join(MODELS_DIR, f"alu_{family}.lancius")
    save_dir = os.path.join(MODELS_DIR, family)
    log_path = os.path.join(MODELS_DIR, family, "train.log")

    os.makedirs(save_dir, exist_ok=True)

    cmd = [
        "env", f"OMP_NUM_THREADS={cores}",
        TRAINER,
        corpus_dir,
        *ARCH.split(),
        "--seed", str(SEED),
        "--lr", str(LR),
        "--mu-sd", MUSD,
        "--overall-repeat", "2",
        "--pos-repeat", "1",
        "--hard-negative-frac", "0",
        "--hard-negative-start", "2",
        "--early-stop-patience", str(args.early_stop_patience),
        "--early-stop-min-delta", str(args.early_stop_min_delta),
        "--lancius-rows", "128",
        "--export-lancius", model_out,
        "--verify-lancius",
        "--strict-targets",
        "--save-dir", save_dir,
    ]

    print(f"[orchestrator] Starting {family} trainer ...", flush=True)
    log_f = open(log_path, "w")
    p = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, cwd=REPO)
    return p, log_f


def wait_for_all(procs, poll_interval=30):
    procs = list(procs)
    failures = []
    while procs:
        done = []
        for p, log_f in procs:
            ret = p.poll()
            if ret is not None:
                done.append((p, log_f, ret))
        for p, log_f, ret in done:
            procs.remove((p, log_f))
            log_f.close()
            status = "SUCCESS" if ret == 0 else f"FAILED (exit {ret})"
            print(f"[orchestrator] {p.pid} {status}", flush=True)
            if ret != 0:
                failures.append(p.pid)
        if procs:
            print(f"[orchestrator] {len(procs)} trainer(s) still running... "
                  f"next check in {poll_interval}s", flush=True)
            time.sleep(poll_interval)
    return failures


def main():
    ap = argparse.ArgumentParser(description="Orchestrate I7 family training")
    ap.add_argument("--cores", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=7.8125e-6,
                    help="Mean-CE LR (batch-invariant; == historical 0.002 at batch 256)")
    ap.add_argument("--parallel", action="store_true",
                    help="run all 8 family trainers at once")
    ap.add_argument("--skip-eval", action="store_true",
                    help="train only, skip evaluation")
    ap.add_argument("--early-stop-patience", type=int, default=0,
                    help="early stopping patience in epochs (0 = disabled)")
    ap.add_argument("--early-stop-min-delta", type=float, default=1e-7,
                    help="minimum improvement to reset early stopping counter")
    args = ap.parse_args()

    global ARCH, SEED, LR
    ARCH = f"4096 2560 {args.epochs} 256"
    SEED = 20261127
    LR = args.lr

    # Verify trainer exists
    if not os.path.exists(TRAINER):
        raise SystemExit(f"trainer not found: {TRAINER} (run: make train_i6)")

    # Verify corpus exists
    if not os.path.isdir(CORPUS_DIR):
        raise SystemExit(f"corpus dir not found: {CORPUS_DIR}. "
                         f"Run gen_data_i7.py first.")

    for fam in FAMILIES:
        fam_dir = os.path.join(CORPUS_DIR, fam)
        if not os.path.isdir(fam_dir):
            raise SystemExit(f"family corpus missing: {fam_dir}")

    procs = []
    for fam in FAMILIES:
        p, log_f = train_family(fam, args.cores)
        procs.append((p, log_f))
        if not args.parallel:
            ret = p.wait()
            log_f.close()
            status = "SUCCESS" if ret == 0 else f"FAILED (exit {ret})"
            print(f"[orchestrator] {fam} trainer {status}", flush=True)
            if ret != 0:
                print(f"[orchestrator] stopping on {fam} failure", flush=True)
                return 1

    if args.parallel:
        failures = wait_for_all(procs)
        if failures:
            print(f"[orchestrator] {len(failures)} trainer(s) failed",
                  flush=True)
            return 1

    print("[orchestrator] all 8 family trainers complete", flush=True)

    if args.skip_eval:
        print("[orchestrator] --skip-eval: training only", flush=True)
        return 0

    # ---- Evaluation ----
    print("[orchestrator] starting I7 evaluation ...", flush=True)
    eval_cmd = [
        "python3", os.path.join(HERE, "evaluate_i7.py"),
        "--models-dir", MODELS_DIR,
        "--corpus-dir", CORPUS_DIR,
        "--outdir", RESULTS_DIR,
        "--strict-targets",
    ]
    ret = subprocess.run(eval_cmd, cwd=REPO)
    return ret.returncode


if __name__ == "__main__":
    sys.exit(main())
