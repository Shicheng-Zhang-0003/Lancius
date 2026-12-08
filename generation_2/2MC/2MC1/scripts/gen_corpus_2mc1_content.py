#!/usr/bin/env python3
"""2MC1 content corpus generator v1: augmented rows with real content.

Regenerates I7-style instances (same algos/build_regime/emit semantics
as generation_1/I7/gen_data_i7.py) but, where the sparse schema throws
problem parameters and candidate content away, fills the spare coords
of the 65-dim row with content (2MC augmented-row v1 layout):

  coords  0-11  problem params   flattened true params (sorted keys)
  coords 12-23  candidate claim  flattened rep[] candidate step values
  coords 24-41  canonical steps  true step values from algo._steps
  coords 42-49  step residuals   max-component |rep[i]-steps[i]| in
                                  slog space for i<8 (0 iff exact)
  coords 62-64  aux              n_steps, row code (0=overall else
                                  step+1), n_present claimed steps
  coords 51/52/54/56  row-local candidate evals (the sparse schema
                leaves these four coords zero):
                51 final-step residual   rep[-1] vs steps[-1]
                52 this row's step residual (overall rows: final)
                54 max step residual over all present steps
                56 present fraction      n_present / n_steps
  All content values are signed-log1p scaled (monotonic; raw values
  reach ~1e62 on some algorithms); residuals are computed in slog
  space, so a residual of exactly 0 iff the raw values are equal.
  Per-step residuals are magnitudes and row-local coords exist
  because an MLP cannot select rep[n_steps-1] out of a packed block
  by reading n_steps — without 51/52/54 every decision depending on
  the final step (label-1 final-exactness above all) is unlearnable.
  reserved      50 struct-ok, 53 final-exact, 55 undecidable,
                57 any-wrong, 58 family-id, 59 overall, 60 is-final,
                61 local-exact — identical sparse semantics.

Parity invariant: the sparse part is produced by the exact
verifier5.row_features_i6 path and every row is validated with
i6_label_from_features before being kept, so zeroing the content
block reproduces sparse I7 rows/labels bit-exactly.

Splits are algorithm-held-out (20% of algorithms -> test) and, within
train algorithms, instance-group-wise (15% of instances -> val).

Writes corpus_content/ ({train,val,test}.{X,L,S,A}.bin + corpus.hdr
+ meta.json) and corpus_content_masked/ (same, with coords 53/57/61
zeroed — the classifier training corpus: the answer predicates are
hidden, the content blocks are not).

Usage: python3 generation_2/2MC/2MC1/scripts/gen_corpus_2mc1_content.py
       [--n-per-level 2500] [--seed 20261207]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import struct as binstruct
import sys
import time
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.join(REPO, "generation_1", "I7"))
sys.path.insert(0, os.path.join(REPO, "tools", "prm"))
for _d in ("I1", "I3"):
    sys.path.insert(0, os.path.join(REPO, "generation_1", _d))
for _m in ("algos.py", "algos_gen1_ext.py", "algos_gen1_big.py",
           "algos_i3.py", "algos_i7.py"):
    sys.path.insert(0, os.path.join(REPO, "generation_1", "I3")
                    if _m == "algos_i3.py" else
                    os.path.join(REPO, "tools", "prm"))

import gen_data_i7 as G  # noqa: E402
import verifier5 as V  # noqa: E402

DST_BASE = os.path.join(HERE, "..")
MASK = (53, 57, 61)
CONTENT_COORDS = (list(range(0, 50)) + [51, 52, 54, 56, 62, 63, 64])


def slog(v) -> float:
    """Signed log1p scale: raw step/param values reach ~1e62 on some
    algorithms (factorials, powers), which destroys z-score training.
    sign(v)*log1p(|v|) is monotonic (equality and order preserved, so
    rep==steps comparisons survive) and bounded (~<150)."""
    import math
    try:
        f = float(v)
    except OverflowError:
        # enormous Fraction: approximate log magnitude from bit lengths
        a = abs(v)
        approx = (a.numerator.bit_length() - a.denominator.bit_length()) \
            * math.log(2.0)
        return math.copysign(approx, float(v) if not isinstance(v, Fraction)
                             else (1.0 if v > 0 else -1.0))
    if f == float("inf") or f == float("-inf"):
        return math.copysign(700.0, f)
    return math.copysign(math.log1p(abs(f)), f)


def scalar_values(v):
    """Flatten one value into slog-scaled scalars; missing -> []."""
    out = []
    if v is None:
        return out
    if isinstance(v, (Fraction, int, float)):
        out.append(slog(v))
    elif isinstance(v, (list, tuple)):
        for x in v:
            out.extend(scalar_values(x))
    elif isinstance(v, dict):
        for k in sorted(v.keys(), key=str):
            out.extend(scalar_values(v[k]))
    else:
        try:
            out.append(slog(float(v)))
        except (TypeError, ValueError, OverflowError):
            pass
    return out


def flatten(v, out):
    out.extend(scalar_values(v))


def flatten_claimed(vals, out):
    """Flatten rep[] preserving step alignment: a missing claim (None)
    contributes a 0 placeholder so later steps do not shift."""
    for v in vals:
        if v is None:
            out.append(0.0)
        else:
            out.extend(scalar_values(v))


def step_residual(rep_i, step_value):
    """max-component |claimed - canonical| in slog space; 0 iff equal."""
    rc = scalar_values(rep_i)
    sc = scalar_values(step_value)
    if len(rc) != len(sc):
        return 1e6  # shape mismatch is never exact; cannot occur today
    if not rc:
        return 0.0
    return max(abs(a - b) for a, b in zip(rc, sc))


def content_row(sparse, params_flat, rep_flat, steps_flat, resid,
                resid_final, resid_local, resid_max, present_frac,
                n_steps, n_present, row_code):
    row = list(sparse)
    for i, v in enumerate(params_flat[:12]):
        row[i] = v
    for i, v in enumerate(rep_flat[:12]):
        row[12 + i] = v
    for i, v in enumerate(steps_flat[:18]):
        row[24 + i] = v
    for i in range(8):
        row[42 + i] = resid[i]
    row[51] = resid_final
    row[52] = resid_local
    row[54] = resid_max
    row[56] = present_frac
    row[62] = float(n_steps)
    row[63] = float(row_code)
    row[64] = float(n_present)
    return row


def emit_instance(algo, params, steps, rng, level, acc):
    """Validate then append overall+step augmented rows. Returns rows
    appended (0 if unrealized — caller counts a skip)."""
    rep, struct, kind = V.make_candidate(algo, params, steps, rng, level)
    chk = V.check(algo, params, steps, rep, struct)
    if not V.level_realized(algo, params, steps, rep, struct, level):
        raise ValueError("unrealized level")
    ai = G.ALL.index(algo)
    fam_id = G.I7_FAM_ID.get(algo.family, 0)
    li = int(round((level + 1) * 2))

    params_flat = []
    flatten(params, params_flat)
    rep_flat = []
    flatten_claimed(rep, rep_flat)
    steps_flat = []
    for s in steps:
        val = s["value"] if isinstance(s, dict) else s
        steps_flat.extend(scalar_values(val))

    n_steps = len(steps)
    n_present = sum(1 for r in rep if r is not None)
    resid = [0.0] * 12          # padding stays neutral
    for i in range(min(len(rep), n_steps, 12)):
        if rep[i] is None:
            resid[i] = 1.0      # missing claim: never exact
        else:
            val = steps[i]["value"] if isinstance(steps[i], dict) else steps[i]
            resid[i] = step_residual(rep[i], val)
    final_idx = n_steps - 1
    final_missing = final_idx >= len(rep) or rep[final_idx] is None
    resid_final = 1.0 if final_missing else resid[final_idx]
    resid_max = max((resid[i] for i in range(min(len(rep), n_steps, 12))
                     if rep[i] is not None), default=0.0)
    present_frac = (float(n_present) / n_steps) if n_steps else 0.0

    # Audit: residual zero-ness must reproduce the checker predicates.
    for i in range(min(len(rep), n_steps)):
        if i < 12:
            assert (resid[i] == 0.0) == bool(chk["per_step"][i]["exact"]), \
                (algo.name, "step", i)
    assert (resid_final == 0.0) == bool(chk["final_exact"]), (algo.name, "final")
    assert (resid_max == 0.0) == (chk["n_wrong"] == 0), (algo.name, "max")

    def make_row(sparse, code):
        # 61 is trivially 1 on overall rows (schema); row-local residual
        # only carries meaning for per-step rows.
        resid_local = 0.0 if code == 0 else resid[code - 1]
        return content_row(sparse, params_flat, rep_flat, steps_flat, resid,
                           resid_final, resid_local, resid_max, present_frac,
                           n_steps, n_present, code)

    rows = []
    overall = V.row_features_i6(algo, chk, -1)
    overall[58] = float(fam_id)
    if V.i6_label_from_features(overall) != li:
        raise ValueError("overall target not recoverable")
    rows.append((make_row(overall, 0), li, 0, ai))
    for i in range(len(steps)):
        srow = V.row_features_i6(algo, chk, i)
        srow[58] = float(fam_id)
        lab = V.step_label(level, kind, chk, i)
        if V.i6_label_from_features(srow) != lab:
            raise ValueError("step target not recoverable")
        rows.append((make_row(srow, i + 1), lab, i + 1, ai))
    acc.extend(rows)
    return len(rows)


def generate(n_per_level: int, seed: int):
    rng = random.Random(seed)
    acc = []          # (row, label, S, A)
    inst_algo = []    # algo index per instance, in emit order
    inst_rows = []    # list of (start, end) row spans per instance
    n_skip = 0

    def try_emit(algo, level):
        nonlocal n_skip
        try:
            params, steps, _used = G.build_regime(
                algo, rng.choice(G.REGIMES), rng)
            start = len(acc)
            emit_instance(algo, params, steps, rng, level, acc)
            inst_algo.append(G.ALL.index(algo))
            inst_rows.append((start, len(acc)))
        except Exception:
            n_skip += 1

    long_algos = [next(a for a in G.ALL if a.name == nm)
                  for nm in sorted(G.LONG)]
    for level in V.LEVELS:
        for algo in long_algos:
            try_emit(algo, level)
        for _ in range(n_per_level):
            for _try in range(8):
                algo = rng.choice(G.ALL)
                if rng.random() < 0.30:
                    algo = rng.choice(long_algos)
                before = len(inst_algo)
                try_emit(algo, level)
                if len(inst_algo) > before:
                    break
    return acc, inst_algo, inst_rows, n_skip


def split_rows(acc, inst_algo, inst_rows, seed):
    rng = random.Random(seed + 999)
    algo_ids = list(range(len(G.ALL)))
    rng.shuffle(algo_ids)
    test_algos = set(algo_ids[:max(1, len(algo_ids) // 5)])
    train_insts = [i for i, a in enumerate(inst_algo) if a not in test_algos]
    test_insts = [i for i, a in enumerate(inst_algo) if a in test_algos]
    rng.shuffle(train_insts)
    n_val = max(1, int(0.15 * len(train_insts)))
    val_insts = set(train_insts[:n_val])
    splits = {"train": [], "val": [], "test": []}
    for gi, (lo, hi) in enumerate(inst_rows):
        if inst_algo[gi] in test_algos:
            name = "test"
        elif gi in val_insts:
            name = "val"
        else:
            name = "train"
        splits[name].extend(range(lo, hi))
    return splits, sorted(test_algos)


def write_split(outdir, name, acc, ids, mask=False):
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"{name}.X.bin"), "wb") as fx, \
            open(os.path.join(outdir, f"{name}.L.bin"), "wb") as fl, \
            open(os.path.join(outdir, f"{name}.S.bin"), "wb") as fs, \
            open(os.path.join(outdir, f"{name}.A.bin"), "wb") as fa:
        for i in ids:
            row, lab, s, a = acc[i]
            if mask:
                row = list(row)
                for c in MASK:
                    row[c] = 0.0
            fx.write(binstruct.pack("<65d", *row))
            fl.write(binstruct.pack("<i", lab))
            fs.write(binstruct.pack("<i", s))
            fa.write(binstruct.pack("<i", a))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-per-level", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args()
    t0 = time.time()
    acc, inst_algo, inst_rows, n_skip = generate(args.n_per_level, args.seed)
    splits, test_algos = split_rows(acc, inst_algo, inst_rows, args.seed)
    counts = {k: len(v) for k, v in splits.items()}

    # parity audit: zeroing content must reproduce sparse labels
    bad = 0
    for row, lab, _s, _a in acc:
        z = list(row)
        for c in CONTENT_COORDS:
            z[c] = 0.0
        if V.i6_label_from_features(z) != lab:
            bad += 1
    assert bad == 0, f"parity audit failed on {bad} rows"

    out_aug = os.path.join(DST_BASE, "corpus_content")
    out_mask = os.path.join(DST_BASE, "corpus_content_masked")
    for outdir, mask in ((out_aug, False), (out_mask, True)):
        for name in ("train", "val", "test"):
            write_split(outdir, name, acc, splits[name], mask=mask)
        with open(os.path.join(outdir, "corpus.hdr"), "w") as fh:
            fh.write("FEAT 65\nNCLASS 5\n")
            fh.write(f"NTRAIN {counts['train']}\nNVAL {counts['val']}\n"
                     f"NTEST {counts['test']}\n")
    meta = {
        "seed": args.seed, "n_per_level": args.n_per_level,
        "n_rows": len(acc), "n_instances": len(inst_algo),
        "n_skipped": n_skip, "counts": counts,
        "test_algos": [G.ALL[i].name for i in test_algos],
        "algo_names": [a.name for a in G.ALL],
        "algo_families": [a.family for a in G.ALL],
        "layout": ("0-11 params, 12-23 rep claim, 24-41 canonical steps, "
                   "42-49 per-step residual magnitude[0:8], "
                   "51 final-step residual, 52 row-local step residual, "
                   "54 max residual, 56 present fraction, 62 n_steps, "
                   "63 row_code, 64 n_present; reserved sparse coords "
                   "50/53/55/57/58/59/60/61 unchanged"),
        "parity_audit": "zero-content rows reproduce sparse labels on all rows",
        "elapsed_s": time.time() - t0,
    }
    for outdir in (out_aug, out_mask):
        with open(os.path.join(outdir, "meta.json"), "w") as fh:
            json.dump(meta, fh, indent=2)
    print(f"rows={len(acc)} instances={len(inst_algo)} skipped={n_skip}")
    print(f"counts={counts} test_algos={len(test_algos)}/{len(G.ALL)}")
    print(f"elapsed={time.time() - t0:.1f}s -> {out_aug} (+ masked variant)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
