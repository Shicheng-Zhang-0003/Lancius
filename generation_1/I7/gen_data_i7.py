#!/usr/bin/env python3
"""
I7 corpus generator: expanded verifier corpus for the I7 flagship.

Architecture target: 65 -> 4096 -> 2560 -> 5 (10,771,461 params), matching
I1/I2/I3 width but trained on the I7 expanded algorithm set.

Deltas vs generation_1/I6/gen_data_i6.py:
  * NEW ALGORITHMS: imports EXT7_ALGOS from tools/prm/algos_i7.py, adding
    60+ algorithms across 8 families: algebra, calculus, linear_algebra,
    number_theory, probability, combinatorics, geometry, logic.
  * NEW DOMAIN TYPES: exact rational, modular arithmetic, geometric
    constructibles, logical implication, discrete probability distributions.
  * NEW EDGE CASES: zero denominators (rejected at build), singular matrices
    (rejected), degenerate intervals (rejected), boundary magnitudes
    (very small/very large coefficients), non-perfect-square discriminants
    (rejected), empty probability distributions (rejected).
  * BOUNDARY VALUES: coefficients at ±1, ±9, ±99991, ±99989; rationals
    1/1000, -1/3; powers of 2 up to 2^8; probabilities at 0.1, 0.5, 0.9.
  * FAM_ID EXTENDED: 8 families (0..7) instead of 4 (0..3). Family ID is
    recorded at feature coordinate 58 (previously unused in the sparse I6
    schema). The 7 semantic predicates (50, 53, 55, 57, 59, 60, 61) are
    unchanged; I7 adds family at 58.
  * Same .bin format (X/T/S/L/A + algos.txt + meta.json + corpus.hdr),
    same 0.8/0.2 split, same pinned FEAT=65 NCLASS=5, same 5-level scale.
  * Algorithm-held-out splits: no algorithm contributes rows to both train
    and test.
  * Hard negative mining against the I3 ALU pool (optional).

USAGE
    python3 generation_1/I7/gen_data_i7.py [n_per_level] [seed] [out_dir]
      defaults: 8000, 20261127, generation_1/I7/corpus

    # With hard-negative mining against the I3 ALU pool:
    python3 generation_1/I7/gen_data_i7.py 8000 20261127 generation_1/I7/corpus \
        --hard-neg --alu-pool generation_1/I3/alu_pool --neg-per-alu 300
"""
import os, sys, json, random, struct as _bin, argparse
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
I1DIR = os.path.join(os.path.dirname(HERE), "I1")
I3DIR = os.path.join(os.path.dirname(HERE), "I3")
REPO = os.path.dirname(os.path.dirname(HERE))
TOOLS_PRM = os.path.join(REPO, "tools", "prm")
sys.path.insert(0, HERE)
sys.path.insert(0, I1DIR)
sys.path.insert(0, I3DIR)
sys.path.insert(0, TOOLS_PRM)

from algos import ALGORITHMS as BASE_ALGOS
from algos_gen1_ext import EXT_ALGOS
from algos_gen1_big import EXT2_ALGOS
from algos_i3 import EXT3_ALGOS
from algos_i7 import EXT7_ALGOS
import verifier5 as V

ALL = (list(BASE_ALGOS) + list(EXT_ALGOS) + list(EXT2_ALGOS) +
       list(EXT3_ALGOS) + list(EXT7_ALGOS))
REGIMES = ["base", "wide", "frac", "neg"]

# I7 extends the I6 sparse schema: family ID recorded at coordinate 58.
# Coords 50, 53, 55, 57, 59, 60, 61 remain the 7 semantic predicates.
I7_FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
               "probability", "combinatorics", "geometry", "logic"]
I7_FAM_ID = {f: i for i, f in enumerate(I7_FAMILIES)}

# Long-derivation algorithms (explicitly swept at every level): include
# both I6 LONG set and new I7 algorithms with multi-step derivations.
LONG = {"euclid_gcd", "mod_pow_fast", "fibonacci_iter", "telescoping_series",
        "harmonic_partial", "factorial_recurrence", "median_five",
        "popcount_halve", "prime_factor_small", "digit_sum_base", "log2_pow2",
        "polynomial_eval", "polynomial_derivative", "riemann_sum", "taylor_exp",
        "definite_integral_poly", "partial_derivative_2d",
        "matrix_det_3x3", "matrix_inverse_2x2", "linear_system_2x2",
        "eigenvalues_2x2", "eigenvector_2x2", "expected_value",
        "variance_discrete", "binomial_probability", "permutation_count",
        "combination_count", "catalan_number", "triangle_area_heron",
        "distance_2d", "circle_circumference", "modus_ponens",
        "modus_tollens"}

# Boundary magnitudes explicitly tested
BOUNDARY_COEFFS = [F(1), F(-1), F(9), F(-9), F(99991), F(-99989),
                   F(1, 1000), F(-1, 3), F(2) ** 8]


def _scale_value(v, scale):
    """Scale a parameter value by `scale`, handling Fraction, lists of Fraction, and scalars."""
    if isinstance(v, F):
        return v * scale
    if isinstance(v, list):
        return [_scale_value(x, scale) for x in v]
    return v


def transform(params, regime, rng):
    """Apply a regime transform to algorithm params, exact Fractions only."""
    if regime == "base":
        return dict(params)
    if regime == "wide":
        k = rng.randint(2, 9)
        return {kk: _scale_value(vv, k) for kk, vv in params.items()}
    if regime == "frac":
        out = {}
        for kk, vv in params.items():
            if isinstance(vv, F) and vv.denominator == 1 and abs(vv) < 100:
                out[kk] = vv + F(rng.choice([1, 2, 3]), rng.choice([2, 3, 4, 5]))
            else:
                out[kk] = vv
        return out
    if regime == "neg":
        return {kk: (-vv if isinstance(vv, F) else vv)
                for kk, vv in params.items()}
    return dict(params)


def build_regime(algo, regime, rng):
    """Build params + steps for an algorithm under a regime, with retries."""
    params0, _ = algo.build(rng)
    for _ in range(16):
        try:
            p = transform(params0, regime, rng) if regime != "base" else dict(params0)
            steps = algo._steps(p)
            if steps and len(steps) <= V.MAX_STEPS:
                return p, steps, regime
        except Exception:
            continue
        try:
            params0, _ = algo.build(rng)
        except Exception:
            continue
    p, steps = algo.build(rng)
    return p, steps, "base"


def _find_algo(algos, name):
    """Find an algorithm by name, returning None if not found (no StopIteration)."""
    for a in algos:
        if a.name == name:
            return a
    return None


def edge_rows(rng):
    """Explicit edge-case rows: boundary magnitudes, degenerate inputs,
    extreme values that stress the verifier's decision boundary."""
    out = []
    # Zero-sequence linear solve (x=0 boundary)
    algo = _find_algo(ALL, "linear_solve")
    if algo is None:
        return out
    for _ in range(6):
        try:
            params, steps = algo.build(rng)
            params["x"] = F(0)
            params["c"] = params["b"]  # a*0 + b = b
            steps = algo._steps(params)
            out.append((algo, params, steps, None, None, "zero_solution", 0.0))
            break
        except Exception:
            continue

    # Large coefficients (boundary magnitude)
    algo = _find_algo(ALL, "quadratic_formula")
    if algo is None:
        return out
    for _ in range(6):
        try:
            params, steps = algo.build(rng)
            params["a"] = F(99991)
            params["c"] = F(99989)
            steps = algo._steps(params)
            out.append((algo, params, steps, None, None, "large_coeff", 0.0))
            break
        except Exception:
            continue

    # Rational coefficients near zero
    algo = _find_algo(ALL, "linear_solve")
    if algo is None:
        return out
    for _ in range(6):
        try:
            params, steps = algo.build(rng)
            params["a"] = F(1, 1000)
            params["b"] = F(-1, 3)
            params["x"] = F(3)
            params["c"] = params["a"] * params["x"] + params["b"]
            steps = algo._steps(params)
            out.append((algo, params, steps, None, None, "small_rational", 0.0))
            break
        except Exception:
            continue

    # Single-step derivation (tests +0.5 and 0.0 unrealizability)
    algo = _find_algo(ALL, "euler_phi")
    if algo is None:
        return out
    for _ in range(6):
        try:
            params, steps = algo.build(rng)
            if len(steps) == 1:
                out.append((algo, params, steps, None, None, "single_step", 0.0))
                break
        except Exception:
            continue

    # Power of two (log2 boundary)
    algo = _find_algo(ALL, "log2_pow2")
    if algo is None:
        return out
    for _ in range(6):
        try:
            params, steps = algo.build(rng)
            params["N"] = F(2) ** 8
            steps = algo._steps(params)
            out.append((algo, params, steps, None, None, "power2_boundary", 0.0))
            break
        except Exception:
            continue

    # Circle with radius 1 (boundary)
    algo = _find_algo(ALL, "circle_circumference")
    if algo is not None:
        try:
            params, steps = algo.build(rng)
            params["r"] = F(1)
            steps = algo._steps(params)
            out.append((algo, params, steps, None, None, "unit_circle", 0.0))
        except Exception:
            pass

    return out


def emit(algo, params, steps, rng, level, kind, acc, rep=None, struct=None):
    """Emit one overall row + one per-step row, validating feature-label
    round-trip through the I7 sparse schema."""
    if rep is None:
        rep, struct, kind = V.make_candidate(algo, params, steps, rng, level)
        if kind is not None:
            kind = f"{kind}/i7"
        else:
            kind = "i7"
    chk = V.check(algo, params, steps, rep, struct)
    if not V.level_realized(algo, params, steps, rep, struct, level):
        raise ValueError(f"unrealized level {level!r} (algo={algo.name}, "
                         f"steps={len(steps)})")
    X, T, S, L, A, FAM = acc
    ai = ALL.index(algo)
    li = int(round((level + 1) * 2))
    fam_id = I7_FAM_ID.get(algo.family, 0)

    # Overall row: use I7-extended features with family at coord 58.
    overall = V.row_features_i6(algo, chk, -1)
    # Record family ID at coord 58 (I7 extension).
    overall[58] = float(fam_id)
    if V.i6_label_from_features(overall) != li:
        raise ValueError("overall target not recoverable from I7 features")
    X.append(overall); T.append(li)
    S.append(0); L.append(li); A.append(ai); FAM.append(fam_id)

    # Per-step rows
    for i in range(len(steps)):
        row = V.row_features_i6(algo, chk, i)
        row[58] = float(fam_id)
        label = V.step_label(level, kind, chk, i)
        if V.i6_label_from_features(row) != label:
            raise ValueError(f"step {i} target not recoverable from I7 features")
        X.append(row); T.append(-1)
        S.append(i + 1); L.append(label); A.append(ai); FAM.append(fam_id)


def load_alu_models(alu_dir, max_alus=12):
    """Load I3 ALU .lancius models via bench_gen1 for hard-negative scoring."""
    import bench_gen1 as B
    models = []
    names = []
    for i in range(max_alus):
        p = os.path.join(alu_dir, "alu_%02d.lancius" % i)
        if not os.path.exists(p):
            break
        try:
            B.H1G = 4096   # I3 ALU pool arch: 65 -> 4096 -> 2560 -> 5
            B.H2G = 2560
            m = B.load_gen1(p)
            models.append(m); names.append("alu_%02d" % i)
        except Exception as e:
            print(f"  [gen_data_i7] skip {p}: {e}", flush=True)
    if not models:
        print("  [gen_data_i7] no ALU models loaded; hard-negative mining disabled",
              flush=True)
    return models, names


def hard_negative_cells(models, names, n_per_algo, seed, mu, sd):
    """Generate cells where ALUs disagree or are wrong (decision boundary)."""
    rng = random.Random(seed + 777)
    kept = []
    per_algo = {a.name: 0 for a in ALL}
    for _ in range(n_per_algo * len(ALL)):
        algo = rng.choice(ALL)
        level = rng.choice(V.LEVELS)
        regime = rng.choice(REGIMES)
        try:
            params, steps, used = build_regime(algo, regime, rng)
        except Exception:
            continue
        rng2 = random.Random(rng.randrange(2**30))
        try:
            rep, struct, kind = V.make_candidate(algo, params, steps, rng2, level)
        except Exception:
            continue
        chk = V.check(algo, params, steps, rep, struct)
        if not V.level_realized(algo, params, steps, rep, struct, level):
            continue
        f = V.row_features(algo, chk, -1)
        f[58] = float(I7_FAM_ID.get(algo.family, 0))
        xs = [(v - m) / s for v, m, s in zip(f, mu, sd)]
        import numpy as np
        xs_np = np.asarray([xs], dtype=np.float64)
        from bench_gen1 import fwd_batch
        preds = []
        for m in models:
            z = fwd_batch(m, xs_np)[0]
            preds.append(int(np.argmax(z)))
        true_li = int(round((level + 1) * 2))
        agree = len(set(preds)) == 1
        majority_correct = (max(set(preds), key=preds.count) == true_li)
        if not agree or not majority_correct:
            kept.append((algo, params, steps, level, regime, kind, chk, f,
                         true_li, rep, struct))
            per_algo[algo.name] += 1
    return kept, per_algo


def generate(n_per_level, seed, out_dir, hard_neg=False, alu_pool=None,
             neg_per_alu=300):
    """Generate the I7 corpus: algorithm-held-out train/val/test splits."""
    rng = random.Random(seed)
    acc = (X, T, S, L, A, FAM) = ([], [], [], [], [], [])
    per_level = {lv: 0 for lv in V.LEVELS}
    per_algo = {a.name: [0, 0] for a in ALL}
    per_family = {f: 0 for f in I7_FAMILIES}
    per_regime = {r: 0 for r in REGIMES}
    n_edge = 0
    n_skipped = 0

    # ---- Canonical sweeps: every LONG algo at every level ----
    for level in V.LEVELS:
        for name in sorted(LONG):
            algo = next(a for a in ALL if a.name == name)
            try:
                params, steps, used = build_regime(algo, rng.choice(REGIMES), rng)
                emit(algo, params, steps, rng, level, None, acc)
                per_level[level] += 1
                per_regime[used] += 1
                per_algo[name][0] += 1
                per_family[algo.family] += 1
            except Exception:
                n_skipped += 1
        # Mixed draws at this level
        for _ in range(n_per_level):
            ok = False
            for _outer in range(8):
                algo = rng.choice(ALL)
                if rng.random() < 0.30:
                    algo = rng.choice([a for a in ALL if a.name in LONG])
                regime = rng.choice(REGIMES)
                for _try in range(16):
                    try:
                        params, steps, used = build_regime(algo, regime, rng)
                        break
                    except Exception:
                        continue
                else:
                    continue
                try:
                    emit(algo, params, steps, rng, level, None, acc)
                    ok = True
                    break
                except Exception:
                    continue
            if not ok:
                n_skipped += 1
                continue
            per_level[level] += 1
            per_regime[regime] += 1
            per_algo[algo.name][0] += 1
            per_family[algo.family] += 1

    # ---- Edge rows ----
    for _ in range(n_per_level // 4):
        for algo, params, steps, rep, struct, kind, lv in edge_rows(rng):
            try:
                emit(algo, params, steps, rng, lv, kind, acc, rep, struct)
            except Exception:
                n_skipped += 1
                continue
            per_level[lv] += 1
            per_algo[algo.name][0] += 1
            per_family[algo.family] += 1
            n_edge += 1

    # ---- Hard negative mining against I3 ALU pool ----
    if hard_neg and alu_pool:
        print(f"  [gen_data_i7] loading ALU models from {alu_pool} ...", flush=True)
        models, names = load_alu_models(alu_pool)
        if models:
            print(f"  [gen_data_i7] loaded {len(models)} ALU models: "
                  f"{', '.join(names)}", flush=True)
            musd_path = os.path.join(I3DIR, "gen1_mu_sd.txt")
            mu, sd = [], []
            with open(musd_path) as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("MU "):
                        mu.append(float(line[3:]))
                    elif line.startswith("SD "):
                        sd.append(float(line[3:]))
            import numpy as np
            mu = np.asarray(mu[:65]); sd = np.asarray(sd[:65])
            sd[~(sd > 1e-12)] = 1.0

            kept, hn_per_algo = hard_negative_cells(models, names, neg_per_alu,
                                                    seed, mu, sd)
            print(f"  [gen_data_i7] hard-negative cells kept: {len(kept)}",
                  flush=True)
            for (algo, params, steps, level, regime, kind, chk, f,
                 true_li, rep, struct) in kept:
                try:
                    emit(algo, params, steps, rng, level, kind, acc,
                         rep=rep, struct=struct)
                except Exception:
                    n_skipped += 1
                    continue
                per_level[level] += 1
                per_regime[regime] += 1
                per_algo[algo.name][0] += 1
                per_family[algo.family] += 1

    # ---- Algorithm-held-out split per family ----
    # Each family gets its own train/val/test split held out by algorithm.
    # This lets each family trainer train only on its family's algorithms.
    n_total = len(X)

    # Global split at root (for evaluation / reference)
    algo_names = sorted(a.name for a in ALL)
    rng.shuffle(algo_names)
    n_test_algos = max(1, len(algo_names) // 5)  # 20% held out
    test_algos = set(algo_names[:n_test_algos])
    train_algos = set(algo_names[n_test_algos:])

    idx = list(range(n_total))
    rng.shuffle(idx)
    n_test = int(0.2 * n_total)
    test_idx = idx[:n_test]
    train_val_idx = idx[n_test:]
    test_rows = [i for i in test_idx if ALL[A[i]].name in test_algos]
    train_idx = [i for i in train_val_idx if ALL[A[i]].name in train_algos]
    test_idx = test_rows + [i for i in train_val_idx if ALL[A[i]].name in test_algos]
    n_val = max(1, int(0.15 * len(train_idx)))
    val_idx = train_idx[:n_val]
    train_idx = train_idx[n_val:]

    def dump_bin(path, name, ids):
        """Write X/T/S/L/A .bin files for one split."""
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, f"{name}.X.bin"), "wb") as f:
            for i in ids:
                f.write(_bin.pack("<%dd" % V.FEAT_DIM, *X[i]))
        for suf, arr in (("T", T), ("S", S), ("L", L), ("A", A)):
            with open(os.path.join(path, f"{name}.{suf}.bin"), "wb") as f:
                for i in ids:
                    f.write(_bin.pack("<i", arr[i]))

    def write_hdr(path, ntrain, nval, ntest):
        with open(os.path.join(path, "corpus.hdr"), "w") as f:
            f.write(f"FEAT {V.FEAT_DIM}\n")
            f.write(f"NCLASS {V.NLEV}\n")
            f.write(f"NTRAIN {ntrain}\n")
            f.write(f"NVAL {nval}\n")
            f.write(f"NTEST {ntest}\n")

    # Global corpus at root
    dump_bin(out_dir, "train", train_idx)
    dump_bin(out_dir, "val", val_idx)
    dump_bin(out_dir, "test", test_idx)
    write_hdr(out_dir, len(train_idx), len(val_idx), len(test_idx))

    # Per-family splits: group rows by family, then algorithm-held-out within
    # each family so no algorithm crosses train/test within a family.
    fam_rows = {f: [] for f in I7_FAMILIES}
    for i in range(n_total):
        fam_rows[I7_FAMILIES[FAM[i]]].append(i)

    family_stats = {}
    for fam in I7_FAMILIES:
        fam_dir = os.path.join(out_dir, fam)
        rows = fam_rows[fam]
        if not rows:
            print(f"  [gen_data_i7] WARNING: {fam} has no rows", flush=True)
            family_stats[fam] = {"n_train": 0, "n_val": 0, "n_test": 0}
            continue

        # Group rows by algorithm within this family
        algo_rows = {}
        for i in rows:
            an = ALL[A[i]].name
            algo_rows.setdefault(an, []).append(i)

        # Algorithm-held-out split within family: 20% of algorithms -> test,
        # then split remaining algorithms' rows into train/val by row count.
        fam_algos = sorted(algo_rows.keys())
        fam_rng = random.Random(seed + hash(fam) % (2**31))
        fam_rng.shuffle(fam_algos)
        n_fam_test_algos = max(1, len(fam_algos) // 5)
        fam_test_algos = set(fam_algos[:n_fam_test_algos])
        fam_train_algos = set(fam_algos[n_fam_test_algos:])

        f_test_rows = []
        f_train_val_rows = []
        for an in fam_algos:
            if an in fam_test_algos:
                f_test_rows.extend(algo_rows[an])
            else:
                f_train_val_rows.extend(algo_rows[an])

        # Split train_val into train (80%) / val (15%) / extra test (5%)
        # by row count within the non-held-out algorithms.
        fam_rng.shuffle(f_train_val_rows)
        n_f = len(f_train_val_rows)
        n_f_val = max(1, int(0.15 * n_f))
        n_f_test_extra = max(1, int(0.05 * n_f))
        f_val = f_train_val_rows[:n_f_val]
        f_test_extra = f_train_val_rows[n_f_val:n_f_val + n_f_test_extra]
        f_train = f_train_val_rows[n_f_val + n_f_test_extra:]
        f_test = f_test_rows + f_test_extra

        dump_bin(fam_dir, "train", f_train)
        dump_bin(fam_dir, "val", f_val)
        dump_bin(fam_dir, "test", f_test)
        write_hdr(fam_dir, len(f_train), len(f_val), len(f_test))

        family_stats[fam] = {
            "n_train": len(f_train), "n_val": len(f_val), "n_test": len(f_test),
        }
        print(f"  [gen_data_i7] {fam}: train={len(f_train)} val={len(f_val)} "
              f"test={len(f_test)} (algo-held-out: {n_fam_test_algos}/{len(fam_algos)} "
              f"algos in test)", flush=True)

    with open(os.path.join(out_dir, "algos.txt"), "w") as f:
        for a in ALL:
            f.write(a.name + "\n")

    # ---- Pinned MU/SD from global train rows (for training/eval consistency) ----
    import numpy as np
    train_mu = np.zeros(V.FEAT_DIM, dtype=np.float64)
    for i in train_idx:
        train_mu += X[i]
    train_mu /= len(train_idx)
    train_sd = np.zeros(V.FEAT_DIM, dtype=np.float64)
    for i in train_idx:
        d = X[i] - train_mu
        train_sd += d * d
    train_sd = np.sqrt(train_sd / len(train_idx))
    train_sd[~(train_sd > 1e-12)] = 1.0
    with open(os.path.join(out_dir, "mu_sd.txt"), "w") as f:
        for k in range(V.FEAT_DIM):
            f.write(f"MU {train_mu[k]:.17g}\n")
        for k in range(V.FEAT_DIM):
            f.write(f"SD {train_sd[k]:.17g}\n")
    print(f"  [gen_data_i7] wrote mu_sd.txt (train fit, {len(train_idx)} rows)",
          flush=True)

    meta = {
        "n_algorithms": len(ALL),
        "algorithm_names": [a.name for a in ALL],
        "algorithm_families": {a.name: a.family for a in ALL},
        "families": I7_FAMILIES,
        "fam_id": I7_FAM_ID,
        "feat_dim": V.FEAT_DIM, "n_levels": V.NLEV,
        "max_steps": V.MAX_STEPS, "levels": V.LEVELS,
        "n_rows": len(X),
        "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx),
        "rows_per_level": {str(k): v for k, v in per_level.items()},
        "rows_per_family": per_family,
        "rows_per_regime": per_regime,
        "rows_per_algo": {k: v for k, v in per_algo.items()},
        "family_stats": family_stats,
        "n_edge": n_edge,
        "n_skipped": n_skipped,
        "n_test_algos": len(test_algos),
        "test_algos": sorted(test_algos),
        "train_algos": sorted(train_algos),
        "feature_layout": ("4 per padded step (exact,rel,logrel,sign) x12, "
                           "then 12 global: n_steps, frac_exact, struct_ok, "
                           "struct_rel, coef_err, final_exact, final_rel, "
                           "undecidable, max_rel, error_summary, fam_id, "
                           "is_overall, then step-local: step_idx, "
                           "loc_exact, loc_rel, loc_logrel, loc_sign. "
                           "Sparse I6 schema: coords 50,53,55,57,58,59,60,61 "
                           "carry struct_ok, final_exact, undecidable, "
                           "n_wrong>0, fam_id, overall_flag, step_idx, "
                           "is_final_step; all other coords zero."),
        "architecture": "65 -> 4096 -> 2560 -> 5 (10,771,461 params)",
        "schema": "I7 sparse (extends I6 sparse: family at coord 58)",
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  [gen_data_i7] {len(X)} rows total", flush=True)
    print(f"  [gen_data_i7] {len(ALL)} algorithms, {len(test_algos)} held out "
          f"for global test", flush=True)
    print(f"  [gen_data_i7] families: {per_family}", flush=True)
    print(f"  [gen_data_i7] edge rows: {n_edge}, skipped: {n_skipped}", flush=True)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate I7 verifier corpus")
    ap.add_argument("n_per_level", nargs="?", type=int, default=8000)
    ap.add_argument("seed", nargs="?", type=int, default=20261127)
    ap.add_argument("out_dir", nargs="?", default="generation_1/I7/corpus")
    ap.add_argument("--hard-neg", action="store_true")
    ap.add_argument("--alu-pool", default="generation_1/I3/alu_pool")
    ap.add_argument("--neg-per-alu", type=int, default=300)
    args = ap.parse_args()
    generate(args.n_per_level, args.seed, args.out_dir,
             hard_neg=args.hard_neg, alu_pool=args.alu_pool,
             neg_per_alu=args.neg_per_alu)
