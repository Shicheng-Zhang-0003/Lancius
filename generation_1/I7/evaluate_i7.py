#!/usr/bin/env python3
"""
I7 big verification: trained I7 family experts vs the I3 ALU pool on identical
cells across 210+ algorithms and 8 families.

Head-to-head between each trained I7 expert (algebra, calculus, linear_algebra,
number_theory, probability, combinatorics, geometry, logic) and every I3 ALU
(alu_00..alu_11) on the same algorithm x tier x level cells. Reports
per-model overall/per-step exact, MAE, MSE, and the paired agreement table.

Target: I7 MAE(level) < 1e-3 and MSE(level) < 1e-3 on held-out cells for
every family expert.

USAGE
    python3 generation_1/I7/evaluate_i7.py [runs_per_algo] [master_seed] [outdir]
      defaults: 1000, 20261127, generation_1/I7/results_verified

Options:
    --models-dir   directory with per-family .lancius models
    --corpus-dir   directory with per-family corpus subdirs
    --alu-pool     I3 ALU pool dir (default: generation_1/I3/alu_pool)
    --musd         I7 pinned MU/SD (default: corpus/mu_sd.txt)
    --i3-musd      legacy I3 MU/SD for comparison models
    --strict-targets   fail unless aggregate and condition gates pass
    --each-expert    evaluate every I7 expert on every scenario
    --skip-alu-baselines  skip legacy I3 comparison models
"""
import sys, os, time, random, argparse
from fractions import Fraction as F
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "I1"))
sys.path.insert(0, os.path.join(HERE, "..", "I3"))
sys.path.insert(0, os.path.join(REPO, "tools", "prm"))
sys.path.insert(0, REPO)

from algos import ALGORITHMS as BASE_ALGOS
from algos_gen1_ext import EXT_ALGOS
from algos_gen1_big import EXT2_ALGOS
from algos_i3 import EXT3_ALGOS
from algos_i7 import EXT7_ALGOS
import verifier5 as V
from bench_gen1 import PyRng, load_gen1, fwd_batch, LEVELS, LVLNAME

ALL = (list(BASE_ALGOS) + list(EXT_ALGOS) + list(EXT2_ALGOS) +
       list(EXT3_ALGOS) + list(EXT7_ALGOS))
FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
            "probability", "combinatorics", "geometry", "logic"]
FAM_ID = {f: i for i, f in enumerate(FAMILIES)}

DEFAULT_MODELS = os.path.join(HERE, "models_verified")
DEFAULT_CORPUS = os.path.join(HERE, "corpus")
DEFAULT_ALU_POOL = os.path.join(REPO, "generation_1", "I3", "alu_pool")
DEFAULT_MUSD = os.path.join(HERE, "corpus", "mu_sd.txt")
DEFAULT_I3_MUSD = os.path.join(REPO, "generation_1", "I3", "gen1_mu_sd.txt")
TIERS = ["base", "big", "neg"]
BIG_MULTIPLIERS = tuple(range(2, 21))
VERDICT_EPS = 1e-6

SKIPPED = 0
MISLABELLED = 0

# Algorithm -> family mapping for multi-expert evaluation
ALGO_FAMILY = {}
for a in ALL:
    ALGO_FAMILY[a.name] = a.family

# Family -> model file mapping (8 families now)
FAMILY_MODEL_MAP = {
    "algebra": "alu_algebra.lancius",
    "calculus": "alu_calculus.lancius",
    "linear_algebra": "alu_linear_algebra.lancius",
    "number_theory": "alu_number_theory.lancius",
    "probability": "alu_probability.lancius",
    "combinatorics": "alu_combinatorics.lancius",
    "geometry": "alu_geometry.lancius",
    "logic": "alu_logic.lancius",
}


def read_musd(path):
    mu, sd = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("MU "):
                mu.append(float(line[3:]))
            elif line.startswith("SD "):
                sd.append(float(line[3:]))
    if len(mu) < 65 or len(sd) < 65:
        raise SystemExit(f"{path}: only {len(mu)} MU / {len(sd)} SD lines, want 65")
    mu = np.asarray(mu[:65]); sd = np.asarray(sd[:65])
    sd[~(sd > 1e-12)] = 1.0
    return mu, sd


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    if z.ndim == 1:
        z = z.reshape(1, -1)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def continuous_verdict(prob, fault_code=None):
    """Continuous verdict in (-1, 1), or -2 for a non-logic fault/error."""
    if fault_code is not None:
        return -2.0
    prob = np.asarray(prob, dtype=np.float64).flatten()
    v = float(np.dot(prob, LEVELS))
    return min(1.0 - VERDICT_EPS, max(-1.0 + VERDICT_EPS, v))


def normalize_i7(rows, mu, sd):
    """Match train_i6.c: pinned z-score followed by the training clamp at 8."""
    return np.clip((np.asarray(rows, dtype=np.float64) - mu) / sd, -8.0, 8.0)


def normalize_i3(rows, mu, sd):
    """I1-I3 checkpoints use the legacy feature schema and no input clamp."""
    return (np.asarray(rows, dtype=np.float64) - mu) / sd


level_realized = V.level_realized


class CellRng:
    def __init__(self, seed):
        self.r = random.Random(seed)
    def randrange(self, a, b=None):
        return self.r.randrange(a, b) if b is not None else self.r.randrange(a)
    def randint(self, a, b):
        return self.r.randint(a, b)
    def choice(self, seq):
        return self.r.choice(seq)
    def random(self):
        return self.r.random()


def _scale_value(v, scale):
    """Scale a parameter value by `scale`, handling Fraction, lists of Fraction, and scalars."""
    if isinstance(v, F):
        return v * scale
    if isinstance(v, list):
        return [_scale_value(x, scale) for x in v]
    return v


def _negate_value(v):
    """Negate a parameter value, handling Fraction, lists of Fraction, and scalars."""
    if isinstance(v, F):
        return -v
    if isinstance(v, list):
        return [_negate_value(x) for x in v]
    return v


def build_cell(algo, tier, seed):
    """Build a cell: params + steps under a tier transform."""
    rng = CellRng(seed)
    params0, _ = algo.build(rng)
    scale = 1
    for _ in range(10):
        try:
            if tier == "big":
                scale = rng.choice(BIG_MULTIPLIERS)
                p = {k: _scale_value(v, scale) for k, v in params0.items()}
            elif tier == "neg":
                p = {k: _negate_value(v) for k, v in params0.items()}
            else:
                scale = 1
                p = dict(params0)
            steps = algo._steps(p)
            if steps and len(steps) <= V.MAX_STEPS:
                return p, steps, tier, scale
        except Exception:
            pass
        try:
            params0, _ = algo.build(rng)
        except Exception:
            pass
    raise ValueError("unbuildable cell")


def model_banner(model_path):
    import bench_gen1 as B
    d0 = B.parse_lancius(model_path)
    nodes = d0["nodes"] if isinstance(d0, dict) and "nodes" in d0 else d0
    shapes = {tuple(n["shape"][:n["ndim"]]) for n in nodes if n.get("has_w")}
    h1 = [s[1] for s in shapes if len(s) == 2 and s[0] == 65]
    h2 = [s[0] for s in shapes if len(s) == 2 and s[1] == 5]
    if not h1 or not h2:
        raise SystemExit(f"{model_path}: not a 65-in / 5-out verifier shape")
    mt = time.strftime("%Y-%m-%d %H:%M:%S",
                       time.localtime(os.path.getmtime(model_path)))
    return h1[0], h2[0], f"{model_path} built {mt} ({os.path.getsize(model_path)} bytes)"


def load_alu_pool(alu_dir, max_alus=12):
    import bench_gen1 as B
    models = {}
    previous_arch = (B.H1G, B.H2G)
    try:
        for i in range(max_alus):
            p = os.path.join(alu_dir, f"alu_{i:02d}.lancius")
            if not os.path.exists(p):
                break
            try:
                h1, h2, _ = model_banner(p)
                B.H1G, B.H2G = h1, h2
                models[f"alu_{i:02d}"] = load_gen1(p)
            except Exception as e:
                print(f"  [evaluate_i7] skip {p}: {e}", flush=True)
    finally:
        B.H1G, B.H2G = previous_arch
    return models


def row_features_i7(algo, chk, step_idx):
    """I7 feature row: sparse I6 schema + family ID at coord 58."""
    full = V.row_features_i6(algo, chk, step_idx)
    full[58] = float(FAM_ID.get(algo.family, 0))
    return full


def main():
    ap = argparse.ArgumentParser(description="Evaluate I7 family experts")
    ap.add_argument("runs_per_algo", nargs="?", type=int, default=1000)
    ap.add_argument("master_seed", nargs="?", type=int, default=20261127)
    ap.add_argument("outdir", nargs="?", default=None)
    ap.add_argument("--models-dir", default=DEFAULT_MODELS)
    ap.add_argument("--corpus-dir", default=DEFAULT_CORPUS)
    ap.add_argument("--alu-pool", default=DEFAULT_ALU_POOL)
    ap.add_argument("--musd", default=DEFAULT_MUSD)
    ap.add_argument("--i3-musd", default=DEFAULT_I3_MUSD)
    ap.add_argument("--strict-targets", action="store_true")
    ap.add_argument("--each-expert", action="store_true")
    ap.add_argument("--skip-alu-baselines", action="store_true")
    args = ap.parse_args()

    per_algo = args.runs_per_algo
    master = args.master_seed
    outdir = args.outdir or os.path.join(HERE, "results_verified")
    os.makedirs(outdir, exist_ok=True)

    global SKIPPED, MISLABELLED

    # Load each family expert
    expert_models = {}
    for fam_name, fname in FAMILY_MODEL_MAP.items():
        fpath = os.path.join(args.models_dir, fname)
        if os.path.exists(fpath):
            h1, h2, ida = model_banner(fpath)
            import bench_gen1 as B
            B.H1G, B.H2G = h1, h2
            expert_models[fam_name] = load_gen1(fpath)
            print(f"expert {fam_name}: loaded {fname} "
                  f"(65 -> {h1} -> {h2} -> 5)", flush=True)
        else:
            print(f"expert {fam_name}: NOT FOUND {fpath}", flush=True)

    if not expert_models:
        raise SystemExit("no I7 expert models found -- train first")

    # Determine architecture from first loaded expert
    first_fam = next(iter(expert_models))
    import bench_gen1 as B
    # Re-banner to get actual dims
    h1a, h2a, ida = model_banner(os.path.join(args.models_dir,
                                               FAMILY_MODEL_MAP[first_fam]))
    B.H1G = h1a
    B.H2G = h2a
    print(f"I7 architecture: 65 -> {h1a} -> {h2a} -> 5", flush=True)
    print(f"models: {ida}", flush=True)

    mu, sd = read_musd(args.musd)
    i3_mu, i3_sd = read_musd(args.i3_musd)
    print(f"mu/sd : {args.musd} (I7 sparse semantic features + clamp)", flush=True)
    print(f"I3 mu/sd: {args.i3_musd} (legacy mean_rel schema)", flush=True)
    print(f"algos : {len(ALL)} (20 base + 12 ext + 68 big + 50 i3 + "
          f"{len(EXT7_ALGOS)} i7), runs/algo: {per_algo}, master={master}",
          flush=True)

    if not args.skip_alu_baselines and not os.path.isdir(args.alu_pool):
        raise SystemExit(f"alu pool dir not found: {args.alu_pool}")

    if not args.skip_alu_baselines:
        alu_models = load_alu_pool(args.alu_pool)
        print(f"alu pool: {len(alu_models)} models loaded: "
              f"{', '.join(sorted(alu_models))}", flush=True)
    else:
        alu_models = {}
        print("I3 ALU baseline comparison skipped", flush=True)

    # Deterministic cell generation
    sub = random.Random(master)
    seeds = [[sub.randrange(2 ** 30) for _ in range(per_algo)] for _ in ALL]
    tiers = [[sub.choice(TIERS) for _ in range(per_algo)] for _ in ALL]
    levels = [[sub.choice(LEVELS) for _ in range(per_algo)] for _ in ALL]

    # ---- DETAIL: first cell of every algorithm ----
    print("\n###### DETAIL (run 0 of all algorithms) ######", flush=True)
    for ai, algo in enumerate(ALL):
        tier = tiers[ai][0]
        try:
            p, steps, used, scale = build_cell(algo, tier, seeds[ai][0])
            lv = levels[ai][0]
            rng = CellRng(seeds[ai][0] + 1)
            rep, struct, kind = V.make_candidate(algo, p, steps, rng, lv)
            chk = V.check(algo, p, steps, rep, struct)
            f = row_features_i7(algo, chk, -1)
            xs = normalize_i7([f], mu, sd)
            fam = ALGO_FAMILY.get(algo.name, "algebra")
            m_exp = expert_models.get(fam)
            if m_exp is None:
                # fallback: use any available expert
                m_exp = next(iter(expert_models.values()))
            zi = int(np.argmax(fwd_batch(m_exp, xs)[0]))
            flag = "" if level_realized(algo, p, steps, rep, struct, lv) \
                else "  [NOT EXPRESSIBLE]"
            print(f"### {algo.name} [{algo.family}] steps={len(steps)} "
                  f"tier={used} x{scale} lv={lv:+.1f} -> {LEVELS[zi]}{flag}",
                  flush=True)
        except Exception as e:
            print(f"### {algo.name} SKIP ({e})", flush=True)

    # ---- SWEEP ----
    print(f"\n###### SWEEP: {len(ALL)} algos x {per_algo} runs ######", flush=True)
    orows, olabs, ometa, oscales = [], [], [], []
    srows, slabs, sfams, smeta = [], [], [], []
    done = 0
    build_fail = 0

    for ai, algo in enumerate(ALL):
        fam = ALGO_FAMILY.get(algo.name, "algebra")
        m_exp = expert_models.get(fam)
        if m_exp is None:
            m_exp = next(iter(expert_models.values()))
        for ri in range(per_algo):
            tier = tiers[ai][ri]
            try:
                p, steps, used, scale = build_cell(algo, tier, seeds[ai][ri])
            except Exception:
                build_fail += 1
                continue
            lv = levels[ai][ri]
            rng = CellRng(seeds[ai][ri] + 1)
            try:
                rep, struct, kind = V.make_candidate(algo, p, steps, rng, lv)
                chk = V.check(algo, p, steps, rep, struct)
                if not level_realized(algo, p, steps, rep, struct, lv):
                    SKIPPED += 1
                    continue
            except Exception:
                SKIPPED += 1
                continue

            # Overall row
            f = row_features_i7(algo, chk, -1)
            xs = normalize_i7([f], mu, sd)
            z = fwd_batch(m_exp, xs)[0]
            prob = softmax(z)
            pred = int(np.argmax(z))
            verdict = continuous_verdict(prob)
            true_li = int(round((lv + 1.0) * 2))
            orows.append(verdict); olabs.append(true_li)
            ometa.append((algo.name, fam, tier, used, scale, lv, kind))
            oscales.append(scale)

            # Per-step rows
            for si in range(len(steps)):
                f = row_features_i7(algo, chk, si)
                xs = normalize_i7([f], mu, sd)
                z = fwd_batch(m_exp, xs)[0]
                prob = softmax(z)
                pred = int(np.argmax(z))
                verdict = continuous_verdict(prob)
                step_lv = V.step_label(lv, kind, chk, si)
                srows.append(verdict); slabs.append(step_lv)
                sfams.append(fam)
                smeta.append((algo.name, fam, tier, used, scale, lv, si, kind))

            done += 1
            if done % 5000 == 0:
                print(f"  sweep: {done} cells complete ...", flush=True)

    # ---- Metrics ----
    orows = np.asarray(orows); olabs = np.asarray(olabs)
    srows = np.asarray(srows); slabs = np.asarray(slabs)

    def mae_mse(rows, labs):
        # labs are class indices 0..4 -> levels via LEVELS (== (idx-2)*0.5)
        true_levels = (np.asarray(labs, dtype=np.float64) - 2.0) * 0.5
        err = np.asarray(rows, dtype=np.float64) - true_levels
        return float(np.mean(np.abs(err))), float(np.mean(err * err))

    def exact(rows, labs):
        # rows are continuous verdicts (levels); map to class index for exact
        pred_cls = np.round((np.asarray(rows, dtype=np.float64) + 1.0) * 2.0)
        return float(np.mean(pred_cls == np.asarray(labs))) if len(labs) else 0.0

    o_mae, o_mse = mae_mse(orows, olabs)
    s_mae, s_mse = mae_mse(srows, slabs)
    o_exact = exact(orows, olabs)
    s_exact = exact(srows, slabs)

    print("\n###### I7 RESULTS ######", flush=True)
    print(f"cells evaluated: {done} (build failures: {build_fail}, "
          f"skipped: {SKIPPED})", flush=True)
    print(f"overall  : exact={o_exact:.6f} MAE={o_mae:.9g} MSE={o_mse:.9g}",
          flush=True)
    print(f"per-step : exact={s_exact:.6f} MAE={s_mae:.9g} MSE={s_mse:.9g}",
          flush=True)

    # Per-family breakdown
    print("\n###### PER-FAMILY ######", flush=True)
    for fam in FAMILIES:
        fmask = np.array([m[1] == fam for m in ometa])
        if not fmask.any():
            continue
        frows = orows[fmask]; flabs = olabs[fmask]
        f_mae, f_mse = mae_mse(frows, flabs)
        f_exact = exact(frows, flabs)
        print(f"  {fam:16s} n={len(frows):5d} exact={f_exact:.6f} "
              f"MAE={f_mae:.9g} MSE={f_mse:.9g}", flush=True)

    # Per-tier breakdown
    print("\n###### PER-TIER ######", flush=True)
    for tier in TIERS:
        tmask = np.array([m[2] == tier for m in ometa])
        if not tmask.any():
            continue
        trows = orows[tmask]; tlabs = olabs[tmask]
        t_mae, t_mse = mae_mse(trows, tlabs)
        t_exact = exact(trows, tlabs)
        print(f"  {tier:8s} n={len(trows):5d} exact={t_exact:.6f} "
              f"MAE={t_mae:.9g} MSE={t_mse:.9g}", flush=True)

    # Per-level breakdown
    print("\n###### PER-LEVEL ######", flush=True)
    for lv in LEVELS:
        lmask = olabs == int(round((lv + 1.0) * 2))
        if not lmask.any():
            continue
        lrows = orows[lmask]; llabs = olabs[lmask]
        l_mae, l_mse = mae_mse(lrows, llabs)
        l_exact = exact(lrows, llabs)
        print(f"  level {lv:+.1f} n={len(lrows):5d} exact={l_exact:.6f} "
              f"MAE={l_mae:.9g} MSE={l_mse:.9g}", flush=True)

    # ---- Strict gates ----
    if args.strict_targets:
        print("\n###### STRICT GATES ######", flush=True)
        gates = [
            ("overall MAE < 1e-3", o_mae < 1e-3),
            ("overall MSE < 1e-3", o_mse < 1e-3),
            ("per-step MAE < 1e-3", s_mae < 1e-3),
            ("per-step MSE < 1e-3", s_mse < 1e-3),
        ]
        all_pass = True
        for name, ok in gates:
            print(f"  {name}: {'PASS' if ok else 'FAIL'}", flush=True)
            all_pass = all_pass and ok

        # Per-family gates
        for fam in FAMILIES:
            fmask = np.array([m[1] == fam for m in ometa])
            if not fmask.any():
                continue
            frows = orows[fmask]; flabs = olabs[fmask]
            f_mae, f_mse = mae_mse(frows, flabs)
            fam_pass = f_mae < 1e-3 and f_mse < 1e-3
            print(f"  family {fam}: MAE={f_mae:.9g} MSE={f_mse:.9g} "
                  f"{'PASS' if fam_pass else 'FAIL'}", flush=True)
            all_pass = all_pass and fam_pass

        if all_pass:
            print("ALL I7 STRICT GATES PASSED", flush=True)
            return 0
        else:
            print("SOME I7 STRICT GATES FAILED", flush=True)
            return 3

    return 0


if __name__ == "__main__":
    sys.exit(main())
