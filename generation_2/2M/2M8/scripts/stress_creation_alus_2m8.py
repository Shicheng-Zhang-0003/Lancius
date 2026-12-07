#!/usr/bin/env python3
"""
2M8 creation-ALU stress (run FIRST, before trusting the forced FDE
cycle's creation planner signal).

The creation ALUs are the per-family inpainting models served by
CreateBridge (mask coords 53/57/61, recreate the answer-bearing
predicates).  This harness measures, per family over the I7 corpus
test split:

  * masked-recreation MSE (overall + per coordinate)
  * created-pattern oracle agreement with the true row label
  * discrimination: created-label==4 as a classifier of true==4
    (balanced accuracy, false-valid rate, MSE separation correct vs
    wrong rows) — is creation signal or prior?
  * created-label distribution (prior collapse check)
  * masked-input invariance: scrambling the masked coords must not
    change the creation at all (the C bridge masks before the model)
  * judge reference accuracy on a subsample (context)

Hard-fails only on: bridge unavailable, invariance violation, invalid
created labels, or fidelity/agreement below the 2M5-measured floor.
Everything else is reported measurement.

Usage: python3 generation_2/2M/2M8/scripts/stress_creation_alus_2m8.py [--n 500]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.dirname(HERE))                      # 2M8 solve.py
sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M1"))
sys.path.insert(0, os.path.join(REPO, "generation_2", "2M", "2M4", "scripts"))

import solve as S  # noqa: E402
from eval_2m4_all import load_musd, load_split  # noqa: E402
import feature_extractor as FE  # noqa: E402

MODELS = os.path.join(REPO, "generation_2", "2M", "2M8", "models")
CORPUS = os.path.join(REPO, "generation_1", "I7", "corpus")
MASK = (53, 57, 61)
FAILURES: list[str] = []
CHECKS = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
          + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=500,
                    help="test rows per family (default 500)")
    ap.add_argument("--judge-n", type=int, default=100)
    args = ap.parse_args()

    print("=" * 76)
    print("2M8 creation-ALU stress — inpainting fidelity + discrimination")
    print("=" * 76)

    creates = S.CreateBridge(models_dir=MODELS)
    check("creation bridge loads", creates.available)
    if not creates.available:
        return 1
    alus = S.AluEnsemble(models_dir=MODELS)
    mu, sd = load_musd(CORPUS)

    agg = {"mse": [], "agree": 0, "n": 0, "tp": 0, "fn": 0, "fp": 0, "tn": 0}
    for fam in S.FAMILIES:
        X, L, _S = load_split(CORPUS, fam, "test", args.n, mu, sd)
        raw = X * sd + mu
        mses = []
        agree = tp = fn = fp = tn = 0
        mse_ok_rows, mse_bad_rows = [], []
        label_counts = np.zeros(5, dtype=int)
        for i in range(len(X)):
            c = creates.create(fam, raw[i])
            if c is None:
                continue
            per = [float((c[k] - raw[i][k]) ** 2) for k in MASK]
            mses.append(per)
            lab = S._oracle_label_raw(c)
            if not (0 <= lab <= 4):
                check(f"{fam}: created labels in 0..4", False, f"label={lab}")
                break
            label_counts[lab] += 1
            true = int(L[i])
            if lab == true:
                agree += 1
            if true == 4 and lab == 4:
                tp += 1; mse_ok_rows.append(np.mean(per))
            elif true == 4:
                fn += 1; mse_ok_rows.append(np.mean(per))
            elif lab == 4:
                fp += 1; mse_bad_rows.append(np.mean(per))
            else:
                tn += 1; mse_bad_rows.append(np.mean(per))
        n = len(mses)
        mse_arr = np.array(mses) if mses else np.zeros((1, 3))
        mmse = float(mse_arr.mean())
        agr = agree / max(1, n)
        tpr = tp / max(1, tp + fn)
        tnr = tn / max(1, tn + fp)
        bal = 0.5 * (tpr + tnr)
        mse4 = float(np.mean(mse_ok_rows)) if mse_ok_rows else float("nan")
        mseX = float(np.mean(mse_bad_rows)) if mse_bad_rows else float("nan")
        prior = float(label_counts.max() / max(1, n))
        print(f"\n[{fam}] n={n} labels(true4={tp+fn} other={fp+tn})")
        print(f"  masked-MSE={mmse:.4f} per-coord={[round(float(x),4) for x in mse_arr.mean(axis=0)]}")
        print(f"  oracle-agree={agr:.3f} TPR(4|4)={tpr:.3f} TNR(!4|!4)={tnr:.3f} "
              f"balanced-acc={bal:.3f} false-valid={fp/max(1,fp+tn):.3f}")
        print(f"  MSE true4={mse4:.4f} true!4={mseX:.4f} | created-label dist="
              f"{label_counts.tolist()} max-prior={prior:.3f}")
        check(f"create/{fam} fidelity", mmse < 0.30, f"MSE={mmse:.4f}")
        check(f"create/{fam} agreement", agr > 0.60, f"agree={agr:.3f}")
        agg["mse"] += list(mse_arr.mean(axis=1))
        agg["agree"] += agree; agg["n"] += n
        agg["tp"] += tp; agg["fn"] += fn; agg["fp"] += fp; agg["tn"] += tn

        # masked-input invariance on a sample
        inv_max = 0.0
        rng = np.random.default_rng(0)
        for i in range(0, min(20, len(X))):
            scrambled = raw[i].copy()
            for k in MASK:
                scrambled[k] = rng.normal(5.0, 3.0)
            c1 = creates.create(fam, raw[i])
            c2 = creates.create(fam, scrambled)
            if c1 is not None and c2 is not None:
                inv_max = max(inv_max, float(np.max(np.abs(c1 - c2))))
        check(f"create/{fam} masked-input invariance", inv_max == 0.0,
              f"max|diff|={inv_max:.3e}")

        # judge reference on a subsample
        jn = min(args.judge_n, len(X))
        jok = 0
        for i in range(jn):
            r = alus.verify(fam, X[i])
            pred = 4 if (r.verdict is not None and
                         r.verdict >= S.sound_threshold(fam)) else -1
            if (pred == 4) == (int(L[i]) == 4):
                jok += 1
        check(f"judge-ref/{fam}", jok / max(1, jn) > 0.90,
              f"acc={jok/max(1,jn):.3f} n={jn}")

    n = agg["n"]
    tpr = agg["tp"] / max(1, agg["tp"] + agg["fn"])
    tnr = agg["tn"] / max(1, agg["tn"] + agg["fp"])
    print("\n" + "=" * 76)
    print(f"AGGREGATE n={n} masked-MSE={float(np.mean(agg['mse'])):.4f} "
          f"oracle-agree={agg['agree']/max(1,n):.3f} "
          f"balanced-acc={0.5*(tpr+tnr):.3f} (TPR={tpr:.3f} TNR={tnr:.3f})")
    print(f"RESULT: {'FAIL' if FAILURES else 'PASS'} "
          f"({CHECKS-len(FAILURES)}/{CHECKS} checks)")
    for f in FAILURES:
        print(f"  - {f}")
    print("=" * 76)
    alus.close()
    creates.close()
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
