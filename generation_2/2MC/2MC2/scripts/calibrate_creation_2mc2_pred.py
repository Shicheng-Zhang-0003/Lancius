#!/usr/bin/env python3
"""Validation-threshold calibration for a 2MC2 predicate-creation model.

The P2 evaluator applies the three created predicates through the exact I6
oracle at the default 0.5 threshold.  This script tunes the three decision
thresholds on the family *val* split only, then reports val and test metrics
at the calibrated thresholds alongside the default thresholds.  It never
selects on test.

The oracle rule is applied to binary predicate decisions, so thresholds are
compared with `>=` for all three coordinates (coords 53/57/61).  Use the
printed t53,t57,t61 with `eval_creation_2mc2_pred.py --thresholds` to produce
the official JSON/report row.

Usage:
  python3 .../calibrate_creation_2mc2_pred.py --family algebra \\
      --ckpt .../best.bin [--bce]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "generation_2", "2MC", "2MC1",
                                "scripts"))
from eval_creation_2mc1 import load_ckpt, metrics, oracle_labels  # noqa: E402
from eval_creation_2mc1_pred import PRED, create_pred  # noqa: E402
from eval_creation_2mc2_pred import FAMILIES, find_corpus, _sigmoid  # noqa: E402

BASE = os.path.abspath(os.path.join(HERE, ".."))


def _pred_prob(model, X, bce):
    pred = create_pred(model, X)
    return _sigmoid(pred) if bce else pred


def _metrics_at(X, L, prob, th):
    rows = X.copy()
    rows[:, PRED] = (prob >= np.asarray(th, dtype=np.float64)).astype(float)
    P = oracle_labels(rows)
    agree, bacc, fv = metrics(L, rows)
    l1 = L == 1
    l1rec = float(np.mean(P[l1] == 1)) if l1.any() else float("nan")
    tpr4 = float(np.mean(P[L == 4] == 4)) if np.any(L == 4) else float("nan")
    return {
        "agreement": agree, "balanced_acc": bacc, "false_valid": fv,
        "label1_recall": l1rec, "tpr4": tpr4,
        "agree_pct": round(100.0 * agree, 2),
        "bacc_pct": round(100.0 * bacc, 2),
        "false_valid_pct": round(100.0 * fv, 2),
        "label1_recall_pct": round(100.0 * l1rec, 2)
        if np.isfinite(l1rec) else None,
    }


def _default_metrics(X, L, prob):
    rows = X.copy()
    rows[:, PRED] = prob
    P = oracle_labels(rows)
    agree, bacc, fv = metrics(L, rows)
    l1 = L == 1
    l1rec = float(np.mean(P[l1] == 1)) if l1.any() else float("nan")
    return {
        "agreement": agree, "balanced_acc": bacc, "false_valid": fv,
        "label1_recall": l1rec,
    }


def _score(m):
    l1 = m["label1_recall"]
    return (m["balanced_acc"], -m["false_valid"],
            l1 if np.isfinite(l1) else -1.0)


def _prob_stats(prob, Y, bins=10):
    """Reliability/ECE and clipped binary log loss over the three outputs."""
    p = np.clip(np.asarray(prob, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    y = np.asarray(Y, dtype=np.float64)
    logloss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    flat_p = p.reshape(-1)
    flat_y = y.reshape(-1)
    idx = np.minimum((flat_p * bins).astype(int), bins - 1)
    table = []
    ece = 0.0
    for b in range(bins):
        m = idx == b
        n = int(m.sum())
        if n == 0:
            continue
        conf = float(flat_p[m].mean())
        acc = float(flat_y[m].mean())
        w = n / len(flat_p)
        ece += w * abs(conf - acc)
        table.append({"bin": f"[{b / bins:.1f},{(b + 1) / bins:.1f})",
                      "n": n, "mean_conf": conf, "accuracy": acc})
    per_coord = [_prob_stats_single(p[:, k], y[:, k], bins)
                 for k in range(p.shape[1])]
    return {"ece": float(ece), "bce_logloss": logloss,
            "reliability": table, "per_coord": per_coord}


def _prob_stats_single(p, y, bins):
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    logloss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    idx = np.minimum((p * bins).astype(int), bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        ece += (m.sum() / len(p)) * abs(float(p[m].mean()) -
                                        float(y[m].mean()))
    return {"ece": float(ece), "bce_logloss": logloss}


def _coord_descent(X, L, prob, grid, start=(0.5, 0.5, 0.5), passes=2):
    th = list(start)
    cur = _metrics_at(X, L, prob, th)
    for _ in range(passes):
        changed = False
        for k in range(3):
            best_t = th[k]
            best_m = cur
            for t in grid:
                trial = list(th)
                trial[k] = float(t)
                m = _metrics_at(X, L, prob, trial)
                if _score(m) > _score(best_m):
                    best_m, best_t = m, float(t)
            if best_t != th[k]:
                th[k] = best_t
                cur = best_m
                changed = True
        if not changed:
            break
    return th, cur


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", required=True, choices=FAMILIES)
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--bce", action="store_true")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--step", type=float, default=0.02)
    args = ap.parse_args()

    corpus = find_corpus(args.family, args.corpus)
    if args.ckpt is None:
        args.ckpt = os.path.join(BASE, f"training_create_2mc2_"
                                 f"{args.family}_small", "best.bin")
    if not os.path.exists(args.ckpt):
        print(f"FAIL: checkpoint not found: {args.ckpt}")
        return 1
    if not os.path.exists(os.path.join(corpus, "val.X.bin")):
        print(f"FAIL: corpus not found: {corpus}")
        return 1

    model = load_ckpt(args.ckpt)
    Xv = np.fromfile(os.path.join(corpus, "val.X.bin"),
                     dtype=np.float64).reshape(-1, 65)
    Yv = np.fromfile(os.path.join(corpus, "val.Y.bin"),
                     dtype=np.float64).reshape(-1, 3)
    Lv = np.fromfile(os.path.join(corpus, "val.L.bin"), dtype=np.int32)
    Xt = np.fromfile(os.path.join(corpus, "test.X.bin"),
                     dtype=np.float64).reshape(-1, 65)
    Yt = np.fromfile(os.path.join(corpus, "test.Y.bin"),
                     dtype=np.float64).reshape(-1, 3)
    Lt = np.fromfile(os.path.join(corpus, "test.L.bin"), dtype=np.int32)
    pv = _pred_prob(model, Xv, args.bce)
    pt = _pred_prob(model, Xt, args.bce)
    pv_cal = _prob_stats(pv, Yv)
    pt_cal = _prob_stats(pt, Yt)

    v_default = _default_metrics(Xv, Lv, pv)
    grid = np.arange(0.0, 1.0 + 1e-9, args.step)
    th, v_cal = _coord_descent(Xv, Lv, pv, grid)
    t_default = _default_metrics(Xt, Lt, pt)
    t_cal = _metrics_at(Xt, Lt, pt, th)

    print(f"family={args.family} ckpt={os.path.abspath(args.ckpt)} "
          f"bce={args.bce}")
    print(f"val  default   bacc={v_default['balanced_acc']:.4f} "
          f"agree={v_default['agreement']:.4f} "
          f"fvalid={v_default['false_valid']:.4f} "
          f"l1rec={v_default['label1_recall']:.4f}")
    print(f"val  calibrated th=({th[0]:.3f},{th[1]:.3f},{th[2]:.3f}) "
          f"bacc={v_cal['balanced_acc']:.4f} "
          f"agree={v_cal['agreement']:.4f} "
          f"fvalid={v_cal['false_valid']:.4f} "
          f"l1rec={v_cal['label1_recall']:.4f}")
    print(f"test default   bacc={t_default['balanced_acc']:.4f} "
          f"agree={t_default['agreement']:.4f} "
          f"fvalid={t_default['false_valid']:.4f} "
          f"l1rec={t_default['label1_recall']:.4f}")
    print(f"test calibrated bacc={t_cal['balanced_acc']:.4f} "
          f"agree={t_cal['agreement']:.4f} "
          f"fvalid={t_cal['false_valid']:.4f} "
          f"l1rec={t_cal['label1_recall']:.4f}")
    print(f"prob calibration val  ece={pv_cal['ece']:.4f} "
          f"logloss={pv_cal['bce_logloss']:.4f} "
          f"per-coord ece={[round(x['ece'], 4) for x in pv_cal['per_coord']]}")
    print(f"prob calibration test ece={pt_cal['ece']:.4f} "
          f"logloss={pt_cal['bce_logloss']:.4f} "
          f"per-coord ece={[round(x['ece'], 4) for x in pt_cal['per_coord']]}")
    out = {
        "family": args.family,
        "corpus": os.path.abspath(corpus),
        "checkpoint": os.path.abspath(args.ckpt),
        "bce": bool(args.bce),
        "thresholds": [float(x) for x in th],
        "thresholds_csv": ",".join(f"{x:.6g}" for x in th),
        "val_default": v_default,
        "val_calibrated": v_cal,
        "test_default": t_default,
        "test_calibrated": t_cal,
        "val_probability_calibration": pv_cal,
        "test_probability_calibration": pt_cal,
    }
    if args.out_json:
        with open(args.out_json, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
