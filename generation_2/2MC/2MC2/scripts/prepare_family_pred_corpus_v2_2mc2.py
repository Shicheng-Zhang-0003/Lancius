#!/usr/bin/env python3
"""Prepare corpus v2: per-family algorithm-holdout splits for 2MC2.

The P1 fallback slice (`prepare_family_pred_corpus_2mc2.py`) inherits the
pooled 2MC1 split, so probability/combinatorics/logic have no test rows and
geometry has one thin test algorithm.  This script regroups the same audited
rows into *per-family* splits without regenerating instances:

- Rows are the union of the 2MC1 predicate/content splits (no new data).
- Byte-identical rows (same X, Y, L) are deduplicated first; the count of
  removed rows and cross-algorithm duplicates is recorded in meta.json.
- Every split is assigned by *algorithm*, so test algorithms never appear
  in train/val.  Families with >= 5 algorithms get one seeded split
  (test ~20%, val ~15%); families with <= 4 algorithms get leave-one-
  algorithm-out folds instead of a fixed holdout.
- The seeded assignment tries to keep label-1 rows in test when the family
  has any, and reports per-split label histograms honestly.
- For 2-algorithm families (logic) a leave-one-algo-out fold has only one
  remaining algorithm, so its rows are split 80/20 by a stable row hash into
  train/val (test stays algorithm-disjoint; train/val may share instances,
  which is recorded).

For each family it writes (under --out, default this directory):

  corpus_v2_family_<id>_<name>/
    corpus.hdr
    {train,val,test}.{X,Y,L,A,S}.bin   # fixed-holdout families
    folds/fold_<algo>/{...}            # <=4-algorithm families
    meta.json                         # provenance, counts, labels, audits

Nothing is overwritten unless --force is passed.

Usage:
  python3 .../prepare_family_pred_corpus_v2_2mc2.py --all
  python3 .../prepare_family_pred_corpus_v2_2mc2.py --family logic --force
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DEFAULT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(OUT_DEFAULT)))

FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
            "probability", "combinatorics", "geometry", "logic"]
MASK = (53, 57, 61)
SPLITS = ("train", "val", "test")
SEED = 20261220


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: str) -> str:
    return os.path.relpath(path, REPO)


def load_union(source: str, content: str):
    meta = json.load(open(os.path.join(content, "meta.json")))
    algo_families = meta["algo_families"]
    algo_names = meta["algo_names"]
    parts = {k: [] for k in ("X", "Y", "L", "A", "S")}
    for split in SPLITS:
        X = np.fromfile(os.path.join(source, f"{split}.X.bin"),
                        dtype=np.float64).reshape(-1, 65)
        Y = np.fromfile(os.path.join(source, f"{split}.Y.bin"),
                        dtype=np.float64).reshape(-1, 3)
        L = np.fromfile(os.path.join(content, f"{split}.L.bin"),
                        dtype=np.int32)
        A = np.fromfile(os.path.join(content, f"{split}.A.bin"),
                        dtype=np.int32)
        S = np.fromfile(os.path.join(content, f"{split}.S.bin"),
                        dtype=np.int32)
        if not (len(X) == len(Y) == len(L) == len(A) == len(S)):
            raise SystemExit(f"split {split}: row count mismatch")
        if np.any(X[:, list(MASK)] != 0.0):
            raise SystemExit(f"split {split}: masked coords are not zero")
        parts["X"].append(X)
        parts["Y"].append(Y)
        parts["L"].append(L)
        parts["A"].append(A)
        parts["S"].append(S)
    rows = {k: np.concatenate(v) for k, v in parts.items()}
    return rows, meta, algo_families, algo_names


def dedupe(rows):
    """Drop byte-identical (X, Y, L) rows, keeping first occurrence."""
    X, Y, L, A = (rows[k] for k in ("X", "Y", "L", "A"))
    key = np.ascontiguousarray(
        np.concatenate([X, Y, L[:, None].astype(np.float64)], axis=1)
    ).view(np.dtype((np.void, (65 + 3 + 1) * 8))).ravel()
    _u, first, inv, counts = np.unique(key, return_index=True,
                                      return_inverse=True,
                                      return_counts=True)
    keep = np.zeros(len(L), dtype=bool)
    keep[first] = True
    cross = 0
    for g in np.where(counts > 1)[0]:
        if len({int(a) for a in A[inv == g]}) > 1:
            cross += int(counts[g] - 1)
    out = {k: rows[k][keep] for k in ("X", "Y", "L", "A", "S")}
    stats = {"rows_in": int(len(L)), "rows_out": int(keep.sum()),
             "removed": int((~keep).sum()),
             "duplicate_groups": int((counts > 1).sum()),
             "cross_algo_removed": cross}
    return out, stats


def _label_hist(L):
    return np.bincount(L, minlength=5).tolist()


def _pick_algos(algos, rowcounts, label1_algos, rng, frac, minimum,
                need_label1):
    """Seeded pick of algorithms totalling ~frac of rows."""
    pool = list(algos)
    rng.shuffle(pool)
    total = sum(rowcounts.values())
    target = max(minimum, int(round(frac * total)))
    picked, n = [], 0
    for a in pool:
        if len(picked) >= minimum and n >= target:
            break
        picked.append(a)
        n += rowcounts[a]
    if need_label1 and not (set(picked) & label1_algos):
        for a in pool:
            if a in label1_algos and a not in picked:
                picked[-1] = a
                break
    return sorted(picked)


def make_split(frows, rng, fixed: bool):
    """Return a list of (name, {rows}) split dicts for one family."""
    A, L = frows["A"], frows["L"]
    algos = sorted({int(a) for a in A})
    rowcounts = {a: int((A == a).sum()) for a in algos}
    label1_algos = {a for a in algos if np.any(L[A == a] == 1)}
    need_l1 = bool(label1_algos) and np.any(L == 1)
    if fixed:
        test = _pick_algos(algos, rowcounts, label1_algos, rng, 0.20, 1,
                           need_l1)
        rest = [a for a in algos if a not in test]
        val = _pick_algos(rest, rowcounts, label1_algos, rng, 0.15, 1,
                          False) if len(rest) > 1 else []
        train = [a for a in rest if a not in val]
        assert train and val, (train, val, test)
        return [("split", {"train": train, "val": val, "test": test})]
    # leave-one-algorithm-out folds
    folds = []
    for i, t in enumerate(algos):
        rest = [a for a in algos if a != t]
        if len(rest) >= 2:
            val = [rest[(i + 1) % len(rest)]]
            train = [a for a in rest if a not in val]
            folds.append((f"fold_{i}_{t}", {"train": train, "val": val,
                                            "test": [t]}))
        else:
            # only one algorithm left: split its rows 80/20 by stable hash
            folds.append((f"fold_{i}_{t}", {"train": rest, "val": rest,
                                            "test": [t]}))
    return folds


def subset(frows, algos, hash_split=None):
    A = frows["A"]
    keep = np.isin(A, algos)
    if hash_split is not None:
        # Stable across processes/Python versions (builtin hash is salted).
        h = np.array([zlib.crc32(f"{int(a)}:{int(s)}".encode()) % 100
                      for a, s in zip(A, frows["S"])])
        keep &= (h < 80) if hash_split == "train" else (h >= 80)
    return {k: v[keep] for k, v in frows.items()}


def write_corpus(outdir, split_rows, algo_names):
    os.makedirs(outdir, exist_ok=True)
    for name, d in split_rows.items():
        for k in ("X", "Y", "L", "A", "S"):
            d[k].tofile(os.path.join(outdir, f"{name}.{k}.bin"))
    with open(os.path.join(outdir, "corpus.hdr"), "w") as fh:
        fh.write("FEAT 65\nOUT 3\n")
        for name, d in split_rows.items():
            fh.write(f"N{name.upper()} {len(d['L'])}\n")
    info = {}
    for name, d in split_rows.items():
        info[name] = {
            "n": int(len(d["L"])),
            "labels": _label_hist(d["L"]),
            "algorithms": [algo_names[a] for a in sorted({int(a) for a in
                                                          d["A"]})],
        }
    return info


def audit_split(split_rows, algo_names):
    tr = {int(a) for a in split_rows["train"]["A"]}
    va = {int(a) for a in split_rows["val"]["A"]}
    te = {int(a) for a in split_rows["test"]["A"]}
    overlaps = {"test_train": sorted(te & tr), "test_val": sorted(te & va),
                "train_val": sorted(tr & va)}
    return {"disjoint": not (overlaps["test_train"] or overlaps["test_val"]),
            "overlaps": {k: [algo_names[a] for a in v]
                         for k, v in overlaps.items()}}


def write_family(fam, outroot, rows, algo_families, algo_names, source_dir,
                 content_dir, force):
    fid = FAMILIES.index(fam)
    sel = np.array([algo_families[int(a)] == fam for a in rows["A"]])
    frows = {k: v[sel] for k, v in rows.items()}
    frows, dup = dedupe(frows)
    outdir = os.path.join(outroot, f"corpus_v2_family_{fid}_{fam}")
    if os.path.isdir(outdir):
        if not force:
            raise SystemExit(f"{outdir} exists; pass --force to replace it")
        shutil.rmtree(outdir)
    os.makedirs(outdir)

    rng = np.random.default_rng(SEED + fid)
    fixed = len({int(a) for a in frows["A"]}) >= 5
    specs = make_split(frows, rng, fixed)
    entries = []
    for name, algos in specs:
        if fixed:
            split_rows = {k: subset(frows, algos[k])
                          for k in ("train", "val", "test")}
            dest = outdir
        else:
            # 2-algo family: hash-split the single remaining algorithm
            split_rows = {}
            for k in ("train", "val", "test"):
                if k == "test":
                    split_rows[k] = subset(frows, algos[k])
                elif len(algos["train"]) == 1 and algos["train"] == algos["val"]:
                    split_rows[k] = subset(frows, algos[k], hash_split=k)
                else:
                    split_rows[k] = subset(frows, algos[k])
            dest = os.path.join(outdir, "folds", name)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
        if any(len(split_rows[k]["L"]) == 0 for k in SPLITS):
            raise SystemExit(f"family {fam} {name}: empty split")
        info = write_corpus(dest, split_rows, algo_names)
        aud = audit_split(split_rows, algo_names)
        if not aud["disjoint"]:
            raise SystemExit(f"family {fam} {name}: test algorithm overlaps "
                             f"train/val: {aud['overlaps']}")
        entries.append({"name": name,
                        "path": rel(dest),
                        "assign": {k: [algo_names[a] for a in v]
                                   for k, v in algos.items()},
                        "splits": info,
                        "audit": aud})

    meta_out = {
        "family": fam, "family_id": fid, "kind": "2mc2-corpus-v2",
        "note": ("Per-family algorithm-holdout regroup of the audited 2MC1 "
                 "rows. No instances were regenerated; byte-identical rows "
                 "deduplicated. <=4-algorithm families use leave-one-algo-"
                 "out folds; for 2-algorithm families the single remaining "
                 "algorithm's rows are split 80/20 by stable row hash into "
                 "train/val (test stays algorithm-disjoint; train/val may "
                 "share instances)."),
        "seed": SEED + fid,
        "source": {
            "predicate_corpus": rel(source_dir),
            "content_corpus": rel(content_dir),
            "content_meta": rel(os.path.join(content_dir, "meta.json")),
            "content_meta_sha256": sha256(os.path.join(content_dir,
                                                      "meta.json")),
        },
        "dedupe": dup,
        "masked_coords": list(MASK),
        "generated": dt.datetime.now().isoformat(timespec="seconds"),
        "entries": entries,
    }
    with open(os.path.join(outdir, "meta.json"), "w") as fh:
        json.dump(meta_out, fh, indent=1)
        fh.write("\n")
    return meta_out


def write_pooled(outroot, metas):
    """Concatenate each family's chosen entry (fixed split or fold 0)."""
    import shutil as _sh
    outdir = os.path.join(outroot, "corpus_v2_pooled")
    if os.path.isdir(outdir):
        _sh.rmtree(outdir)
    os.makedirs(outdir)
    acc = {k: {kind: [] for kind in ("X", "Y", "L", "A", "S")}
           for k in SPLITS}
    for meta in metas:
        e = meta["entries"][0]
        src = e["path"] if os.path.isabs(e["path"]) \
            else os.path.join(REPO, e["path"])
        for k in SPLITS:
            for kind in ("X", "Y", "L", "A", "S"):
                dt = np.int32 if kind in ("L", "A", "S") else np.float64
                acc[k][kind].append(np.fromfile(
                    os.path.join(src, f"{k}.{kind}.bin"), dtype=dt))
    for k in SPLITS:
        for kind in ("X", "Y", "L", "A", "S"):
            np.concatenate(acc[k][kind]).tofile(
                os.path.join(outdir, f"{k}.{kind}.bin"))
    with open(os.path.join(outdir, "corpus.hdr"), "w") as fh:
        fh.write("FEAT 65\nOUT 3\n")
        for k in SPLITS:
            fh.write(f"N{k.upper()} {sum(len(v) for v in acc[k]['L'])}\n")
    meta = {"kind": "2mc2-corpus-v2-pooled",
            "note": ("Concatenation of each family's first v2 entry (the "
                     "fixed split, or fold 0 for <=4-algorithm families). "
                     "Test algorithms stay family-disjoint; do not treat "
                     "it as instance-disjoint across families."),
            "counts": {k: int(sum(len(v) for v in acc[k]["L"]))
                       for k in SPLITS},
            "labels": {k: np.bincount(np.concatenate(acc[k]["L"]),
                                     minlength=5).tolist()
                       for k in SPLITS},
            "algorithms": {k: len(set(np.concatenate(acc[k]["A"]).tolist()))
                           for k in SPLITS}}
    with open(os.path.join(outdir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
        fh.write("\n")
    return outdir


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default=os.path.join(
        REPO, "generation_2", "2MC", "2MC1", "corpus_create_pred"))
    ap.add_argument("--content", default=os.path.join(
        REPO, "generation_2", "2MC", "2MC1", "corpus_content"))
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--family", choices=FAMILIES)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--pooled", action="store_true",
                    help="also write corpus_v2_pooled from the first entry")
    args = ap.parse_args()
    if not args.all and not args.family:
        ap.error("choose --all or --family NAME")
    rows, _meta, algo_families, algo_names = load_union(args.source,
                                                       args.content)
    families = FAMILIES if args.all else [args.family]
    metas = []
    for fam in families:
        info = write_family(fam, args.out, rows, algo_families, algo_names,
                            args.source, args.content, args.force)
        metas.append(info)
        tot = sum(e["splits"]["test"]["n"] for e in info["entries"])
        print(f"{fam:15s} entries={len(info['entries'])} "
              f"test_rows={tot} dedupe_removed={info['dedupe']['removed']} "
              f"cross_algo={info['dedupe']['cross_algo_removed']}")
    if args.pooled:
        if len(metas) != len(FAMILIES):
            ap.error("--pooled needs all families (--all)")
        outdir = write_pooled(args.out, metas)
        print(f"pooled -> {rel(outdir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
