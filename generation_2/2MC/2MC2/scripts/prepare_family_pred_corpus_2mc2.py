#!/usr/bin/env python3
"""Prepare per-family predicate corpora for 2MC2 (slice of the 2MC1 corpus).

This is the *fallback* P1 path documented in README.md: it does not
regenerate instances or repair splits, it slices the already-audited
2MC1 predicate corpus (`corpus_create_pred`, FEAT 65 -> OUT 3) by I7
family.  Use `--family` to write one family or `--all` for every family.

For each family it writes:
  generation_2/2MC/2MC2/corpus_family_<id>_<name>/
    corpus.hdr
    {train,val,test}.X.bin   # content rows, coords 53/57/61 zeroed
    {train,val,test}.Y.bin   # [final_exact, any_wrong, local_exact]
    {train,val,test}.L.bin   # I6 label (0..4) from corpus_content
    {train,val,test}.A.bin   # algorithm index from corpus_content
    {train,val,test}.S.bin   # row code from corpus_content
    meta.json                # provenance, counts, labels, algo disjointness

The script refuses to overwrite an existing family directory unless
--force is passed.  It validates the invariants the trainer depends on:
masked predicate coords are zero in X, Y equals the source Y rows, and
no test algorithm appears in train/val.

Usage:
  python3 .../prepare_family_pred_corpus_2mc2.py --all
  python3 .../prepare_family_pred_corpus_2mc2.py --family algebra --force
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DEFAULT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(OUT_DEFAULT)))

FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
            "probability", "combinatorics", "geometry", "logic"]
MASK = (53, 57, 61)
SPLITS = ("train", "val", "test")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: str) -> str:
    return os.path.relpath(path, REPO)


def load_source(source: str, content: str):
    meta = json.load(open(os.path.join(content, "meta.json")))
    algo_families = meta["algo_families"]
    algo_names = meta["algo_names"]
    out = {}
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
            raise SystemExit(f"split {split}: row count mismatch "
                             f"{len(X)}/{len(Y)}/{len(L)}/{len(A)}/{len(S)}")
        if np.any(X[:, list(MASK)] != 0.0):
            raise SystemExit(f"split {split}: masked coords are not zero")
        out[split] = (X, Y, L, A, S)
    return out, meta, algo_families, algo_names


def write_family(fam: str, outdir: str, src, meta, algo_families, algo_names,
                 source_dir: str, content_dir: str, force: bool,
                 require_test: bool) -> dict | None:
    fid = FAMILIES.index(fam)

    # Filter every split in memory first so an unusable family never leaves
    # a partial directory behind and an existing directory is only replaced
    # once validation has passed.
    slices = {}
    for split in SPLITS:
        X, Y, L, A, S = (a.copy() for a in src[split])
        keep = np.array([algo_families[int(a)] == fam for a in A])
        X, Y, L, A, S = X[keep], Y[keep], L[keep], A[keep], S[keep]
        if len(X) == 0:
            if split == "test" and not require_test:
                return None
            raise SystemExit(f"family {fam}: split {split} is empty")
        slices[split] = (X, Y, L, A, S)
    counts, labels, algos = {}, {}, {}
    train_algos = set()
    for split in SPLITS:
        _X, _Y, L, A, _S = slices[split]
        counts[split] = int(len(L))
        labels[split] = np.bincount(L, minlength=5).tolist()
        uniq = sorted({int(a) for a in A})
        algos[split] = [algo_names[a] for a in uniq]
        if split == "test":
            test_algos = set(uniq)
        else:
            train_algos |= set(uniq)
    disjoint = not (test_algos & train_algos)
    if not disjoint:
        raise SystemExit(f"family {fam}: test algorithm overlaps train/val")

    if os.path.isdir(outdir):
        if not force:
            raise SystemExit(f"{outdir} exists; pass --force to replace it")
        shutil.rmtree(outdir)
    os.makedirs(outdir)
    for split in SPLITS:
        X, Y, L, A, S = slices[split]
        X.tofile(os.path.join(outdir, f"{split}.X.bin"))
        Y.tofile(os.path.join(outdir, f"{split}.Y.bin"))
        L.tofile(os.path.join(outdir, f"{split}.L.bin"))
        A.tofile(os.path.join(outdir, f"{split}.A.bin"))
        S.tofile(os.path.join(outdir, f"{split}.S.bin"))

    with open(os.path.join(outdir, "corpus.hdr"), "w") as fh:
        fh.write("FEAT 65\nOUT 3\n")
        fh.write(f"NTRAIN {counts['train']}\nNVAL {counts['val']}\n"
                 f"NTEST {counts['test']}\n")

    meta_out = {
        "family": fam,
        "family_id": fid,
        "kind": "2mc1-corpus-slice",
        "note": ("Byte-slice of the audited 2MC1 predicate corpus. This is the "
                 "P1 fallback, not regenerated corpus v2: it does not fix the "
                 "thin/absent held-out families or add per-family splits."),
        "source": {
            "predicate_corpus": rel(source_dir),
            "content_corpus": rel(content_dir),
            "content_meta": rel(os.path.join(content_dir, "meta.json")),
            "content_meta_sha256": sha256(os.path.join(content_dir, "meta.json")),
        },
        "counts": counts,
        "labels": labels,
        "algorithms": algos,
        "test_algorithms_disjoint": disjoint,
        "masked_coords": list(MASK),
        "generated": dt.datetime.now().isoformat(timespec="seconds"),
        "source_sha256": {
            split: {kind: sha256(os.path.join(source_dir, f"{split}.{kind}.bin"))
                    for kind in ("X", "Y")}
            for split in SPLITS
        },
    }
    with open(os.path.join(outdir, "meta.json"), "w") as fh:
        json.dump(meta_out, fh, indent=1)
        fh.write("\n")
    return meta_out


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
    args = ap.parse_args()
    if not args.all and not args.family:
        ap.error("choose --all or --family NAME")

    src, meta, algo_families, algo_names = load_source(args.source, args.content)
    families = FAMILIES if args.all else [args.family]
    skipped = []
    for fam in families:
        outdir = os.path.join(args.out, f"corpus_family_{FAMILIES.index(fam)}_{fam}")
        info = write_family(fam, outdir, src, meta, algo_families, algo_names,
                            args.source, args.content, args.force,
                            require_test=not args.all)
        if info is None:
            skipped.append(fam)
            print(f"{fam:16s} skipped: no held-out test rows "
                  f"(needs leave-one-algo-out split)")
            continue
        print(f"{fam:16s} -> {rel(outdir)}  "
              f"train/val/test={info['counts']['train']}/"
              f"{info['counts']['val']}/{info['counts']['test']}  "
              f"tests={len(info['algorithms']['test'])} algos")
    if skipped:
        print(f"skipped (no test split): {', '.join(skipped)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
