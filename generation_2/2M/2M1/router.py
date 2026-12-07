#!/usr/bin/env python3
"""
2M1 router: problem domain -> Lancius verifier family + clone selection.

Maps a math problem's domain to one of the 8 I7 families, then selects that
family's 8 clones for ensemble voting. If the domain is ambiguous, runs all
8 families (64 clones) and picks the family with the strongest |verdict|.

Usage:
    python3 generation_2/2M/2M1/router.py "solve x^2 + 5x + 6 = 0"
    python3 generation_2/2M/2M1/router.py --matrix  # test all domains
"""

from __future__ import annotations

import os
import sys
from typing import Optional

# Reuse the bridge's model paths and family list.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bridge import MODELS_DIR, FAMILIES, FAM_ID, ensemble, verifier_path  # noqa: E402

# Domain keyword -> family mapping.
DOMAIN_TO_FAMILY = {
    # algebra
    "solve": "algebra", "equation": "algebra", "simplify": "algebra",
    "factor": "algebra", "expand": "algebra", "polynomial": "algebra",
    "linear": "algebra", "quadratic": "algebra", "system": "algebra",
    # calculus
    "derivative": "calculus", "integral": "calculus", "limit": "calculus",
    "differentiate": "calculus", "integrate": "calculus", "series": "calculus",
    # combinatorics
    "count": "combinatorics", "permute": "combinatorics", "combine": "combinatorics",
    "combin": "combinatorics", "arrange": "combinatorics", "choose": "combinatorics",
    # geometry
    "area": "geometry", "volume": "geometry", "angle": "geometry",
    "triangle": "geometry", "circle": "geometry", "shape": "geometry",
    "coordinate": "geometry", "distance": "geometry", "perimeter": "geometry",
    # linear algebra
    "matrix": "linear_algebra", "vector": "linear_algebra",
    "linear system": "linear_algebra", "eigen": "linear_algebra",
    "determinant": "linear_algebra", "rank": "linear_algebra",
    # logic
    "proof": "logic", "iff": "logic", "contradiction": "logic",
    "implies": "logic", "proposition": "logic", "theorem": "logic",
    "valid": "logic", "sound": "logic",
    # number theory
    "prime": "number_theory", "gcd": "number_theory", "mod": "number_theory",
    "divisib": "number_theory", "divisor": "number_theory", "factoriz": "number_theory",
    "congru": "number_theory", "remainder": "number_theory",
    # probability
    "chance": "probability", "probability": "probability",
    "distribution": "probability", "expectation": "probability",
    "random": "probability", "expected": "probability", "variance": "probability",
}


def classify_domain(problem: str) -> tuple[str, list[str]]:
    """Return (family, matched_keywords) for a problem text.

    If no keyword matches, returns ("algebra", []) as a safe default
    (algebra is the most general verifier family).
    """
    text = problem.lower()
    matches: dict[str, list[str]] = {}
    for keyword, family in DOMAIN_TO_FAMILY.items():
        if keyword in text:
            matches.setdefault(family, []).append(keyword)
    if not matches:
        return "algebra", []
    # Pick the family with the most keyword matches; ties broken by FAMILIES order.
    best_family = max(FAMILIES, key=lambda f: (len(matches.get(f, [])), -FAM_ID[f]))
    return best_family, matches.get(best_family, [])


def route(problem: str, all_families: bool = False) -> dict:
    """Route a problem to verifier(s).

    Returns a dict with:
      - family: chosen family (or None if all_families)
      - keywords: matched keywords
      - models: list of model paths to run
    """
    family, keywords = classify_domain(problem)
    if all_families:
        models = [verifier_path(f, n) for f in FAMILIES for n in range(1, 9)]
        return {"family": None, "keywords": keywords, "models": models,
                "all_families": True}
    models = [verifier_path(family, n) for n in range(1, 9)]
    return {"family": family, "keywords": keywords, "models": models,
            "all_families": False}


def model_exists(family: str, clone: int) -> bool:
    return os.path.isfile(verifier_path(family, clone))


def verify_inventory() -> dict[str, int]:
    """Count present clones per family."""
    return {f: sum(1 for n in range(1, 9) if model_exists(f, n))
            for f in FAMILIES}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="2M1 router: domain -> verifier family")
    ap.add_argument("problem", nargs="?", help="Math problem to classify")
    ap.add_argument("--matrix", action="store_true",
                    help="Print the keyword->family matrix")
    ap.add_argument("--inventory", action="store_true",
                    help="Check which clones are present in models/")
    args = ap.parse_args()

    if args.matrix:
        print("Domain keyword -> verifier family:")
        for kw, fam in sorted(DOMAIN_TO_FAMILY.items(), key=lambda kv: kv[1]):
            print(f"  {kw!r:24s} -> {fam}")
        return 0

    if args.inventory:
        inv = verify_inventory()
        total = sum(inv.values())
        print("Cloned I7 verifier inventory (models/):")
        for f in FAMILIES:
            print(f"  {f:18s} {inv[f]}/8 clones")
        print(f"  {'TOTAL':18s} {total}/64 clones")
        return 0

    if not args.problem:
        ap.print_help()
        return 1

    result = route(args.problem)
    print(f"Problem: {args.problem}")
    print(f"Router family: {result['family']}")
    print(f"Matched keywords: {result['keywords']}")
    print(f"Models to run: {len(result['models'])}")
    for m in result["models"]:
        print(f"  {os.path.basename(m)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
