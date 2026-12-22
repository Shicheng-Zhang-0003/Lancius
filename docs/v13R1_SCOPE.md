# Lancius v13R1 Scope — Development Milestone, Generation 2 Models

**Status: superseded by what shipped.** v13R1 closed as the release candidate
**V1.3-RC1** (2026-12-14), whose delivered scope is the **training framework
line**, not the Generation 2 model line planned below. The Generation 2 model
work grew instead as the research track under `generation_2/` — the 2M
verifier line and the 2MC creation track (`generation_2/2MC/README.md`). This
document is retained as the planning record written at the V1.2-Stable cut;
the authoritative record of what shipped is
`docs/releases/v13R1/GITHUB_RELEASE_V1.3-RC1.md`.

**Original plan (retained for provenance).** v13R1 is the first development
milestone of the v13 series, which is dedicated to **Lancius Generation 2
Models**. It opens after the V1.2-Stable release (tag `V1.2-Stable`, version
`v1.2.0`).

This document was the binding scope for v13R1 as planned. Anything listed for
v13R1 elsewhere is stale unless the release notes say otherwise.

## v13 mandate

The v12 cycle proved Lancius can compute honestly and that the sources are
portable across compilers and architectures (GCC 13/14/15, Clang 18,
aarch64, 32-bit x86; strict `-Werror` compile clean). v13 applies that same
gate discipline to a new model line: **Generation 2 Models**.

Target: build bounded mathematical components under the v12 parameter budget
discipline, but as Generation 2 multi-expert verifier architectures, trained
and evaluated with exact computation, checkable derivations, and deterministic
execution. No language generation is shipped in this line: these models score
and verify, they do not produce natural-language solutions.

## What changes in v13

- New model line: Generation 2 Models (multi-expert verifier
  architectures), distinct from the v12 I6/I7 compact verifiers.
- Same gate discipline: `make check`, `make check-long`,
  `make check-sanitizers`, `make check-ubstrict`, `make check-physics`,
  `make check-mutation`, external oracle against NumPy / PyTorch / closed
  form.
- Cross-compiler / cross-architecture baseline carried forward: strict
  compile clean on GCC 13/14/15 and Clang 18; aarch64 cross build;
  32-bit x86 (`-m32`) compile-clean.

## What does NOT change in v13

- The v2 model format and stable C ABI are unchanged from V1.2-Stable.
  Gen 2 weights are distributed as GitHub release assets, never committed
  to the tree.
- Version identity: `LANCIUS_VERSION_STRING "v1.2.0"`, phase `Stable`,
  public `V1.2-Stable` remain the released identity until a v13 release is
  cut. (Superseded as planned: the released identity is now `v1.3.0-rc1` /
  `V1.3-RC1`.)
- No new operators, subsystems, training features, or format changes
  beyond what Generation 2 Models requires; all additive.

## Boundaries (per KNOWN_LIMITATIONS.md)

- CPU-only, static graphs, no dynamic shapes; Linux/POSIX target.
- OpenMP is a hard build dependency.
- No runtime CPU dispatch; `-mavx2 -mfma` targets AVX2 hardware.
- GPU, distributed execution, and language generation remain out of scope.

## Milestone progression

```text
v12S (V1.2-Stable, released) → v13R1 (shipped as V1.3-RC1) → v13R2 → v13R3 → v13S
```

v13R1 is R1: new subsystems begin becoming independent. v13R3 freezes and
hardens; v13S (public `V1.3`) ships as the next stable release candidate.