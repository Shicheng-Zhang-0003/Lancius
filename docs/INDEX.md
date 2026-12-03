# Lancius Documentation Index

This is the single entry point for repository documentation. Each document
owns one subject; where two documents overlap, the "owner" below is
authoritative.

Current release: **V1.2-Stable** (2026-12-02).

## Start here

| Document | Owns | Audience |
|---|---|---|
| [`../README.md`](../README.md) | Project overview, quick start, build, validation commands | Everyone |
| [`HOW_IT_WORKS.md`](HOW_IT_WORKS.md) | The pipeline end to end: build, validate, schedule, plan, execute, train, prove | New contributors |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Subsystem contracts, invariants, portability model | Contributors |

## Release and status

| Document | Owns |
|---|---|
| [`../STATUS.md`](../STATUS.md) | Live status of the current release and the gate matrix |
| [`../CHANGELOG.md`](../CHANGELOG.md) | Per-release and per-batch fix history (the only fix list) |
| [`../MANIFEST.md`](../MANIFEST.md) | Compatibility contract and release assets |
| [`../KNOWN_LIMITATIONS.md`](../KNOWN_LIMITATIONS.md) | Binding boundaries (the only contract of what is not supported) |
| [`releases/v12R2/GITHUB_RELEASE_V1.2-Stable.md`](releases/v12R2/GITHUB_RELEASE_V1.2-Stable.md) | V1.2-Stable release notes |
| [`releases/v12R2/`](releases/v12R2/) | Historical V1.2-RC point-release notes |
| [`releases/v12R1/GITHUB_RELEASE_v12R1.md`](releases/v12R1/GITHUB_RELEASE_v12R1.md) | v12R1 development release notes |
| [`releases/v11S/GITHUB_RELEASE_v11S.md`](releases/v11S/GITHUB_RELEASE_v11S.md) | V1.1-Stable release notes |
| [`releases/v10S/RELEASE_NOTES_v10S.md`](releases/v10S/RELEASE_NOTES_v10S.md) | Historical v10S notes |

## Proof and audit

| Document | Owns |
|---|---|
| [`DESPOT_TRUTH_V2.md`](DESPOT_TRUTH_V2.md) | The audit ledger: every defect, fix and independent re-proof through V10, plus the V7 gate-integrity work |
| [`../SECURITY.md`](../SECURITY.md) | Reporting policy and the enforced trust model |

The executable form of the audit is the gate suite itself: `make check`,
`make check-long`, `make check-sanitizers`, `make check-ubstrict`,
`make check-oracle`, `make check-physics` and `make check-mutation`. The V1.2
release report is in `STATUS.md` and the release notes above.

## Models and training

| Document | Owns |
|---|---|
| [`../generation_1/I6/README.md`](../generation_1/I6/README.md) | I6 compact verifier model card, corpus, training, evaluation |
| [`../generation_1/I7/README.md`](../generation_1/I7/README.md) | I7 wide verifier configuration and scope |
| [`../I6_TRAINING_STATUS.md`](../I6_TRAINING_STATUS.md) | Historical I6 training record (RC3.x) |

These verifiers classify checker-derived semantic features. They do not parse
natural-language questions and do not claim general math-solving accuracy.

## Scope and design history

These documents are retained for provenance. They describe completed
milestones and are **not** statements about current behaviour.

| Document | State |
|---|---|
| [`v12R2_SCOPE.md`](v12R2_SCOPE.md) | Completed R2 scope; delivered as V1.2-Stable |
| [`v11A3_SCOPE.md`](v11A3_SCOPE.md), [`v11A2_SCOPE.md`](v11A2_SCOPE.md), [`v11A1_SCOPE.md`](v11A1_SCOPE.md) | Frozen v11A milestones |
| [`v11A1_OPS.md`](v11A1_OPS.md) | Historical operator matrix |
| [`v11A1_MODEL_FORMAT.md`](v11A1_MODEL_FORMAT.md) | Historical format direction; current format is in `MANIFEST.md` |

## Process

| Document | Owns |
|---|---|
| [`../CONTRIBUTING.md`](../CONTRIBUTING.md) | Code style, proof requirements, review and validation |
| [`../SECURITY.md`](../SECURITY.md) | Vulnerability reporting, supported branch, trust model |

## Reading paths

- **Evaluate the project.** `README.md` → `STATUS.md` →
  `releases/v12R2/GITHUB_RELEASE_V1.2-Stable.md` → `KNOWN_LIMITATIONS.md`.
- **Use the API.** `README.md` § Model Format and § Building →
  `MANIFEST.md` → `include/lancius/lancius_stable_api.h`.
- **Contribute.** `HOW_IT_WORKS.md` → `ARCHITECTURE.md` →
  `CONTRIBUTING.md` → the relevant audit in `DESPOT_TRUTH_V2.md`.
- **Reproduce the verification.** `README.md` § Validation →
  `STATUS.md` § Validation batch.
