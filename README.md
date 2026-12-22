# Lancius V1.3-RC1

> **Public release:** `V1.3-RC1` (GitHub tag `V1.3-RC1`)
> **Internal line:** `v13R1` (`LANCIUS_VERSION_STRING` is `v1.3.0-rc1`)
> **Status:** Release candidate for the training framework line. The v2 model format and the stable C ABI are unchanged from V1.2-Stable; every addition is additive.

Lancius is a lightweight C machine-learning compiler and runtime focused on
bare-metal inference, static graph execution, memory planning, and low-level
runtime control - with a complete small-model training framework on top.

> **New here?** [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md) is the canonical
> guide to how a model is defined, processed, executed, trained and proved
> correct, stage by stage.

## Start here

| If you want to... | Go to |
|---|---|
| Build the tree and run the gates | [`docs/guide/BUILD_AND_VALIDATION.md`](docs/guide/BUILD_AND_VALIDATION.md) |
| See what is supported today (and what is not) | [`docs/guide/FEATURES.md`](docs/guide/FEATURES.md) |
| Load/save models, convert ONNX | [`docs/guide/FORMAT_AND_INTEROP.md`](docs/guide/FORMAT_AND_INTEROP.md) |
| Understand the release history | [`docs/guide/RELEASE_HISTORY.md`](docs/guide/RELEASE_HISTORY.md) |
| Roadmap, security policy, license | [`docs/guide/PROJECT.md`](docs/guide/PROJECT.md) |
| **Train** a model (SFT, GRPO, PPO, DPO) | [`docs/TRAINING_FRAMEWORK.md`](docs/TRAINING_FRAMEWORK.md) |
| Follow the Generation 2 research line (verifier + creation models) | [`generation_2/2MC/README.md`](generation_2/2MC/README.md) |
| Understand the pipeline end to end | [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md) |
| Check the binding boundaries | [`KNOWN_LIMITATIONS.md`](KNOWN_LIMITATIONS.md) |
| Read the release notes | [`docs/releases/v13R1/GITHUB_RELEASE_V1.3-RC1.md`](docs/releases/v13R1/GITHUB_RELEASE_V1.3-RC1.md) |
| Find any document | [`docs/INDEX.md`](docs/INDEX.md) |

<!-- SECTION:RELEASE_IDENTITY -->
## Release Identity

| Internal Version | Public Version | Release Type |
|------------------|----------------|--------------|
| `v13R1` (`v1.3.0-rc1`) | `V1.3-RC1` | **Release candidate** of the 1.3 training-framework line |

Lancius uses the following internal milestone progression:

```text
S → R1 → R2 → R3 → S
```

Where:

- `S` is a stable release
- `R1` is the first development milestone after the previous stable release
- `R2` is the second development milestone, where new subsystems begin becoming independent
- `R3` is the freeze, hardening, and bug-hunting milestone
- the next `S` is the stable release candidate

`v13R1` opens the v13 series (Lancius Generation 2 Models) and this release candidate carries the training framework line: sparse-target LM training, decoding and sampling, policy optimization, dynamic shapes, distributed execution, serving, and the supporting precision/interop/observability subsystems. It is built on the `V1.2-Stable` baseline.

> This is a release candidate.
> The v2 model format and the stable C ABI are unchanged since `V1.1-Stable`;
> v2 models written by `v11S` and later load unchanged.

**RC3.x model line (starts at `V1.2-RC3.1`; final point `V1.2-RC3.4`).**
The RC3.x point releases updated model, dataset, and training/runtime
behavior. RC3.4 corrected training losses, clipping, and numerical edge cases
in `src/` without a model-format or stable-API break. `V1.2-Stable` includes
those corrections. Per-release asset provenance lives in `MANIFEST.md` and
the notes under `docs/releases/v12R2/`; the consolidated history is
`CHANGELOG.md`.

<!-- SECTION:DOCUMENTATION -->
## Documentation

Each document owns one thing; the consolidated map is
[`docs/INDEX.md`](docs/INDEX.md). Start there, then follow pointers:

- `docs/INDEX.md` — **entry point**: every document, its owner, and reading paths
- `STATUS.md` — current release status and the live gate matrix
- `CHANGELOG.md` — per-batch fix history (the only fix list)
- `KNOWN_LIMITATIONS.md` — binding boundaries (the only contract)
- `MANIFEST.md` — compatibility contract (the only compat statement)
- `docs/releases/v12R2/GITHUB_RELEASE_V1.2-Stable.md` — **V1.2-Stable
  release notes** (the canonical stable record)
- `I6_TRAINING_STATUS.md` — historical I6 training record (RC3.x)
- `generation_1/I6/README.md` — I6 model card, architecture, corpus,
  training and evaluation instructions
- `generation_1/I7/README.md` — I7 wide verifier configuration
- `generation_2/2MC/README.md` — the Generation 2 creation track (the 2M
  verifier line and the 2MC creation models; research status, corpora, gates)
- `docs/DESPOT_TRUTH_V2.md` — audit proofs incl. V3/V4/V5/V6/V7 addenda
- `docs/ARCHITECTURE.md` — subsystem contracts, invariants, portability
- `docs/HOW_IT_WORKS.md` — end-to-end pipeline guide
- `docs/v12R2_SCOPE.md` — completed R2 scope (delivered as V1.2-Stable)
- `docs/releases/v12R1/GITHUB_RELEASE_v12R1.md` — v12R1 release notes
- `docs/releases/v11S/GITHUB_RELEASE_v11S.md` — V1.1-Stable release notes
- `docs/releases/v10S/RELEASE_NOTES_v10S.md` — historical v10S notes
- `docs/releases/v12R2/GITHUB_RELEASE_V1.2-RC3.4.md` — final RC3.x point
  release notes; `GITHUB_RELEASE_V1.2-RC3.3.md`,
  `GITHUB_RELEASE_V1.2-RC3.2.md` and
  `GITHUB_RELEASE_V1.2-RC3.1.md` are the previous points, and
  `GITHUB_RELEASE_V1.2-RC3.md` is the base. Trained models are distributed
  through the GitHub release pages where attached; `*.lancius` is gitignored,
  and generated corpora/checkpoint trees under `generation_1/I7/` are ignored
  in-tree
- `docs/v11A3_SCOPE.md`, `docs/v11A2_SCOPE.md`, `docs/v11A1_SCOPE.md` — frozen history
- `docs/v11A1_MODEL_FORMAT.md`, `docs/v11A1_OPS.md` — historical direction
  (bannered as superseded; do not quote for current behavior)
- `SECURITY.md` — security reporting policy

> Historical files (`v11A*`, `v10S`, RC3.x notes) describe their own
> milestones, not V1.2-Stable. Quoting them for current behavior is a
> documentation bug — report it.
- `docs/guide/` - README split by category: build and validation, features
  and limitations, format and interoperability, release history, project
  contracts (roadmap/security/license).
