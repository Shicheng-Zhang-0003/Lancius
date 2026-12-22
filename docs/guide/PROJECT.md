# Project: roadmap, security, license

Where the project is going and the non-technical contracts.

> Part of the V1.3-RC1 documentation set. The hub is the repository [README](../../README.md);
> the binding contract remains [KNOWN_LIMITATIONS.md](../../KNOWN_LIMITATIONS.md).

## Roadmap

Lancius is currently in the v13 development cycle.

The internal milestone progression is:

```text
S → R1 → R2 → R3 → S
```

For public GitHub releases, internal milestones are mapped as follows:

| Internal Milestone | Public Release       | Purpose                              |
|--------------------|----------------------|--------------------------------------|
| `v11A1`            | `V1.1-AlphaRC1`      | Foundation and runtime error contracts |
| `v11A2`            | `V1.1-AlphaRC2`      | Transformer runtime usability        |
| `v11A3`            | `V1.1-AlphaRC3`      | Freeze, hardening, and bug hunting   |
| `v11S`             | `V1.1`               | Stable release                       |
| `v12R1`            | `V1.2RC1`            | Previous development milestone: hardening plus numerical correctness |
| `v12R2`            | `V1.2RC3`            | Base development milestone (R2 phase: mute mathematician learns) |
| `v12R2.1`          | `V1.2RC3.1`          | First point release: model/dataset/fabric iterations; I3 + I4 assets |
| `v12R2.2`          | `V1.2RC3.2`          | Second point release: I6 verifier lands, I5 rules engine |
| `v12R2.3`          | `V1.2-RC3.3`          | Historical point release: corpus label-noise floor removed; prior I6 metric headline withdrawn after audit |
| `v12R2.4`          | `V1.2-RC3.4`          | Final point release: compact I6 family experts, corrected trainer numerics, 150-algorithm expanded stress bundle |
| `v12R2` (1.2.0)    | `V1.2-Stable`         | **Stable release:** consolidates the V1.2-RC3.x line and hardens cross-compiler / cross-architecture builds |
| `v13R1`            | `V1.3-RC1`           | **Current development milestone:** the training framework (Generation 2 model work grows as the research track under `generation_2/`) |

### Current Milestone

This release is:

```text
V1.3-RC1  (internal line v13R1, version v1.3.0-rc1)
```

Its theme is:

> V1.3 adds the other half: a training framework that can build a small
> language model, train it with sparse targets, sample from it through a KV
> cache, judge what it produced, and optimize it with policy objectives — on
> CPU, in plain C, with every capability behind a standing gate. Everything is
> additive on the V1.2-Stable model format and ABI.

Stable baseline: V1.2-Stable. Previous development milestone: v12R2.

### Next Milestone

The next steps on the v13 progression (`S → R1 → R2 → R3 → S`) are the RC2/RC3
hardening milestones toward `v13S` (public `V1.3`). The Generation 2 model
line continues as the research track under `generation_2/` — the 2M verifier
line and the 2MC creation track, `generation_2/2MC/README.md` — trained and
evaluated under the same gate discipline.

### Stable Release

`V1.2-Stable` **is** the stable release of the 1.2 cycle. It supersedes
`V1.1-Stable` while keeping the v2 model format and stable C ABI compatible.
The next stable release will be `v13S` (public `V1.3`), cut after the v13
cycle completes its hardening gate.

## Security

Lancius `v13R1` is a release candidate, not a hardened stable release.
Report issues privately before public disclosure; treat untrusted model
files as untrusted input (CRC is integrity, not trust). The policy lives
in **`SECURITY.md`** — stated there, not repeated here. The current release
is `V1.3-RC1`; the stable baseline is `V1.2-Stable`.

## License

Lancius is free software.

This project is licensed under the **GNU General Public License v3.0**.

SPDX-License-Identifier: `GPL-3.0-or-later`

This program is free software: you can redistribute it and/or modify it
under the terms of the GNU General Public License as published by the Free
Software Foundation, either version 3 of the License, or, at your option,
any later version.

This program is distributed in the hope that it will be useful, but WITHOUT
ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for
more details.

You should have received a copy of the GNU General Public License along with
this program. If not, see:

<https://www.gnu.org/licenses/gpl-3.0.html>

### Source Availability

Under GPLv3, if you distribute binaries built from this project, you must
also provide recipients with access to the complete corresponding source
code under the same license terms.

For this repository, the corresponding source code is the complete contents
of the source tree used to build the distributed binaries.

<!-- README_END -->
