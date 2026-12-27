# LeadOptimizer progress

## Product

Build a single-run GPU CLI for lead optimization from a receptor PDB, one posed
ligand SDF and a constraints YAML. Use RDKit, ankyra, FastMapper and cuFEP.
Require parent-relative RBFE improvement for promotion and seed-relative
improvement plus all final constraints for the cross-generation shortlist.
Screen generated proposals before docking and dock only survivors. Stop
generation at the global evaluation budget. Write all, selected and
FEP-executed CSVs per generation, retaining every screened proposal and reason.

## Current Status

[PR #2 fixes](docs/plans/2026-12-27-pr2-review.md) address all 21 inline findings
against f727569. Both RDKit stereo modes passed 674 local CPU tests each, with
five skips for CUDA or complete GPU recordings. The Docker tools stage passed
an offline TYK2 preview and resume with identical JSON. These fixes have not
been run on GPUs or at 30,000 proposals. No new MD was performed for this review.

[Pre-docking screening](docs/plans/2026-12-27-predock-screening.md) is enabled
by default. Candidate and intermediate rejections never start docking or MD.
Verified with CPU tests, a 12-proposal TYK2 preview, mocked engine calls and
legacy benchmark replay. This change has not been run on GPUs.

The [follow-up review](docs/plans/2026-12-27-implementation-review.md) is complete.
The one-GPU check used four TYK2 proposals and a parent control. The accepted
pose retained its six-atom ring at 0.0237 Å RMSD after FastMapper export.
The reviewed code passed the two-generation Docker replay without new MD.

The [implementation plan](docs/plans/2026-12-27-lead-optimization.md) is complete
for local GPU builds. The three-input Docker entrypoint exercised TYK2 on
eight GPUs. One run completed an edge and returned identical JSON on resume.
An independent two-generation run produced 24 proposals and two QC-passing
production edges. One off-range parent was promoted. No final hits qualified.
The current [image](docs/engine-contracts.md) replayed both generations without
new MD. Native preflight validated a separate two-edge intermediate route.
All four FLOWR.ROOT modes ran on CUDA. Hybrid mode docked 24 proposals and
stopped at the configured time budget before MD.

Before PR review, the CPU suite passed 599 tests. It covers cycle quarantine, an independent
verification edge, sparse generator recovery and parallel CSV equivalence.
The 1/2/4 GPU docking pilot compared 512 proposals per layout. The user
requested small development tests. We stopped the optional 30,000-candidate
trial after two complete batches, retaining the production YAML limits.
The image fixes a reproducible 64 KiB SDF read error. Both original affected
files and a minimal two-record fixture passed the corrected reader.

No full-scale six-generation search or independent multi-network RBFE
layout comparison was performed. The [release checks](docs/release.md)
generated an SPDX inventory and checked 13 license and notice files.
The registry image has not been published. Model redistribution remains
unverified. The [CI workflow](.github/workflows/ci.yml) checks CPU contracts.

## Change Log

### 2026-12-27 — Address all 21 PR review findings

The [review fixes](docs/plans/2026-12-27-pr2-review.md) preserve stereo and
attachment sites, check composite cycles, avoid repeat work and allow bounded
CPU analysis after a timeout. Updated screening, ring sampling, parent selection,
CPU allocation, runtime dependencies and CSV reuse. Production MD settings remain unchanged.

### 2026-12-27 — Start the PR review fixes

[Plan](docs/plans/2026-12-27-pr2-review.md) covers stereochemistry, cycle QC,
recovery, search quality, budgeting, packaging and output costs.

### 2026-12-27 — Exclude screened molecules from docking

Completed [screening](docs/plans/2026-12-27-predock-screening.md). Preserve
original proposal IDs and per-rule reasons in CSV. Keep only admitted IDs in
the execution ledger across retries and release empty batches with controls.
The CPU suite passed 599 tests with four environment-specific skips.

### 2026-12-27 — Start screening before docking

The [screening plan](docs/plans/2026-12-27-predock-screening.md) keeps rejected
proposals visible while reserving GPU work for eligible inputs.

### 2026-12-27 — Verify fixed cores and correct accounting and QC

The [review](docs/plans/2026-12-27-implementation-review.md) fixed symmetric
ring ordering, partial stereochemistry, bridge allocation, protocol checks,
FEP admission records, recovery and budget enforcement. Separate CSVs record
excluded scaffold edits. The Docker checks mounted the reviewed source
read-only over the existing image. No new MD or full-scale campaign ran.

### 2026-12-27 — Review the implementation against the agreed search behavior

Started a [small-fixture review](docs/plans/2026-12-27-implementation-review.md)
to check edge cases and interactions across the engine boundaries.

### 2026-12-27 — Finish integration and keep development runs small

Completed the [implementation](docs/plans/2026-12-27-lead-optimization.md)
with a checked SDF reader, independent cycle rechecks and resume coverage.
The [docking harness](docs/gpu-benchmarks.md) now defaults to at most 128
proposals per layout. The 12-proposal smoke test preserves MD settings.

### 2026-12-27 — Complete a two-generation search and verify its outputs

[Both TYK2 edges](docs/engine-contracts.md) passed QC. The second candidate
lost affinity against its actual generating parent. The offline replay
checked both generations without repeating docking or MD. The build produced
an SPDX inventory and checked 13 license and notice files.

### 2026-12-27 — Check the intermediate route and retain the original decision

Extended the [evidence tests](docs/engine-contracts.md) for two generations
and a two-edge intermediate route. Generation exports preserve the original
promotion estimate and the route used to evaluate the endpoint.

### 2026-12-27 — Start remaining GPU and release checks

Extended the [active plan](docs/plans/2026-12-27-lead-optimization.md) for
multi-generation validation, docking at scale, optional generation and
release checks. Keep GPU validation separate from distribution.
