# LeadOptimizer progress

## Product

Build a single-run GPU CLI for lead optimization from a receptor PDB, one posed
ligand SDF and a constraints YAML. Use RDKit, ankyra, FastMapper and cuFEP.
Require parent-relative RBFE improvement for promotion and seed-relative
improvement plus all final constraints for the cross-generation shortlist.
Dock every valid generated proposal, stopping generation at the global
evaluation budget. Write all, selected and FEP-executed CSVs per generation.

## Current Status

The [implementation plan](docs/plans/2026-12-27-lead-optimization.md) is complete
for local GPU builds. The three-input Docker entrypoint exercised TYK2 on
eight GPUs. One run completed an edge and returned identical JSON on resume.
An independent two-generation run produced 24 proposals and two QC-passing
production edges. One off-range parent was promoted. No final hits qualified.
The current [image](docs/engine-contracts.md) replayed both generations without
new MD. Native preflight validated a separate two-edge intermediate route.
All four FLOWR.ROOT modes ran on CUDA. Hybrid mode docked 24 proposals and
stopped at the configured time budget before MD.

The CPU suite passed 461 tests. It covers cycle quarantine, an independent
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

### 2026-12-27 — Complete one real offline Docker search

Verified [one full TYK2 edge](docs/engine-contracts.md) using three inputs
and no external services. The [replay test](tests/integration/test_replay.py)
reproduced all original CSV fields, with extra raw scores for rejected
poses. This covers one generation and one edge, not a large GPU search.

### 2026-12-27 — Verify the native handoff on CUDA

The [draft](https://github.com/ytworks/LeadOptimizer/pull/2) now separates raw
pose scores from accepted scores, preserves partial-generation reports and
bounds verification closures across parents. The [readback](tests/integration/test_replay.py)
checks recorded poses and edge identity without spending another GPU edge.

### 2026-12-27 — Exercise leadopt run with three inputs

Added a [Docker integration test](tests/integration/test_gpu_run.py) to the
[draft](https://github.com/ytworks/LeadOptimizer/pull/2). The one-edge budget
limits cost while preserving both legs and adaptive sampling. The runtime
reserves time to stop cuFEP and MPS before charging an edge.

### 2026-12-27 — Connect the runtime and Docker entrypoint

Expanded the [plan](docs/plans/2026-12-27-lead-optimization.md) to distinguish
Docker input checks and offline replay from native CUDA execution.

### 2026-12-27 — Verify selection and CSV output

[Draft PR](https://github.com/ytworks/LeadOptimizer/pull/2) checks the latest
seed-relative evidence while keeping historical template flags. CPU replay
of existing cuFEP TYK2 and A2A summaries accepted 36 of 43 edges, excluded
six using another backend and held one for low sample count.

### 2026-12-27 — Dock all generated proposals and report each generation

Updated the [plan](docs/plans/2026-12-27-lead-optimization.md) after user feedback.
Target up to 30,000 new proposals per generation across all parents.
The 128 limit now sizes a docking batch. Each control, intermediate and
retry counts toward the 200,000 total, including the last partial batch.
