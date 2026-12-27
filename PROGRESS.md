# LeadOptimizer progress

## Product

Build a single-run GPU CLI for lead optimization from a receptor PDB, one posed
ligand SDF and a constraints YAML. Use RDKit, ankyra, FastMapper and cuFEP.
Require parent-relative RBFE improvement for promotion and seed-relative
improvement plus all final constraints for the cross-generation shortlist.
Dock every valid generated proposal, stopping generation at the global
evaluation budget. Write all, selected and FEP-executed CSVs per generation.

## Current Status

The [implementation plan](docs/plans/2026-12-27-lead-optimization.md) is active.
The run command now connects input checks, RDKit generation, template docking,
fixed-pose mapping, native preflight, MD reservation, analysis and CSV export.
The CPU suite passed over 430 contracts. The pinned TYK2 seed generated
30,000 distinct proposals across the initial and resampling quotas in a
CPU-only test. This does not measure full-scale GPU throughput.
The combined Docker entrypoint docked 12 proposals and one control on CUDA.
A read-only replay recovered all 12 raw candidate scores, nine accepted
poses and the same one-edge FastMapper input. Both native systems passed
validation. cuPotential ran both legs through analysis at the pinned
production settings. The command exited successfully with one promoted
template and no final hits. The fraction of sp3 carbons missed the lower
bound. The completed-run resume returned identical JSON without rerunning MD.
The rebuilt image verified cuPotential on all eight cards, passed 341 CPU
contracts (one optional checkout missing) and reconstructed all three
generation tables from read-only GPU evidence.
The [FLOWR.ROOT worker](docs/flowr.md), [layout measurements](docs/gpu-benchmarks.md)
and [release checks](docs/release.md) have CPU coverage. The TYK2 intermediate
test recovered the same two edges from FastMapper after a restart. An
independent two-generation run promoted one off-range parent and retained
zero final hits. The latest standard image passed replay of both generations
and an SPDX inventory check. Full model inference and large docking are in
validation.
No image has been published. The [CI workflow](.github/workflows/ci.yml)
covers the development harness and CPU contracts.

## Change Log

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
