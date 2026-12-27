# LeadOptimizer progress

## Product

Build a single-run GPU CLI for lead optimization from a receptor PDB, one posed
ligand SDF and a constraints YAML. Use RDKit, ankyra, FastMapper and cuFEP.
Require parent-relative RBFE improvement for promotion and seed-relative
improvement plus all final constraints for the cross-generation shortlist.
Dock every valid generated proposal, stopping generation at the global
evaluation budget. Write all, selected and FEP-executed CSVs per generation.

## Current Status

Started the [lead optimization plan](docs/plans/2026-12-27-lead-optimization.md).
The CPU tests use the pinned RDKit 2026.09.3 stack. TYK2 descriptors and
the final and target constraint calculations pass locally. Shared SDF
selection and the pinned FastMapper export and reload pass CPU tests.
The installed leadopt schema command validates the v1 YAML example.
FastMapper's native preparation inventory is checked against reserved edges
using simulated cuFEP systems. Native preparation, combined GPU execution
and analysis on newly computed results have not been tested.
The SQLite docking ledger and YAML quotas passed a 30,000-slot allocation
test. The network fit, promotion rules and three CSV views per generation
passed synthetic replay. All 225 local tests passed with one native GPU test
skipped. The 39 FastMapper-related tests also passed with legacy stereo.
Integrating generation, docking, native routing, MD admission and resume.
Docker Desktop is available on Apple Silicon without NVIDIA devices.
GPU verification needs a CUDA host. No image has been released.
The SessionStart command was tested in a shell, outside Claude Code.
The [CI workflow](.github/workflows/ci.yml) runs both checks on pull requests and pushes to main.

## Change Log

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

### 2026-12-27 — Audit the prepared network before any production run

Added [preparation checks](src/leadopt/adapters/cufep.py) to the
[plan](docs/plans/2026-12-27-lead-optimization.md). Tests reject substitutions,
missing checksums, non-neutral charges and inconsistent endpoint mappings.
An opt-in TYK2 test covers native preparation on CUDA hardware.

### 2026-12-27 — Preserve the selected pose through FastMapper

Tested simulated Uni-Dock2 records and direct fixed-pose edges with
FastMapper 0.2.2 and a synthetic receptor. The [draft](https://github.com/ytworks/LeadOptimizer/pull/2)
checks atom order, coordinates and IDs before exposing a bundle.

### 2026-12-27 — Pin the engine revisions and test molecular properties

Added the CPU contract job and a licensed TYK2 fixture. Nine local tests
confirm the thirteen descriptors, expected violations and interval handling.

### 2026-12-27 — Start lead optimization

Recorded the [implementation plan](docs/plans/2026-12-27-lead-optimization.md)
including the resampling reserve and independent first-generation lineages.

### 2026-12-27 — Check progress at session start and in CI

Completed the [harness plan](docs/plans/2026-12-27-development-harness.md).
The same checker warns at session start and fails CI so contributors can
correct the log before merging.

### 2026-12-27 — Start the development harness

Adopted shared instructions and a progress log so contributors, Claude Code and
Codex can resume work from the same [plan](docs/plans/2026-12-27-development-harness.md).
