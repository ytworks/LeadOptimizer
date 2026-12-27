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
