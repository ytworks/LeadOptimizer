# LeadOptimizer progress

## Product

Build a single-run GPU CLI for lead optimization from a receptor PDB, one posed
ligand SDF and a constraints YAML. Use RDKit, ankyra, FastMapper and cuFEP.
Require parent-relative RBFE improvement for promotion and seed-relative
improvement plus all final constraints for the cross-generation shortlist.

## Current Status

Started the [lead optimization plan](docs/plans/2026-12-27-lead-optimization.md).
First verify pose transfer and native preparation against pinned dependencies.
The combined GPU run and analysis have not been tested.
The progress check and unit tests passed locally with Python 3.9.6.
The SessionStart command was tested in a shell, outside Claude Code.
The [CI workflow](.github/workflows/ci.yml) runs both checks on pull requests and pushes to main.

## Change Log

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
