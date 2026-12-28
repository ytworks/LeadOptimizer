# LeadOptimizer progress

## Product

Build a single-run GPU CLI for lead optimization from a receptor PDB, one posed
ligand SDF and a constraints YAML. Use RDKit, ankyra, FastMapper and cuFEP.
Rank exploratory parents separately from confirmed RBFE gains. Require
seed-relative improvement and all final constraints for confirmed hits.
Screen generated proposals before docking and dock only survivors. Stop
generation at the global evaluation budget. Write all, selected and
FEP-executed CSVs per generation, retaining every screened proposal and reason.
When enabled, use BioIsosterHopping products as both candidates and generation
seeds. Preserve the generating parent for docking and comparison, and record
the actual FEP origin if only another anchor is connected to the seed.

## Current Status

[Seed-relative ranking](docs/plans/2026-12-28-seed-ranking.md) keeps the
generating parent's direction and ranks measured candidates within each tier
against the seed. V2 records both improvement flags and allows six stale
generations by default. Image e6e91eb passed 316 offline tests. No new MD ran.

[Continuous search review](docs/plans/2026-12-28-continuous-review.md) fixed
seed-based ranking for disconnected parents, unused FEP capacity and legacy
configuration checks. Image 0650502 passed 277 offline tests. Reranking
changed only the second pick in generation five. No new MD ran.

[Continuous search](docs/plans/2026-12-28-continuous-search.md) supports
ten exploratory templates, variable MD limits and separate recommendations.
Image e2f86e5 completed a five-generation pilot with two parents per generation,
ten recommendations and no confirmed gains. Two edges ran. Resume preserved
stdout and the ledger. The 128-edge test exercised reservations only.

[Preflight recovery](docs/plans/2026-12-27-preflight-helpers.md) preserves
the priority of unused bridges and the roles of retried endpoints.

[Rescue follow-up](docs/plans/2026-12-27-rescue-followup.md) cleared stale
decisions, unblocked CPU analysis and fixed screening counts and pose checks.
Image 9d85321 replayed seven edges and passed 193 focused and 11 replay tests.

[Mapping rescue and the BioHop review](docs/plans/2026-12-27-mapping-rescue.md)
are complete. Image 4bee5cd rescued all four archived TYK2 poses through
two existing candidates and one docked FastMapper intermediate. All seven
distinct edges passed both legs and QC. No endpoint improved on the seed.
The tree has no cycle check. No upstream FastMapper change was needed.
Image 09805ab reproduced the paths, hashes, ledger and historical columns.
A three-input run stopped at its wall budget before MD and resumed cleanly.

[BioHop integration](docs/plans/2026-12-27-biohop.md) supports fixed cores,
direct products and descendants. Trials covered fixed-core preview, four element
mismatches and hybrid FLOWR.ROOT generation on CUDA.

[Follow-up fixes](docs/plans/2026-12-27-review-recovery.md) recover pending
CPU analysis after GPU exhaustion, reconsider paths when their actual edge
allowance grows and preserve verified outputs on early exit.

The [post-review GPU test](docs/plans/2026-12-27-reviewed-gpu-smoke.md)
covered one QC-passing edge, an off-range template, a fixed-core negative
control and idempotent resume.

[PR #2 fixes](docs/plans/2026-12-27-pr2-review.md) address all 21 inline findings
against f727569. The updated CPU suite passed 684 tests per stereo mode, with
six skips for environment-specific checks. Full-scale throughput remains untested.

[Pre-docking screening](docs/plans/2026-12-27-predock-screening.md) is enabled
by default. Candidate and intermediate rejections never start docking or MD.
Verified with CPU tests, a 12-proposal TYK2 preview, mocked engine calls and
legacy benchmark replay, plus the two GPU cases above.

The [follow-up review](docs/plans/2026-12-27-implementation-review.md) is complete.
The one-GPU check used four TYK2 proposals and a parent control. The accepted
pose retained its six-atom ring at 0.0237 Å RMSD after FastMapper export.
The reviewed code passed the two-generation Docker replay without new MD.

The [implementation plan](docs/plans/2026-12-27-lead-optimization.md) is complete
for local GPU builds. The three-input Docker entrypoint exercised TYK2 on
eight GPUs. One run completed an edge and returned identical JSON on resume.
An independent two-generation run produced 24 proposals and two QC-passing
production edges. One off-range parent was promoted. No final hits qualified.
The [reviewed image](docs/engine-contracts.md) replayed both generations without
new MD. Native preflight validated a separate two-edge intermediate route.
All four FLOWR.ROOT modes ran on CUDA. Hybrid mode docked 24 proposals and
stopped at the configured time budget before MD.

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

### 2026-12-28 — Verify cumulative ranking and separate evidence

The [review example](docs/plans/2026-12-28-seed-ranking.md) now selects the
strongest cumulative gain first. Replayed five generations and three earlier
pilots. Each stereo mode passed 1,026 tests with seven skips.

### 2026-12-28 — Reproduce ranking across unequal parents

The [selection review](docs/plans/2026-12-28-seed-ranking.md) identified
inconsistent reference points, early stopping and ambiguous evidence flags.

### 2026-12-28 — Verify ranking evidence and deferred routes

The [review replay](docs/plans/2026-12-28-continuous-review.md) kept all ten
recommendations and no confirmed hits. Both stereo modes passed 997 tests
each with seven skips. A simulated bridge used two remaining edges within
the three-edge limit, including on ledger replay.

### 2026-12-28 — Revisit evidence and held FEP capacity

[Review fixes](docs/plans/2026-12-28-continuous-review.md) cover three
PR comments and loss of deferred candidates between evaluation waves.

### 2026-12-28 — Verify five generations on eight GPUs

The [TYK2 pilot](docs/plans/2026-12-28-continuous-search.md) completed
all five generations even with no confirmed gains. Verified 120 proposals,
84 accepted poses, both MD legs per edge, exported rankings and resume.

### 2026-12-28 — Honor first choices and verify ranking evidence

The [replay](docs/plans/2026-12-28-continuous-search.md) verified 22,980
accepted poses. A three-edge route gets a second chance before another
parent's second endpoint. Validate output coordinates and FEP provenance,
retain rejection reasons and cap replay telemetry at the run-wide balance.

### 2026-12-28 — Rank exploratory templates and allocate FEP per active parent

[Version 2](docs/plans/2026-12-28-continuous-search.md) preserves the docking
parent and records a connected FEP origin for children of unmeasured parents.
The 5-generation CPU replay produced recommendations with no confirmed hits.

### 2026-12-28 — Start continuous search

Separate exploratory picks from confirmed hits and plan parent-based budgets.
See the [implementation plan](docs/plans/2026-12-28-continuous-search.md).

### 2026-12-27 — Recheck prepared routes against the remaining budget

Four [three-parent cases](docs/plans/2026-12-27-retry-budget.md) verified
normal fallback and partial recovery after the budget fell from four edges
to two. No stale target was submitted. The tests used simulated admissions.

### 2026-12-27 — Reproduce a stale retry after redistribution

The [retry plan](docs/plans/2026-12-27-retry-budget.md) covers the case
where the queue shrinks after another parent spends the shared budget.
