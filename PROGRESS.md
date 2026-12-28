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
In standard v2 examples, use Boltz-2 with a local MSA to prioritize FEP
without changing the rules for exploratory parents or final hits.

## Current Status

[Boltz-2 review fixes](docs/plans/2026-12-28-boltz2-review.md) are complete.
Both stereo modes passed 1,168 tests. Image 85aff2d verified the 36 files
of the legacy database and ran a fresh TYK2 screen. All 24 predictions
on eight GPUs succeeded and 12 advanced. One production edge passed both
legs and QC. The compound missed the fraction_csp3 condition. Resume
preserved stdout, the ledger and reports. Simulating 16 changed ligands
on four GPUs allowed two generations and both resamples to finish with
zero retries or FEP edges. The [original test](docs/plans/2026-12-28-boltz2-screening.md)
also covered unavailable mappings. Multi-generation MD, another full DB
download and the combined FLOWR.ROOT image remain untested after review.

[Seed-relative ranking](docs/plans/2026-12-28-seed-ranking.md) keeps the
generating parent's direction and ranks measured candidates within each tier
against the seed. V2 records both improvement flags and allows six stale
generations by default. Image e6e91eb passed 316 offline tests. No new MD ran.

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

No full-scale six-generation search or independent multi-network RBFE
layout comparison was performed. The [release checks](docs/release.md)
generated an SPDX inventory and checked 13 license and notice files.
The registry image has not been published. Model redistribution remains
unverified. The [CI workflow](.github/workflows/ci.yml) checks CPU contracts.

## Change Log

### 2026-12-28 — Confirm recovery after permanent rejections

The [review tests](docs/plans/2026-12-28-boltz2-review.md) finished on
four GPUs with only the ligand identity check simulated. All 16 rejections
retained their reason across resume. One MSA served both generations.
All three saved GPU cases passed the integration checks.

### 2026-12-28 — Revalidate the production TYK2 edge

The [revised screening](docs/plans/2026-12-28-boltz2-review.md) selected
the same endpoint, ranked ninth before prediction. Its RBFE estimate
was −0.605 kcal/mol relative to the seed (SE 0.056). Both resume and
the stored-result check passed. The launcher also returned structured
errors for unsafe database directories in a standalone Docker test.

### 2026-12-28 — Verify the eight review fixes on CPU

The [review fixes](docs/plans/2026-12-28-boltz2-review.md) passed both
stereo modes and Ruff. The revised checks also accepted both stored TYK2
runs. A separate GPU test now simulates permanent rejections over two
generations and checks resume.

### 2026-12-28 — Address Boltz-2 review findings

The [review plan](docs/plans/2026-12-28-boltz2-review.md) covers database
recovery, launcher errors, MSA integrity and persistent ligand rejections.
An entirely rejected batch will skip FEP and continue within budget.

### 2026-12-28 — Verify Boltz-2 screening on TYK2

[PR #3](https://github.com/ytworks/LeadOptimizer/pull/3) adds automatic
local database setup, offline predictions and checkpointed selection.
Five of the 12 FEP candidates changed after prediction. One production
edge completed and the separate resampling test kept unmeasured parents.

### 2026-12-28 — Start automated post-docking screening

The [plan](docs/plans/2026-12-28-boltz2-screening.md) adds a local
affinity prediction step before allocating the existing FEP budget.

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
