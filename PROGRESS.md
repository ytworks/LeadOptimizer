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
seeds. Keep the generation's original parent for docking and RBFE.

## Current Status

[Continuous search](docs/plans/2026-12-28-continuous-search.md) is in progress.
All three large TYK2 runs stopped at generation one without a confirmed gain.
Version 2 ranks up to ten exploratory parents, scales MD limits with active
parents and publishes recommendations separately. Version 1 keeps strict
promotion and fixed caps. CPU tests passed. Historical and GPU checks remain.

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
Image 09805ab reproduced the paths, engine input hashes, original ledger
and all historical result columns. A separate three-input run docked 24
proposals plus one control and stopped before MD at the wall guard.
Resume preserved the outputs. Both stereo modes passed 830 local tests
with six skips. Docker passed 105 focused and 11 historical replay tests.
No large run or second production network was started.

[BioHop integration](docs/plans/2026-12-27-biohop.md) supports fixed cores,
direct products and descendants. Trials covered fixed-core preview, four element
mismatches and hybrid FLOWR.ROOT generation on CUDA.

[Follow-up fixes](docs/plans/2026-12-27-review-recovery.md) recover pending
CPU analysis after GPU exhaustion, reconsider paths when their actual edge
allowance grows and preserve verified outputs on early exit.

The [post-review GPU test](docs/plans/2026-12-27-reviewed-gpu-smoke.md)
completed on eight GPUs. The 7bc98cb image docked 12 TYK2 proposals and a
control, ran one QC-passing edge and selected one off-range template. No final
hits qualified. The rebuilt a649781 image fixed a non-root plotting cache warning.
Both images returned identical JSON on resume and left the ledger unchanged.
The second build also ran a fixed-core negative control. All 12 proposals were
screened out, with no docking or MD. Read-only replay passed on both builds.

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

### 2026-12-27 — Recover prepared routes with their shortlisted bridges

[Recovery tests](docs/plans/2026-12-27-preflight-helpers.md) verified
the three-edge shared route, retry failures, CSV roles and ledger replay.
Saved TYK2 results reproduced seven QC passes and all four output tables.
No new MD or image build was performed.

### 2026-12-27 — Preserve shortlisted bridges after preparation failures

[Recovery plan](docs/plans/2026-12-27-preflight-helpers.md) covers two
cases from the review of 6fbf724 and the separate roles of endpoints
and bridge candidates during a retry.

### 2026-12-27 — Verify rescue retries and analysis recovery

[Five follow-up fixes](docs/plans/2026-12-27-rescue-followup.md) prevent
duplicate submissions, false partial results and stranded analysis.
The three generation exports and edge table match the previous replay
byte for byte. The CLI recovery regression used simulated MD.

### 2026-12-27 — Start rescue follow-up

[PR #2 follow-up](docs/plans/2026-12-27-rescue-followup.md) covers stale
routing decisions, CPU analysis recovery, screening counts and helper poses.

### 2026-12-27 — Complete the four-candidate GPU rescue

[Seven shared edges](docs/plans/2026-12-27-mapping-rescue.md) resolved the
four direct element mismatches within the eight-edge cap. Independent signed
path sums and uncertainties agreed with all six endpoint contrasts. A
three-input run and its resume verified the rebuilt CLI separately.

### 2026-12-27 — Verify alternative mappings and preserve FEP roles

[Mapping rescue](docs/plans/2026-12-27-mapping-rescue.md) now checks
Kartograf before MD, tries paid prefixes and accepted poses before docking
virtual intermediates, and records bridge-only participation separately.
Review fixes cover core thresholds, BioHop selection, stereochemistry,
provenance, and build integrity. The previous CSV format still replays.
