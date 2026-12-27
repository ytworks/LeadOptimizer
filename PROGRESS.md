# LeadOptimizer progress

## Product

Build a single-run GPU CLI for lead optimization from a receptor PDB, one posed
ligand SDF and a constraints YAML. Use RDKit, ankyra, FastMapper and cuFEP.
Require parent-relative RBFE improvement for promotion and seed-relative
improvement plus all final constraints for the cross-generation shortlist.
Screen generated proposals before docking and dock only survivors. Stop
generation at the global evaluation budget. Write all, selected and
FEP-executed CSVs per generation, retaining every screened proposal and reason.
When enabled, use BioIsosterHopping products as both candidates and generation
seeds. Keep the generation's original parent for docking and RBFE.

## Current Status

[Rescue follow-up](docs/plans/2026-12-27-rescue-followup.md) is complete.
Replanning drops stale deferrals and provisional reasons. Uncharged rejected
preflights no longer block CPU analysis. Screening counts molecules and
generated bridge poses have the endpoint checks. Both stereo modes passed
857 tests with six skips. Rebuilt image 9d85321 reproduced all seven saved
edges without fresh MD. Docker passed 193 focused and 11 replay tests.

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
direct products and descendants. The original one-edge pilot exposed
four element mismatches. Image 0c7b4c5 passed fixed-core preview and replay.
Its hybrid build ran FLOWR.ROOT on CUDA for the template and two replacements,
docked 16 proposals plus a control and stopped before MD at the wall budget.
The inventory check verified 14 license and notice files. BioHop has no
full-scale or multi-generation production run yet.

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

### 2026-12-27 — Investigate four rejected transformations

The [plan](docs/plans/2026-12-27-mapping-rescue.md) covers strict mapping
checks, intermediate routes, generation quotas and the ten review findings.

### 2026-12-27 — Complete BioHop generation and GPU verification

The [integration](docs/plans/2026-12-27-biohop.md) keeps the comparison
parent and generation limits stable across seeds. Replay verified the
rejected preflights, single admitted edge, lineage and generation tables.

### 2026-12-27 — Start BioHop integration

The [plan](docs/plans/2026-12-27-biohop.md) adds direct replacements and their
descendants to each generation while keeping the configured search limits.

### 2026-12-27 — Complete the three follow-up fixes

The [recovery tests](docs/plans/2026-12-27-review-recovery.md) cover exhausted
GPU and wall budgets, shared paths and the hashes of verified files. CPU-only
recovery rejects changed inputs before charging extra time.

### 2026-12-27 — Start the second PR review fixes

The [plan](docs/plans/2026-12-27-review-recovery.md) covers the three
remaining cases in the review of 77a93a0.

### 2026-12-27 — Verify the reviewed GPU image end to end

The [eight-GPU test](docs/plans/2026-12-27-reviewed-gpu-smoke.md) used one
production edge and verified both legs, all three CSVs and resume. Fixed
non-root cache access and historical replay. Kept pytest out of production.
