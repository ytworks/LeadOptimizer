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

### 2026-12-27 — Start the post-review GPU test

Rebuild the [reviewed image](docs/plans/2026-12-27-reviewed-gpu-smoke.md)
and verify the three-input run, resume and offline replay.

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
