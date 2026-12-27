# Progress log

Write [PROGRESS.md](../../PROGRESS.md) in English. Update it when a plan starts,
finishes or is dropped, a significant decision or result changes, or a blocker
appears or clears. Skip routine edits. Keep the snapshot consistent with the
relevant plan and say what was verified and what remains untested.

Use exactly these three level-two headings in order. Keep the file within
200 lines, counting blank lines and code examples.

- `## Product` — Up to 25 lines of agreed goals. Record open decisions explicitly.
- `## Current Status` — Up to 80 lines. Replace the snapshot as work progresses.
- `## Change Log` — Up to 10 entries, newest first. Start each with
  `### YYYY-MM-DD — short title`. Describe the change, why it matters and
  link to the plan or PR.

Section limits exclude the heading itself. Use a new entry for corrections.
When the log exceeds its limit, keep the five newest entries and prepend the
older entries verbatim, in order, to `docs/progress/archive/change-log.md`.
Create the archive on first use. Shorten the snapshots if needed.

Run `python3 scripts/check_progress_size.py` to check the layout and limits.
Claude Code warns at session start. CI fails on violations.
