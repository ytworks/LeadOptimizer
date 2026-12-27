# LeadOptimizer

## Start here

Read [PROGRESS.md](PROGRESS.md) first. Then read the relevant [plan](docs/plans/)
and follow the [progress log rules](.claude/rules/progress-log.md).
Write a [dated plan](docs/plans/README.md) before a substantial change.

## Tests

- Test observable behavior. Keep each test focused on a concrete failure.
- For a bug fix, reproduce the failure in a test before changing the code.
- Keep results deterministic. Avoid pass criteria based on runtime or machine load.

## Before committing

Update the plan and progress log when the work changes their status. Run both
checks from the repository root with Python 3.9+ and the standard library.
Check each exit status directly.

```sh
python3 scripts/check_progress_size.py
python3 -m unittest discover -s tests -v
```

Keep commits small. In the pull request, describe what changed, what you verified,
and anything you could not run. Check CI and review comments after each push.
