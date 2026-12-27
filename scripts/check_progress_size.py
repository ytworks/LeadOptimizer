"""Check the layout and size limits in .claude/rules/progress-log.md."""

import re
import sys
from pathlib import Path

PROGRESS = Path(__file__).resolve().parents[1] / "PROGRESS.md"
SECTIONS = ["Product", "Current Status", "Change Log"]
SECTION_LIMITS = {"Product": 25, "Current Status": 80}
MAX_LINES = 200
MAX_ENTRIES = 10


def mask_code_blocks(lines):
    """Keep line counts intact while hiding fenced examples from heading checks."""
    fence = ""
    for line in lines:
        marker = re.fullmatch(r" {0,3}(`{3,}|~{3,})(.*)", line)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
        elif marker and (marker[1][0] == "~" or "`" not in marker[2]):
            fence = marker[1]
        else:
            yield line
            continue
        yield ""


def problems_in(text: str) -> list[str]:
    lines = text.splitlines()
    sections = []
    sizes = dict.fromkeys(SECTION_LIMITS, 0)
    entries = 0
    current = None
    for line in mask_code_blocks(lines):
        heading = re.fullmatch(r" {0,3}(#{2,3})(?:[ \t]+(.*))?", line)
        if heading and heading[1] == "##":
            current = (heading[2] or "").strip()
            sections.append(current)
        elif current in sizes:
            sizes[current] += 1
        elif current == "Change Log" and heading:
            entries += 1

    problems = []
    if sections != SECTIONS:
        problems.append(f"expected sections {SECTIONS}, found {sections}")
    if len(lines) > MAX_LINES:
        problems.append(f"{len(lines)} lines (limit {MAX_LINES})")
    for section, limit in SECTION_LIMITS.items():
        if sizes[section] > limit:
            problems.append(f"{section} has {sizes[section]} lines (limit {limit})")
    if entries > MAX_ENTRIES:
        problems.append(f"{entries} Change Log entries (limit {MAX_ENTRIES})")
    return problems


def main() -> int:
    try:
        problems = problems_in(PROGRESS.read_text(encoding="utf-8"))
    except (OSError, UnicodeError) as error:
        print(f"Cannot read PROGRESS.md: {error}", file=sys.stderr)
        return 1
    for problem in problems:
        print(f"PROGRESS.md: {problem}", file=sys.stderr)
    if problems:
        print("See .claude/rules/progress-log.md for limits and archiving.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
