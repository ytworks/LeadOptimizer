"""Verify the structure and size limits of PROGRESS.md."""

import unittest

from scripts.check_progress_size import problems_in


def progress(product="", status="", changes=""):
    return (
        f"# Progress\n## Product\n{product}"
        f"## Current Status\n{status}"
        f"## Change Log\n{changes}"
    )


class ProgressTests(unittest.TestCase):
    def test_requires_exactly_three_sections_in_order(self):
        for headings in (
            ("Product", "Change Log"),
            ("Product", "Current Status", "Current Status", "Change Log"),
            ("Current Status", "Product", "Change Log"),
            ("Product", "Current Status", "Change Log", "Notes"),
        ):
            with self.subTest(headings=headings):
                text = "# Progress\n" + "".join(f"## {name}\n" for name in headings)
                self.assertTrue(problems_in(text))

    def test_section_limits(self):
        for section, limit in (("product", 25), ("status", 80)):
            with self.subTest(section=section):
                body = "detail\n" * limit
                self.assertEqual(problems_in(progress(**{section: body})), [])
                self.assertTrue(problems_in(progress(**{section: body + "extra\n"})))

    def test_file_limit_includes_headings_and_blank_lines(self):
        text = progress()
        text += "\n" * (200 - len(text.splitlines()))
        self.assertEqual(problems_in(text), [])
        self.assertTrue(problems_in(text + "\n"))

    def test_only_change_log_subheadings_count_as_entries(self):
        text = progress(status="### Blockers\n", changes="### Update\n" * 10)
        self.assertEqual(problems_in(text), [])
        self.assertTrue(problems_in(text + "### Another update\n"))

    def test_fenced_headings_are_ignored_until_the_matching_close(self):
        for fence in ("```", "~~~", "````", "~~~~"):
            with self.subTest(fence=fence):
                example = f"{fence}markdown\n{fence[:-1]}\n## Example\n### Example\n{fence}\n"
                text = progress(changes="### Update\n" * 10 + example)
                self.assertEqual(problems_in(text), [])
                self.assertTrue(problems_in(text + "### Another update\n"))
