"""Extract planning hints only. A partial FastMapper bundle is never executable."""

import json
from itertools import pairwise

from leadopt.state import digest


def surviving_endpoints(job) -> tuple[str, ...]:
    """Return original targets whose entire primary route passed a partial preflight."""
    root = job.work / "map"
    try:
        source = root / "common/manifest.json"
        if digest(source) != job.manifest_sha256:
            return ()
        manifest = json.loads(source.read_text())
        report = json.loads((root / "cufep/report.json").read_text())
        if report["engine"] != "cufep" or report["manifest_sha256"] != job.manifest_sha256:
            return ()
        labels = {k: v["id"] for k, v in manifest["ligands"].items()}
        edges = {row["tag"]: (row["a"], row["b"]) for row in manifest["edges"]}
        oriented = {tag: (labels[a], labels[b]) for tag, (a, b) in edges.items()}
        if len(edges) != len(job.edges) or set(oriented.values()) != set(job.edges):
            return ()
        inventory = list(report["pruned"])
        for row in [*report["prepared"], *report["failed"]]:
            if edges[row["tag"]] != (row["a"], row["b"]):
                return ()
            inventory.append(row["tag"])
        if sorted(inventory) != sorted(edges) or not report["failed"]:
            return ()
        passed = {frozenset(oriented[row["tag"]]) for row in report["prepared"]}
        return tuple(
            endpoint
            for endpoint, path in job.paths.items()
            if all(frozenset(pair) in passed for pair in pairwise(path))
        )
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        return ()
