"""Extract planning hints only. A partial FastMapper bundle is never executable."""

import json
from itertools import pairwise

from leadopt.state import digest


def _inventory(job):
    """Use hints only from an exact inventory of the immutable original graph."""
    root = job.work / "map"
    try:
        path = root / "cufep/report.json"
        if not path.is_file() or path.is_symlink():
            return None
        source = root / "common/manifest.json"
        if digest(source) != job.manifest_sha256:
            return None
        manifest = json.loads(source.read_text())
        report = json.loads(path.read_text())
        if report["engine"] != "cufep" or report["manifest_sha256"] != job.manifest_sha256:
            return None
        if not all(isinstance(report[k], list) for k in ("prepared", "failed", "pruned")):
            return None
        labels = {k: v["id"] for k, v in manifest["ligands"].items()}
        edges = {row["tag"]: (row["a"], row["b"]) for row in manifest["edges"]}
        oriented = {tag: (labels[a], labels[b]) for tag, (a, b) in edges.items()}
        if len(edges) != len(job.edges) or set(oriented.values()) != set(job.edges):
            return None
        inventory = list(report["pruned"])
        for row in [*report["prepared"], *report["failed"]]:
            if edges[row["tag"]] != (row["a"], row["b"]):
                return None
            inventory.append(row["tag"])
        if sorted(inventory) != sorted(edges) or not report["failed"]:
            return None
        return report, oriented
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        return None


def recorded_rejection(job) -> bool:
    """Replay only failed preflights without evidence of a launch or publication."""
    if not (inventory := _inventory(job)):
        return False
    markers = (
        "launch.json",
        "production.json",
        "analysis.json",
        "partial.json",
        "map/cufep/runs/0001/summary.json",
    )
    if any((job.work / name).exists() for name in markers):
        return False
    report, _ = inventory
    return all(
        isinstance(row.get("error"), str) and row["error"].strip() for row in report["failed"]
    )


def surviving_endpoints(job) -> tuple[str, ...]:
    """Return original targets whose entire primary route passed a partial preflight."""
    if not (inventory := _inventory(job)):
        return ()
    report, oriented = inventory
    passed = {frozenset(oriented[row["tag"]]) for row in report["prepared"]}
    return tuple(
        endpoint
        for endpoint, path in job.paths.items()
        if all(frozenset(pair) in passed for pair in pairwise(path))
    )


# Exact messages from the pinned native adapter. An unknown error, failed
# process or inconsistent inventory must not become a chemical rejection.
_MAPPING_ERRORS = {
    "ValueError: cuFEP mapped different elements or isotopes": "element_mismatch",
    "ValueError: cuFEP mapped hydrogen atoms on incompatible parents": "native_mapping_mismatch",
    "ValueError: cuFEP Kartograf heavy-atom map differs from the FastMapper map": "native_mapping_mismatch",
    "ValueError: cuFEP reassigned atom pairs during constraint filtering": "native_mapping_mismatch",
    "ValueError: cuFEP effective atom maps disagree between legs": "native_mapping_mismatch",
}


def failed_mappings(job):
    """The native constraint filters can first disagree during leg preparation."""
    if not (inventory := _inventory(job)):
        return ()
    report, oriented = inventory
    issues = []
    for row in report["failed"]:
        error = row.get("error")
        if not isinstance(error, str) or error not in _MAPPING_ERRORS:
            return ()
        a, b = oriented[row["tag"]]
        issues.append(
            {
                "a": a,
                "b": b,
                "reason": _MAPPING_ERRORS[error],
                "message": error,
                "manifest": job.manifest_sha256,
                "stage": "prepare",
            }
        )
    return tuple(issues)
