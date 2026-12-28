"""Strict native map checks before reserving an MD calculation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from leadopt.state import digest


class MappingAudit:
    def __init__(self, run):
        self.run = run
        self.blocked = set()
        self.events = []

    def __call__(self, folder):
        worker = Path(__file__).with_name("_mapping_check.py")
        result = self.run(
            ["cufep-python", "-I", str(worker)], cwd=folder, stage="mapping_check", gpus=0
        )
        report = json.loads(result.stdout)
        manifest = folder / "common/manifest.json"
        data = json.loads(manifest.read_text())
        labels = {label: info["id"] for label, info in data["ligands"].items()}
        expected = {(labels[e["a"]], labels[e["b"]]) for e in data["edges"]}
        if (
            report["manifest"] != digest(manifest)
            or type(report["checked"]) is not int
            or report["checked"] != len(expected)
            or not isinstance(report["rejected"], list)
        ):
            raise ValueError("Mismatched Kartograf check")
        failures = []
        for issue in report["rejected"]:
            pair = issue["a"], issue["b"]
            if pair not in expected or issue["reason"] not in {
                "no_native_mapping",
                "element_mismatch",
                "native_mapping_mismatch",
            }:
                raise ValueError("Mismatched Kartograf rejection")
            expected.remove(pair)
            # The rejected bundle is temporary. Keep its own checksum,
            # independent of the final, possibly empty, repaired network.
            failures.append({**issue, "manifest": report["manifest"]})
        return failures

    def collect(self, work, records, *, route_base=None):
        """Rebuild diagnostics in planner order, including unadmitted paths on resume."""
        plan = work / "map/leadopt-plan.json"
        if not plan.exists():
            return {}
        data = json.loads(plan.read_text())
        self.record_rejections(
            work, data["parent"], records, data["mapping_failures"], route_base=route_base
        )
        for target, route in data["paths"].items():
            self.events.append(
                {
                    "network": work.name,
                    "endpoint": target,
                    "path": route,
                    "planned_edges": len(route) - 1,
                    "manifest": data["manifest_sha256"],
                }
            )
        return data["rejected"]

    def record_rejections(self, work, parent, records, failures, *, route_base=None):
        from dataclasses import replace

        for reason in failures:
            a, b = reason["a"], reason["b"]
            self.blocked.add(frozenset((a, b)))
            self.events.append({"network": work.name, **reason})
            if a != parent or b not in records:
                continue
            # The seed is direct for an unmeasured template, but can also be
            # a paid anchor reached from a different, connected route base.
            row = records[b]
            direct = row.candidate.parent_pose_id if route_base is None else route_base
            if a == direct:
                records[b] = replace(row, direct_mapping_reason=reason["reason"])

    def publish(self, out):
        if not self.events:
            return {}
        name = "mapping_diagnostics.jsonl"
        with TemporaryDirectory(dir=out) as tmp:
            path = Path(tmp) / name
            with path.open("w") as f:
                for event in self.events:
                    f.write(json.dumps(event, allow_nan=False, sort_keys=True) + "\n")
            path.replace(out / name)
        return {name: name}
