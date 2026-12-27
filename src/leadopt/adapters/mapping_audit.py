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
        if (
            report["manifest"] != digest(manifest)
            or report["checked"] != len(json.loads(manifest.read_text())["edges"])
            or not isinstance(report["rejected"], list)
        ):
            raise ValueError("Mismatched Kartograf check")
        return report["rejected"]

    def collect(self, work, records):
        """Rebuild diagnostics in planner order, including unadmitted paths on resume."""
        from dataclasses import replace

        plan = work / "map/leadopt-plan.json"
        if not plan.exists():
            return {}
        data = json.loads(plan.read_text())
        for reason in data["mapping_failures"]:
            a, b = reason["a"], reason["b"]
            self.blocked.add(frozenset((a, b)))
            self.events.append({"network": work.name, **reason})
            if a == data["parent"] and b in records and records[b].candidate.parent_pose_id == a:
                records[b] = replace(records[b], direct_mapping_reason=reason["reason"])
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
