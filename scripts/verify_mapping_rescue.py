"""Opt-in Docker test of the archived TYK2 shortlist. No new MD without --production.

Mount the original run at /archive read-only, and an empty writable directory
at /check. Use the same paths and image for both the plan and production run.
"""

import argparse
import csv
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from leadopt.adapters import native
from leadopt.adapters.ankyra import DockingScore
from leadopt.adapters.mapping_audit import MappingAudit
from leadopt.chemistry.generate import canonical
from leadopt.chemistry.poses import read_seed, seed_box
from leadopt.cli import _biohop_report, _versions
from leadopt.config import Config
from leadopt.generation import finish_generation
from leadopt.generation_csv import GenerationRecord
from leadopt.runtime import Runtime
from leadopt.search import Search, _pose
from leadopt.selection import Candidate
from leadopt.state import digest, key, write_json

SOURCE = Path("/archive")
OUT = Path("/check")
TARGETS = ("00", "03", "20", "06")
LINKS = ("02", "12")


def original_records():
    summary = json.loads((SOURCE / "summary.json").read_text())
    for f, h in summary["output_sha256"].items():
        if digest(SOURCE / f) != h:
            raise ValueError(f"Archived result changed: {f}")
    inputs = json.loads((SOURCE / "inputs.json").read_text())["request"]
    if digest(SOURCE / "inputs/seed.sdf") != inputs["inputs"]["seed.sdf"]:
        raise ValueError("Seed changed")
    with (SOURCE / "generations/0001/all.csv").open() as stream:
        rows = {r["proposal_id"][-2:]: r for r in csv.DictReader(stream)}
    with closing(
        sqlite3.connect(f"file:{SOURCE}/state.sqlite?mode=ro&immutable=1", uri=True)
    ) as db:
        raw, checksum = db.execute(
            "SELECT value,sha256 FROM checkpoints WHERE id=?", (rows["00"]["batch_id"],)
        ).fetchone()
    dock = json.loads(raw)
    if key(dock) != checksum:
        raise ValueError("Docking checkpoint changed")
    records = {}
    for suffix in TARGETS + LINKS:
        r = rows[suffix]
        name = r["pose_id"]
        row = dock[name]
        mol = _pose(row)
        if (
            canonical(mol) != r["smiles"]
            or name != r["proposal_id"]
            or r["parent_pose_id"] != "seed"
            or float(r["docking_score"]) != row["score"]
            or r["predock_filtered"] != "0"
            or (suffix in TARGETS and r["fep_reason"] != "preparation_rejected")
        ):
            raise ValueError(f"Unexpected pose identity for {suffix}")
        c = Candidate(r["structure_id"], name, "seed", 1, r["lineage"], mol)
        records[name] = GenerationRecord(
            c,
            name,
            r["batch_id"],
            row["score"],
            raw_docking=tuple(DockingScore(**v) for v in row["raw"]),
            generator=r["generator"],
            edit_site=r["edit_site"],
            attempt=int(r["generation_attempt"]),
            generation_seed_type=r["generation_seed_type"],
            generation_seed_id=r["generation_seed_id"],
            generation_seed_smiles=r["generation_seed_smiles"],
            is_biohop_product=r["is_biohop_product"] == "1",
            biohop_rule_ids=tuple(json.loads(r["biohop_rule_ids"] or "[]")),
            biohop_atom_indices=tuple(map(tuple, json.loads(r["biohop_atom_indices"] or "[]"))),
            biohop_reference_ids=tuple(map(tuple, json.loads(r["biohop_reference_ids"] or "[]"))),
            parent_tanimoto=float(r["parent_tanimoto"]),
        )
    return records


def verify(production):
    records = original_records()
    raw = json.loads((SOURCE / "resolved.json").read_text())
    raw["budget"].update(
        max_rbfe_edges_total=8, max_rbfe_edges_per_generation=8, max_docking_evaluations=7
    )
    raw["rbfe"].update(max_new_endpoints_per_generation=6, reserved_repair_edges_per_generation=0)
    cfg = Config.model_validate(raw)
    seed = read_seed(SOURCE / "inputs/seed.sdf")
    box = seed_box(
        seed, padding=cfg.docking.box_padding_per_side_A, min_edge=cfg.docking.min_box_edge_A
    )
    pdb = SOURCE / "receptor.pdb"
    versions = {**_versions(), "biohop": _biohop_report(cfg)}
    protocol = key([digest(pdb), versions, cfg.rbfe.protocol, "cupotential", "CUDA", False])
    with Runtime(OUT, cfg) as run:
        source = {
            "archive": digest(SOURCE / "summary.json"),
            "protocol": protocol,
            "settings": cfg.model_dump(mode="json"),
        }
        meta = OUT / "fixture.json"
        if meta.is_file():
            if json.loads(meta.read_text()) != source:
                raise ValueError("Fixture or engine changed")
        elif production:
            raise ValueError("Run mapping verification first")
        else:
            write_json(meta, source)
        run.diagnose()
        audit = MappingAudit(run)
        search = Search(OUT, cfg, run, seed, (), box, pdb, protocol, audit=audit)
        search.cores = dict.fromkeys(records, ())
        work = OUT / "networks/rescue"
        job = native.plan(
            work,
            receptor=pdb,
            parent_id="seed",
            parent=seed,
            candidates={k: r.candidate.mol for k, r in records.items()},
            config=cfg,
            max_edges=8,
            max_closures=0,
            max_endpoints=6,
            audit=audit,
            intermediate_pose=lambda name, mol: search._bridge(search.seed, name, mol),
        )
        audit.collect(work, records)
        audit.publish(OUT)
        if not job:
            raise ValueError("No compatible route")
        search._check_anchors(job, records)
        summary = {
            "paths": job.paths,
            "edges": job.edges,
            "rejected": job.rejected,
            "usage": search.usage(),
        }
        print(json.dumps(summary), flush=True)
        if not production:
            write_json(OUT / "routes.json", summary)
            return
        plan = json.loads((OUT / "routes.json").read_text())
        if plan["edges"] != [list(pair) for pair in job.edges] or not 0 < len(job.edges) <= 8:
            raise ValueError("Unverified production inventory")
        if not all(
            records[k].direct_mapping_reason and len(job.paths[k]) > 2 for k in list(records)[:4]
        ):
            raise ValueError("Incomplete rescue")
        if not search._compute(job, 1, records):
            raise ValueError("Preflight rejected the network")
        fit = search._fit()
        search.result = finish_generation(
            OUT, 1, records.values(), previous={}, fit=fit, config=cfg
        )
        search.history[1] = search.result.records
        search._publish(fit)
        summary.update(
            usage=search.usage(), results=search.counts_by_generation(), errors=search.errors
        )
        write_json(OUT / "results.json", summary)
        print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production", action="store_true")
    verify(parser.parse_args().production)
