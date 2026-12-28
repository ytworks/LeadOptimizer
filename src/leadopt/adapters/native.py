"""Fixed-pose FastMapper planning and restartable, single-component cuFEP execution."""

import json
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations, pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

from fastmapper import atoms, intermediates, network
from fastmapper.fep import load_bundle
from fastmapper.planner import Settings
from fastmapper.pose import assess_pose, read_pocket
from fastmapper.publication import digest, engine_lock
from rdkit import Chem

from leadopt.adapters.cufep import _audit, audit_resolved
from leadopt.adapters.fastmapper import (
    _fixed_pose,
    assess_pairs,
    closure_quality,
    closure_targets,
    export_routes,
)
from leadopt.adapters.history import anchor_quality_floor
from leadopt.adapters.replan import recorded_rejection
from leadopt.adapters.results import ExpectedEdge, QCReport, read_summary
from leadopt.allocation import planning_caps
from leadopt.config import Config
from leadopt.workers import cpu_workers


class PreparationError(RuntimeError):
    """No approved native component. Do not reserve or launch any edge."""


@dataclass(frozen=True)
class NativePlan:
    work: Path
    endpoints: tuple[str, ...]
    paths: dict[str, tuple[str, ...]]
    edges: tuple[tuple[str, str], ...]
    poses: dict[str, Chem.Mol]
    rejected: dict[str, str]
    calculations: dict[str, tuple[str, str]]
    manifest_sha256: str
    closures: tuple[tuple[str, str], ...] = ()


def _key(value) -> str:
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _write(path: Path, data: dict) -> None:
    with TemporaryDirectory(dir=path.parent) as tmp:
        source = Path(tmp) / "record"
        source.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        source.replace(path)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _primary_edges(paths):
    return {frozenset(pair) for path in paths.values() for pair in pairwise(path)}


def _closure_limit(paths, budget: int, allowance: int) -> int:
    primary = len(_primary_edges(paths))
    overhead = primary - len(paths)
    return max(0, min(budget - primary, allowance - overhead))


def _closures(paths, active, pocket, cfg, allowance, blocked=()):
    """Use spare repair slots only for an independent check of a long primary route."""
    limit = _closure_limit(paths, cfg.budget, allowance)
    if not limit or not any(len(p) >= 3 for p in paths.values()):
        return []
    ids = sorted(paths)
    pairs = [
        (i, j)
        for i, j in combinations(range(len(ids)), 2)
        if frozenset((ids[i], ids[j])) not in blocked and closure_targets(paths, ids[i], ids[j])
    ]
    if not pairs:
        return []
    views = [_fixed_pose(name, active[name]) for name in ids]
    rows, _, _ = assess_pairs(views, pairs, pocket, cfg)
    options = []
    for (i, j), row in rows.items():
        if closure_quality(row, cfg):
            a, b = ids[i], ids[j]
            targets = closure_targets(paths, a, b)
            options.append((-len(targets), -row["quality"], a, b))
    verified = set()
    chosen = []
    for _, _, a, b in sorted(options):
        targets = [k for k in closure_targets(paths, a, b) if k not in verified]
        if targets:
            chosen.append({"a": a, "b": b, "reason": "independent_path", "targets": targets})
            verified.update(targets)
            if len(chosen) == limit:
                break
    return chosen


def _load(work: Path, request: str, config: Config, *, audited=False) -> NativePlan | None:
    root = work / "map"
    data = _read(root / "leadopt-plan.json")
    if data["request"] != request:
        raise ValueError("Native plan inputs changed")
    if audited and (
        "mapping_failures" not in data
        or "rejected" not in data
        or data.get("mapping_evidence_sha256")
        != _key([request, data["mapping_failures"], data["rejected"], data["paths"]])
    ):
        raise ValueError("Mapping evidence changed")
    if not data["paths"]:
        if data.get("closures") or data["manifest_sha256"]:
            raise ValueError("Unexpected closures or manifest without primary routes")
        return None
    if digest(root / "common/manifest.json") != data["manifest_sha256"]:
        raise ValueError("FastMapper manifest changed")
    manifest, molecules = load_bundle(root)
    labels = {key: entry["id"] for key, entry in manifest["ligands"].items()}
    poses = {}
    for label, mol in molecules.items():
        name = labels[label]
        mol.SetProp("_Name", name)
        poses[name] = mol
    paths = {endpoint: tuple(route) for endpoint, route in data["paths"].items()}
    edges = tuple((labels[e["a"]], labels[e["b"]]) for e in manifest["edges"])
    needed = _primary_edges(paths)
    closures = []
    verified = set()
    qualities = {pair: e["quality"] for pair, e in zip(edges, manifest["edges"], strict=True)}
    endpoint_cap, edge_cap, closure_cap = planning_caps(config)
    if len(paths) > endpoint_cap or len(edges) > edge_cap:
        raise ValueError("Native plan exceeds configured budget")
    allowance = min(data.get("repair_allowance", 0), closure_cap)
    limit = _closure_limit(paths, manifest["settings"]["budget"], allowance)
    for row in data.get("closures", []):
        a, b = row["a"], row["b"]
        targets = [k for k in closure_targets(paths, a, b) if k not in verified]
        if (
            not targets
            or row.get("targets") != targets
            or row.get("reason") != "independent_path"
            or len(closures) >= limit
            or (a, b) not in qualities
            or qualities[a, b] < config.mapping.hard_quality
            or frozenset((a, b)) in needed
        ):
            raise ValueError("Unplanned or invalid verification closure")
        needed.add(frozenset((a, b)))
        closures.append((a, b))
        verified.update(targets)
    originals = {entry["id"] for entry in manifest["ligands"].values() if not entry["intermediate"]}
    if (
        manifest["alternatives"]
        or len(poses) != len(labels)
        or originals != {data["parent"], *paths}
        or any(
            not p or p[0] != data["parent"] or p[-1] != target or len(set(p)) != len(p)
            for target, p in paths.items()
        )
        or needed != {frozenset(pair) for pair in edges}
    ):
        raise ValueError("Planned routes do not match published edges")
    calculations = {_key([data["id"], data["manifest_sha256"], a, b]): (a, b) for a, b in edges}
    return NativePlan(
        work,
        tuple(paths),
        paths,
        edges,
        poses,
        data["rejected"],
        calculations,
        data["manifest_sha256"],
        tuple(closures),
    )


def _repair(
    parent_id,
    target,
    poses,
    row,
    cfg,
    pocket,
    remaining,
    helper,
    existing,
    blocked=(),
):
    """FastMapper proposes chemical structures. Only redocked poses enter choose()."""
    mols = [poses[parent_id], poses[target]]
    # Switching off virtual generation still allows approved shortlist poses.
    selector = replace(cfg, intermediates="bridge") if cfg.intermediates == "off" else cfg
    names = [parent_id, target]

    def add(name):
        if name is not None and name not in names:
            names.append(name)
            mols.append(poses[name])

    def choose():
        if len(names) == 2:
            return None
        pairs = list(combinations(range(len(names)), 2))
        rows, _, _ = assess_pairs(mols, pairs, pocket, cfg)
        quality = {
            (i, j): r["quality"]
            for (i, j), r in rows.items()
            if "quality" in r and frozenset((names[i], names[j])) not in blocked
        }
        sources = {i: {(0, 1)} for i in range(2, len(names))}
        _, decisions = intermediates.choose(2, quality, sources, remaining, selector)
        for decision in decisions:
            route = tuple(names[i] for i in decision["path"])
            if route[0] == target:
                route = route[::-1]
            if route[0] == parent_id and route[-1] == target:
                return route
        return None

    # The shortlist may contain useful bridges outside the suggestion rules.
    for name in existing.values():
        add(name)
    if ready := choose():
        return ready
    if cfg.intermediates == "off":
        return None
    direct = [(0, 1)] if "quality" in row else []
    proposed = intermediates.suggest(
        mols[:2], network.components(2, direct), {(0, 1): row}, direct, cfg, {0, 1}
    )
    before = len(names)
    for text in sorted(proposed):
        if text not in existing:
            add(helper(text))
    return choose() if len(names) > before else None


def _select(
    parent_id,
    parent,
    candidates,
    pocket,
    cfg,
    limit,
    config,
    intermediate_pose,
    namespace,
    blocked=(),
    helper_only: frozenset[str] = frozenset(),
):
    poses = {parent_id: parent}
    views = {parent_id: _fixed_pose(parent_id, parent)}
    existing = {atoms.identity(views[parent_id]): parent_id}
    rejected = {}
    paths = {}
    helpers = {}
    forbidden = [Chem.MolFromSmarts(s) for s in config.structural_filters.forbidden_smarts]

    def helper(smiles):
        if smiles in helpers:
            return helpers[smiles]
        helpers[smiles] = None
        mol = Chem.MolFromSmiles(smiles)
        if (
            mol is None
            or Chem.GetFormalCharge(mol)
            or any(mol.HasSubstructMatch(q, useChirality=True) for q in forbidden)
            or any(
                s.specified != Chem.StereoSpecified.Specified for s in Chem.FindPotentialStereo(mol)
            )
        ):
            return None
        name = "FM_INT_" + _key([namespace, parent_id, smiles])[:20]
        if name in poses or name in candidates:
            raise ValueError("Intermediate ID collision")
        docked = intermediate_pose(name, mol)
        if docked is None:
            return None
        try:
            view = _fixed_pose(name, docked)
        except ValueError:
            return None
        if atoms.identity(view) != smiles or assess_pose(view, pocket)["clashes"] > cfg.max_clashes:
            return None
        views[name], poses[name] = view, docked
        helpers[smiles] = name
        return name

    for name, mol in candidates.items():
        try:
            view = _fixed_pose(name, mol)
            if atoms.identity(view) in existing:
                raise ValueError("duplicate_structure")
            if assess_pose(view, pocket)["clashes"] > cfg.max_clashes:
                raise ValueError("receptor_clash")
        except ValueError as exc:
            rejected[name] = str(exc)
            continue
        views[name], poses[name] = view, mol
        existing[atoms.identity(view)] = name
    used = set()
    for target in candidates:
        # Keep bridge poses in 'existing' for repair, even when a paid prefix
        # would otherwise let the bridge become a zero-cost endpoint.
        if target in rejected or target in helper_only:
            continue
        remaining = cfg.budget - len(used)
        if len(paths) >= limit:
            rejected[target] = "allocation_limit"
            continue
        # Every selected prefix is already paid for, even when it ends
        # at a virtual node. The comparison parent remains unchanged.
        prefixes = {parent_id: (parent_id,)}
        for path in paths.values():
            for i, name in enumerate(path[1:], 1):
                prefixes.setdefault(name, path[: i + 1])
        if target in prefixes:
            paths[target] = prefixes[target]
            continue
        if remaining < 1:
            rejected[target] = "allocation_limit"
            continue
        anchors = [k for k in prefixes if len(prefixes[k]) <= 1 + cfg.max_intermediates_per_path]
        mols = [*(views[k] for k in anchors), views[target]]
        pairs = [(i, len(anchors)) for i in range(len(anchors))]
        rows, _, _ = assess_pairs(mols, pairs, pocket, cfg)
        for i, anchor in enumerate(anchors):
            if frozenset((anchor, target)) in blocked:
                row = rows[i, len(anchors)]
                row.pop("quality", None)
                row["reason"] = "native_mapping_mismatch"
        direct = rows[0, len(anchors)]
        route = (parent_id, target) if "quality" in direct else None
        minimum = anchor_quality_floor(direct.get("quality"), cfg)
        if minimum is not None:
            links = [
                (-r["quality"], anchors[i])
                for (i, _), r in rows.items()
                if i and "quality" in r and r["quality"] >= minimum
            ]
            if links:
                _, anchor = min(links)
                route = (*prefixes[anchor], target)
            elif remaining >= 2:
                route = (
                    _repair(
                        parent_id,
                        target,
                        views,
                        direct,
                        cfg,
                        pocket,
                        remaining,
                        helper,
                        existing,
                        blocked,
                    )
                    or route
                )
        if route is None:
            # A missing direct mapping is not conclusive while a longer
            # intermediate path is still outside the current allocation.
            underfunded = (
                cfg.intermediates != "off"
                or bool(set(existing.values()) - prefixes.keys() - {target})
            ) and remaining <= cfg.max_intermediates_per_path
            rejected[target] = "insufficient_path_budget" if underfunded else direct["reason"]
            continue
        needed = {frozenset(pair) for pair in pairwise(route)} - used
        if len(needed) > remaining:
            rejected[target] = "insufficient_path_budget"
            continue
        paths[target] = route
        used.update(needed)
    selected = {name: poses[name] for route in paths.values() for name in route}
    for name in selected.keys() & candidates.keys() - paths.keys():
        rejected[name] = "intermediate_only"
    return paths, selected, rejected


def plan(
    work: Path,
    *,
    receptor: Path,
    parent_id: str,
    parent: Chem.Mol,
    candidates: dict[str, Chem.Mol],
    config: Config,
    max_edges: int,
    intermediate_pose: Callable[[str, Chem.Mol], Chem.Mol | None],
    max_endpoints: int | None = None,
    max_closures: int | None = None,
    audit: Callable | None = None,
    excluded=(),
    prefer_history=False,
    helper_only: frozenset[str] = frozenset(),
    docking_parent_id: str | None = None,
) -> NativePlan | None:
    """Plan one parent in priority order. max_closures is the remaining repair
    allowance before this job's intermediate overhead. Candidates in helper_only
    can connect targets but cannot become endpoints. Resume reopens the original plan.
    """
    if not helper_only.issubset(candidates):
        raise ValueError("Missing pose for a bridge-only candidate")
    if parent_id in candidates or max_edges < 0 or (max_closures is not None and max_closures < 0):
        raise ValueError("Invalid native planning inputs")
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    signature = [
        (k, Chem.MolToMolBlock(mol)) for k, mol in [(parent_id, parent), *candidates.items()]
    ]
    receptor_hash = digest(receptor)
    settings = config.model_dump(mode="json")
    blocked = {frozenset(e) for e in excluded}
    identity = [receptor_hash, signature, settings]
    helper_identity = [receptor_hash, signature[0], settings]
    # Multiple unmeasured templates can share the seed as their FEP anchor.
    # Their helpers must use independent docking poses and checkpoint IDs.
    if docking_parent_id is not None and docking_parent_id != parent_id:
        reference = {"docking_parent_id": docking_parent_id}
        identity.append(reference)
        helper_identity.append(reference)
    if helper_only:
        identity.append({"helper_only": sorted(helper_only)})
    if audit is not None:
        identity.extend(
            [
                max_edges,
                max_endpoints,
                max_closures,
                sorted(sorted(e) for e in blocked),
                prefer_history,
            ]
        )
    request = _key(identity)
    # Admission is rechecked by the ledger even when the remaining budget
    # changed after a crash between reservation and recording the result.
    root = work / "map"
    with engine_lock(work, "plan"):
        if root.exists():
            return _load(work, request, config, audited=audit is not None)
        limit, edge_cap, allowance = planning_caps(config)
        if max_endpoints is not None:
            limit = min(limit, max_endpoints)
        if not candidates or limit < 1 or not max_edges:
            return None
        workers = config.resources.cpu_workers
        cfg = Settings(
            **config.mapping.model_dump(),
            seed=config.seed,
            workers=cpu_workers(workers, auto_limit=8),
            budget=min(max_edges, edge_cap),
        )
        pocket = read_pocket(receptor, _fixed_pose(parent_id, parent))
        # A helper's docking seed and ledger entry depend on its ID. Bind
        # them to the same parent pose even if the shortlist changes.
        namespace = _key(helper_identity)
        if max_closures is not None:
            allowance = min(allowance, max_closures)
        failures = []
        cache = {}
        defer = False

        def dock(name, mol):
            if name not in cache:
                cache[name] = intermediate_pose(name, mol)
            return cache[name]

        # Only publish a bundle that passes in its actual engine order. Every
        # retry removes at least one edge from this finite graph.
        while True:
            if defer:
                # Let the caller price a previously paid prefix before spending
                # the last edge on a lower-ranked or multi-edge alternative.
                paths, active, rejected = {}, {}, dict.fromkeys(candidates, "retry_with_history")
            else:
                paths, active, rejected = _select(
                    parent_id,
                    parent,
                    candidates,
                    pocket,
                    cfg,
                    limit,
                    config,
                    dock,
                    namespace,
                    blocked,
                    helper_only=helper_only,
                )
            closures = _closures(paths, active, pocket, cfg, allowance, blocked)
            with TemporaryDirectory(dir=work) as tmp:
                folder = Path(tmp) / "map"
                if paths:
                    export_routes(
                        active,
                        parent_id=parent_id,
                        receptor=receptor,
                        destination=folder,
                        paths=paths,
                        cfg=cfg,
                        closures=tuple((c["a"], c["b"]) for c in closures),
                    )
                    if audit is not None and (issues := audit(folder)):
                        for issue in issues:
                            pair = frozenset((issue["a"], issue["b"]))
                            if pair in blocked or pair not in _primary_edges(paths) | {
                                frozenset((c["a"], c["b"])) for c in closures
                            }:
                                raise ValueError("Unexpected rejected mapping edge")
                            blocked.add(pair)
                            failures.append(issue)
                            if (
                                prefer_history
                                and parent_id in pair
                                and pair.intersection(candidates)
                            ):
                                defer = True
                        continue
                else:
                    folder.mkdir()
                _write(
                    folder / "leadopt-plan.json",
                    {
                        "id": _key([work.name, request]),
                        "request": request,
                        "parent": parent_id,
                        "paths": paths,
                        "closures": closures,
                        "repair_allowance": allowance,
                        "rejected": rejected,
                        **(
                            {
                                "mapping_failures": failures,
                                "mapping_evidence_sha256": _key(
                                    [request, failures, rejected, paths]
                                ),
                            }
                            if audit is not None
                            else {}
                        ),
                        "manifest_sha256": digest(folder / "common/manifest.json")
                        if paths
                        else None,
                    },
                )
                folder.rename(root)
                break
        return _load(work, request, config, audited=audit is not None)


def _verify_native(path: Path, expected: dict[tuple[str, str], ExpectedEdge]) -> None:
    """Check fingerprints with the same native loader as run_rbfe, outside the controller."""
    worker = Path(__file__).with_name("_native_check.py")
    result = subprocess.run(
        ["cufep-python", "-I", str(worker), str(path)],
        cwd=path.parent,
        env={**os.environ, "RDK_USE_LEGACY_STEREO_PERCEPTION": "1", "CUDA_VISIBLE_DEVICES": ""},
        input=json.dumps(list(expected)),
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise ValueError(f"cuFEP native readback failed ({result.returncode}): {detail}")


def _guard(job: NativePlan):
    root = job.work / "map"
    if digest(root / "common/manifest.json") != job.manifest_sha256:
        raise ValueError("FastMapper inputs changed before launch")
    if set(job.calculations.values()) != set(job.edges) or len(job.calculations) != len(job.edges):
        raise ValueError("Missing or duplicate calculation identity")
    component = _audit(root, set(job.edges))
    manifest = _read(root / "common/manifest.json")
    labels = {v["id"]: k for k, v in manifest["ligands"].items()}
    expected = {
        (labels[a], labels[b]): ExpectedEdge(key, a, b) for key, (a, b) in job.calculations.items()
    }
    # The upstream launcher loads a component whose implicit backend fallback
    # is OpenMM. Leave that entire validated inventory intact; derive one
    # separate file that changes only the fallback, never sampling settings.
    strict = _read(component)
    strict["backend"]["fallback"] = "none"
    path = component.parent / "leadopt-strict.yaml"
    if not path.exists():
        _write(path, strict)
    if path.is_symlink() or _read(path) != strict:
        raise ValueError("Unexpected changes in the strict production config")
    _verify_native(path, expected)
    return path, expected


def execute(
    job: NativePlan,
    *,
    config: Config,
    protocol: str,
    run: Callable,
    reserve: Callable[[NativePlan], None],
) -> QCReport:
    """Preflight, charge once through the ledger, resume cuFEP and consume only QC-passing edges.

    The caller's runner assigns the GPUs before spawning each process and raises
    on failure. The ledger callback must be idempotent for the calculation IDs.
    """
    if not protocol or not job.edges:
        raise ValueError("Expected a protocol fingerprint and nonempty network")
    root = job.work / "map"
    folder = root / "cufep"
    summary = folder / "runs/0001/summary.json"
    completed = job.work / "production.json"
    analyzed = job.work / "analysis.json"
    frozen = job.work / "partial.json"
    gpus = config.resources.rbfe_gpu_limit
    with engine_lock(job.work, "execute"):
        published = completed.exists() or analyzed.exists() or frozen.exists()
        if published and not (job.work / "launch.json").is_file():
            raise ValueError("Missing launch record for published cuFEP results")
        has_report = (folder / "report.json").exists()
        if has_report and not published and recorded_rejection(job):
            # A partial inventory is as final as a fully rejected one. A
            # missing shared charge file cannot make this graph executable.
            raise PreparationError(f"Native preparation already rejected this network: {folder}")
        if not has_report or not (root / "common/charges/cufep.json").exists():
            if published:
                raise ValueError("Missing preparation for published cuFEP results")
            if has_report:
                existing = _read(folder / "report.json")
                if (
                    not isinstance(existing, dict)
                    or existing.get("engine") != "cufep"
                    or existing.get("manifest_sha256") != job.manifest_sha256
                    or not isinstance(existing.get("prepared"), list)
                    or not existing["prepared"]
                    or existing.get("failed") != []
                    or existing.get("pruned") != []
                ):
                    raise ValueError("Invalid or conflicting native rejection record")
            try:
                run(
                    [
                        "fastmapper-fep",
                        "prepare",
                        "--input",
                        str(root),
                        "--engine",
                        "cufep",
                        "--platform",
                        "cuda",
                        "--preflight",
                        "all",
                        "--smoke-test",
                        "representative",
                    ],
                    cwd=job.work,
                    stage="prepare",
                    gpus=gpus,
                )
            except subprocess.CalledProcessError as exc:
                raise PreparationError(
                    f"Native preflight failed ({exc.returncode}): {folder}"
                ) from exc

        # Keep publication locked between the full validated.json audit and launch.
        with engine_lock(root, "cufep"):
            try:
                path, expected = _guard(job)
            except (
                OSError,
                KeyError,
                IndexError,
                TypeError,
                AttributeError,
                RuntimeError,
                ValueError,
            ) as exc:
                raise PreparationError(f"Rejected native component: {exc}") from exc
            record = {
                "protocol": protocol,
                "config": digest(path),
                "inputs": digest(folder / "validated.json"),
                "calculations": list(job.calculations),
            }
            launch = job.work / "launch.json"
            if launch.exists():
                if _read(launch) != record:
                    raise ValueError("Native protocol, inputs or calculation IDs changed on resume")
            else:
                if summary.exists():
                    raise ValueError("Unowned cuFEP output before reservation")
                _write(launch, record)

            def read_results() -> QCReport:
                return read_summary(
                    summary,
                    expected=expected,
                    protocol=protocol,
                    require_sufficient_samples=config.rbfe.require_sufficient_samples,
                )

            if frozen.exists():
                # A successful sibling may already have supplied the parent
                # for later generations. Its job cannot be run a second time.
                if completed.exists() or analyzed.exists() or summary.is_symlink():
                    raise ValueError("Conflicting partial cuFEP result")
                audit_resolved(path, gpus)
                marker = _read(frozen)
                if marker.get("summary_sha256") != digest(summary):
                    raise ValueError("Changed partial cuFEP summary")
                partial = read_results()
                if (
                    not partial.observations
                    or not partial.execution_error
                    or marker.get("execution_error") != partial.execution_error
                ):
                    raise ValueError("Invalid partial cuFEP result")
                return partial
            if analyzed.exists() and not completed.exists():
                raise ValueError("Missing production record for analyzed cuFEP results")
            if not completed.exists():
                previous = summary.stat() if summary.is_file() else None

                def fresh_summary() -> bool:
                    # cuFEP publishes a new inode via os.replace on every run.
                    return (
                        not summary.is_symlink()
                        and summary.is_file()
                        and (previous is None or not os.path.samestat(previous, summary.stat()))
                    )

                reserve(job)
                # Explicit logical indices force cuFEP to validate the whole
                # UUID mask instead of silently scheduling on zero devices.
                try:
                    run(
                        [
                            "cufep",
                            "rbfe",
                            "run",
                            path.name,
                            "--gpus",
                            ",".join(map(str, range(gpus))),
                        ],
                        cwd=folder,
                        stage="rbfe",
                        gpus=gpus,
                    )
                except subprocess.CalledProcessError as error:
                    # Exit 1 can mean either a fatal CLI error or a completed
                    # network with failed jobs. cuFEP publishes via os.replace.
                    # Never accept a previous invocation's summary on resume.
                    if error.returncode != 1 or not fresh_summary():
                        raise
                    try:
                        audit_resolved(path, gpus)
                        partial = read_results()
                    except (OSError, TypeError, ValueError) as invalid:
                        raise error from invalid
                    if partial.execution_error is None:
                        raise
                    if partial.observations:
                        _write(
                            frozen,
                            {
                                "summary_sha256": digest(summary),
                                "execution_error": partial.execution_error,
                            },
                        )
                    # Keep the run's own exclusions. Do not mark it complete
                    # or analyze older leg files in place of the failed legs.
                    return partial
                if not fresh_summary():
                    raise ValueError("Expected a fresh cuFEP summary after production")
                _write(completed, {"summary_sha256": digest(summary)})
            if _read(completed) != {"summary_sha256": digest(summary)}:
                raise ValueError("cuFEP summary changed after production")
            audit_resolved(path, gpus)
            if not analyzed.exists():
                # Pinned analyze without --write reads the results; run already
                # wrote summary.json, including failures from that invocation.
                run(["./analyze.sh"], cwd=folder, stage="analyze", gpus=0)
                _write(analyzed, _read(completed))
            if _read(analyzed) != _read(completed) or _read(analyzed) != {
                "summary_sha256": digest(summary)
            }:
                raise ValueError("Unexpected analysis summary")
            return read_results()
