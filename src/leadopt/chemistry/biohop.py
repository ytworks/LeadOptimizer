"""Single-site BioIsosterHopping edits rooted in the current comparison pose."""

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem.rdEnumerateStereoisomers import StereoisomerEnumerator

from leadopt.chemistry.generate import _ELEMENTS, _heavy, core_signature
from leadopt.chemistry.poses import Box, core_rmsd
from leadopt.chemistry.screening import screen
from leadopt.config import Config
from leadopt.state import digest, key

_LOCK = Path(__file__).resolve().parents[3] / "docker/dependencies.lock.json"
_REPO = "ytworks/BioIsosterHopping"


@dataclass(frozen=True)
class Variant:
    mol: Chem.Mol
    smiles: str
    fixed: tuple[int, ...]
    routes: tuple[dict, ...]
    reason: str
    filter_reasons: tuple[str, ...]

    @property
    def valid_routes(self) -> tuple[dict, ...]:
        """Origins compatible with this seed's actual fixed atom correspondence."""
        return tuple(r for r in self.routes if not r["reason"] and tuple(r["fixed"]) == self.fixed)


@cache
def _catalog():
    from biohop.catalog import DATA, Catalog

    package = DATA.parent
    try:
        lock = json.loads(_LOCK.read_bytes())
        files = {
            str(p.relative_to(package)): digest(p)
            for p in [*package.glob("*.py"), *DATA.glob("*.csv")]
        }
        if key(files) != lock["sha256"]["biohop"]:
            raise ValueError("BioIsosterHopping source or catalog digest mismatch")
        db = Catalog()
        return db, {
            "repository": _REPO,
            "commit": lock["repositories"][_REPO],
            "source_sha256": key(files),
            "catalog_sha256": key({p: h for p, h in files.items() if p.startswith("data/")}),
            **db.validate(),
        }
    except (OSError, KeyError, TypeError, RuntimeError) as exc:
        raise ValueError(f"Invalid BioIsosterHopping catalog or lock: {exc}") from exc


def _rules(db, options):
    from biohop.generate import select

    return tuple(select(db, extended=options.extended, reverse=options.reverse))


def catalog_report(config: Config) -> dict:
    options = config.biohop
    if not options.enabled:
        return {"enabled": False}
    db, info = _catalog()
    count = len(_rules(db, options))
    if not count:
        raise ValueError("No BioIsosterHopping rules selected")
    return {
        **info,
        "enabled": True,
        "selected_rules": count,
        "extended": options.extended,
        "reverse": options.reverse,
    }


def _products(parent, rule, errors, protected):
    # The upstream string-only enumerator drops react_atom_idx. Use the same
    # reaction and product checks before projecting that map into SMILES order.
    from biohop.chemistry import checked_product, compile_reaction

    reaction = compile_reaction(rule["reaction_smarts"])
    query = reaction.GetReactantTemplate(0)
    anchors = {a.GetAtomMapNum(): a.GetIdx() for a in query.GetAtoms() if a.GetAtomMapNum()}
    for (product,) in reaction.RunReactants((parent,), maxProducts=0):
        try:
            result = checked_product(parent, product, query, anchors)
        except (ValueError, RuntimeError) as exc:
            errors.add((rule["rule_id"], str(exc)))
            continue
        if result is None:
            continue
        text, site = result
        for isomer, smiles in _stereoisomers(product, text, protected):
            # Stereochemistry can change canonical SMILES order. Derive the
            # retained atom correspondence separately for every isomer.
            order = json.loads(isomer.GetProp("_smilesAtomOutputOrder"))
            child = Chem.MolFromSmiles(smiles)
            if child is None or core_signature(isomer, order) != core_signature(
                child, range(child.GetNumAtoms())
            ):
                raise ValueError("BioIsosterHopping product atom order mismatch")
            mapping = [
                [idx, atom.GetIntProp("react_atom_idx")]
                for idx, old in enumerate(order)
                if (atom := isomer.GetAtomWithIdx(old)).HasProp("react_atom_idx")
            ]
            yield child, smiles, site, mapping


def _stereoisomers(product, text, protected):
    """Keep disallowed, unresolved products in the seed ledger for diagnosis."""
    if protected is None:
        yield product, text
        return

    def new_center(info):
        if (
            info.type != Chem.StereoType.Atom_Tetrahedral
            or info.specified != Chem.StereoSpecified.Unspecified
        ):
            return False
        atom = product.GetAtomWithIdx(info.centeredOn)
        return (
            not atom.HasProp("react_atom_idx") or atom.GetIntProp("react_atom_idx") not in protected
        )

    unknown = [
        s
        for s in Chem.FindPotentialStereo(product)
        if s.specified != Chem.StereoSpecified.Specified
    ]
    if not 1 <= len(unknown) <= 2 or not all(map(new_center, unknown)):
        yield product, text
        return
    for isomer in StereoisomerEnumerator(product, verbose=False):
        yield isomer, Chem.MolToSmiles(isomer)


def _eligibility(mol, blocked):
    if len(Chem.GetMolFrags(mol)) != 1 or any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        return "invalid_structure"
    if Chem.GetFormalCharge(mol):
        return "nonzero_charge"
    if any(a.GetSymbol() not in _ELEMENTS for a in mol.GetAtoms()):
        return "unsupported_element"
    if any(s.specified != Chem.StereoSpecified.Specified for s in Chem.FindPotentialStereo(mol)):
        return "undefined_stereo"
    if any(mol.HasSubstructMatch(q, useChirality=True) for q in blocked):
        return "forbidden_smarts"
    return ""


def enumerate_variants(
    parent: Chem.Mol, fixed: tuple[int, ...], config: Config
) -> tuple[list[Variant], list[dict]]:
    """Keep every distinct product and rule/site, including rejected seed origins."""
    if not config.biohop.enabled:
        return [], []
    db, _ = _catalog()
    parent = _heavy(parent)
    parent.RemoveAllConformers()
    original = core_signature(parent, fixed)
    source = Chem.MolToSmiles(parent)
    protected = None
    if config.biohop.enumerate_new_stereocenters:
        protected = set(fixed) | {
            s.centeredOn
            for s in Chem.FindPotentialStereo(parent)
            if s.type == Chem.StereoType.Atom_Tetrahedral
        }
    errors = set()
    products = {}
    blocked = [Chem.MolFromSmarts(s) for s in config.structural_filters.forbidden_smarts]
    for rule in _rules(db, config.biohop):
        rid = rule["rule_id"]
        for child, text, site, mapping in _products(parent, rule, errors, protected):
            if text == source:
                continue
            _, routes = products.setdefault(text, (child, {}))
            retained = {j: i for i, j in mapping}
            mapped = [retained[i] for i in fixed if i in retained]
            valid = len(mapped) == len(fixed) and original == core_signature(child, mapped)
            route = {
                "rule_id": rid,
                "atom_indices": list(site),
                "reference_ids": [entry["reference_id"] for entry in db.evidence[rid]],
                "direction": rule["direction"],
                "mapping": mapping,
                "fixed": mapped if valid else [],
                "reason": "" if valid else "fixed_core_mismatch",
            }
            routes.setdefault((rid, site, tuple(map(tuple, mapping))), route)
    variants = []
    for text, (child, routes) in sorted(products.items()):
        paths = tuple(
            sorted(
                routes.values(),
                key=lambda r: (r["reason"], r["rule_id"], r["atom_indices"], r["mapping"]),
            )
        )
        best = paths[0]
        reason = best["reason"] or _eligibility(child, blocked)
        alerts = () if reason else screen(child, config.predock_filter)
        if alerts:
            reason = "predock_filtered"
        variants.append(Variant(child, text, tuple(best["fixed"]), paths, reason, alerts))
    return variants, [{"rule_id": rid, "reason": msg} for rid, msg in sorted(errors)]


def pose_for_variant(
    variant: Variant,
    parent: Chem.Mol,
    receptor: Path,
    box: Box,
    seed_pose: Chem.Mol,
    seed_core: tuple[int, ...],
    config: Config,
    seed: int,
) -> Chem.Mol:
    """Build a constrained input for FLOWR. Never use this pose for scoring."""
    from fastmapper import atoms
    from fastmapper.pose import assess_pose, generate_poses, read_pocket

    if variant.reason:
        raise ValueError(variant.reason)
    template = _heavy(parent)
    pocket = read_pocket(receptor, template)
    mappings = [
        [tuple(pair) for pair in route["mapping"]]
        for route in variant.valid_routes
        if len(route["mapping"]) >= 3
    ]
    if not mappings:
        raise ValueError("insufficient_retained_atoms")
    if core_signature(_heavy(seed_pose), seed_core) != core_signature(variant.mol, variant.fixed):
        raise ValueError("fixed_core_mismatch")
    try:
        poses = generate_poses(
            variant.mol,
            template,
            mappings,
            pocket,
            num_confs=config.biohop.num_conformers,
            seed=seed,
        )
    except RuntimeError as exc:
        raise ValueError(f"BioIsosterHopping pose generation failed: {exc}") from exc
    reason = "no_pose"
    for pose, metrics in poses:
        if atoms.indexed_identity(pose) != atoms.indexed_identity(variant.mol):
            raise ValueError("variant_structure_changed")
        if (
            not pose.GetConformer().Is3D()
            or not np.isfinite(pose.GetConformer().GetPositions()).all()
        ):
            reason = "invalid_coordinates"
        elif not box.contains(pose):
            reason = "outside_box"
        elif assess_pose(pose, pocket)["clashes"]:
            reason = "receptor_clash"
        elif (
            core_rmsd(pose, template, [mappings[metrics["mapping_rank"]]])
            > config.docking.max_parent_core_rmsd_A
        ):
            reason = "parent_core_rmsd"
        elif (
            seed_core
            and core_rmsd(seed_pose, pose, [list(zip(seed_core, variant.fixed, strict=True))])
            > config.generation.max_fixed_core_rmsd_A
        ):
            reason = "fixed_core_rmsd"
        else:
            return pose
    raise ValueError(reason)
