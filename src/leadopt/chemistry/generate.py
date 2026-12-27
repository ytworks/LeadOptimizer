"""Deterministic, one-site RDKit edits. Atom indices refer to RemoveHs order."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import zip_longest
from random import Random

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.rdEnumerateStereoisomers import StereoisomerEnumerator

from leadopt.config import Config, PredockFilter

RULESET_VERSION = "rdkit-local/2"
# Rooted SMILES, with a single bond into the first atom. Compose up to three
# linkers and a terminal group. The empty cap shortens a branch to hydrogen.
_LINKERS = (
    "C",
    "N",
    "O",
    "S",
    "C(C)",
    "C(F)",
    "C(Cl)",
    "C(O)",
    "C(N)",
    "N(C)",
    "C(=O)",
    "C#C",
    "C(F)(F)",
    "C(C)(C)",
    "S(=O)(=O)",
    "C(C)(O)",
    "C(C)(F)",
)
_CAPS = (
    "C",
    "N",
    "O",
    "F",
    "Cl",
    "Br",
    "C#N",
    "C#C",
    "C(=O)N",
    "C(=O)O",
    "C(F)(F)F",
    "C1CC1",
    "C1CCC1",
    "C1COC1",
    "C1CCCC1",
    "C1CCCCC1",
    "N1CCC1",
    "N1CCCC1",
    "N1CCCCC1",
    "N1CCOCC1",
    "c1ccccc1",
    "c1ccncc1",
    "c1cccnc1",
    "c1ncccc1",
    "c1ccoc1",
    "c1ccsc1",
    "c1nccs1",
    "c1ncco1",
)
_ELEMENTS = {"C", "N", "O", "S", "P", "F", "Cl", "Br"}
_BRANCHED = {"C(F)", "C(Cl)", "C(O)", "C(N)", "C(C)(O)", "C(C)(F)"}
_FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)


@dataclass(frozen=True)
class Proposal:
    mol: Chem.Mol
    smiles: str
    fixed: tuple[int, ...]
    site: str
    attempt: int


def _heavy(mol: Chem.Mol) -> Chem.Mol:
    heavy = Chem.RemoveHs(mol)
    for atom in heavy.GetAtoms():
        atom.SetAtomMapNum(0)
    return heavy


def canonical(mol: Chem.Mol) -> str:
    """Structure identity ignores ordinary explicit H and atom mapping labels."""
    return Chem.MolToSmiles(_heavy(mol), isomericSmiles=True)


def _fragment_groups(rng: Random, max_size: int, rules: PredockFilter):
    """Mix caps, ring sizes and linker depths before a small batch fills up."""
    links = [(s, Chem.MolFromSmiles(s).GetNumAtoms()) for s in _LINKERS]
    caps = [
        (s, Chem.MolFromSmiles(s).GetNumAtoms())
        for s in _CAPS
        if s != "Br" or not (rules.enabled and rules.unstable_structure)
    ]
    rng.shuffle(links)
    rng.shuffle(caps)
    rings = [(s, n) for s, n in caps if "1" in s]
    simple = [(s, n) for s, n in caps if "1" not in s]

    def compatible(previous, token):
        if previous.startswith(("N", "O", "S")) or previous in _BRANCHED:
            return token.startswith(("C", "c")) and token != "Cl" and token not in _BRANCHED
        if previous in ("C(=O)", "C#C"):
            return token not in ("F", "Cl", "Br")
        # Every attachment site and linker ends in C, N, O or S. Only a
        # halogen cap can keep these saturated linkers outside the alert.
        if rules.enabled and rules.quaternary and previous in ("C(C)(C)", "C(C)(O)"):
            return token in ("F", "Cl", "Br")
        return True

    def build(ends, size, depth, previous=""):
        if not depth:
            for token, cost in ends:
                if cost == size and compatible(previous, token):
                    yield token
            return
        for token, cost in links:
            if cost < size and compatible(previous, token):
                for tail in build(ends, size - cost, depth - 1, token):
                    yield token + tail

    def linked(ends, depths):
        largest = max(depths) * max(n for _, n in links) + max(n for _, n in ends)
        for size in range(1, min(max_size, largest) + 1):
            for depth in depths:
                yield from build(ends, size, depth)

    return (
        linked(simple, (0,)),
        (s for s, n in rings if n <= max_size),
        linked(rings, (1,)),
        linked(simple, (1, 2, 3)),
        linked(rings, (2, 3)),
    )


@dataclass(frozen=True)
class _Site:
    base: Chem.Mol
    anchor: int
    fixed: tuple[int, ...]
    label: str


def _sites(parent, fixed):
    """Keep a connected majority core, never cut rings or discard fixed atoms."""
    for atom in parent.GetAtoms():
        idx = atom.GetIdx()
        if (
            atom.GetSymbol() not in ("C", "N", "O", "S")
            or atom.GetFormalCharge()
            or atom.GetNoImplicit()
            or atom.GetNumExplicitHs()
            or (atom.GetIsAromatic() and atom.GetAtomicNum() != 6)
            or atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
            or any(b.GetStereo() != Chem.BondStereo.STEREONONE for b in atom.GetBonds())
        ):
            continue
        if atom.GetTotalNumHs():
            yield _Site(parent, idx, fixed, f"grow:{idx}")
        for bond in atom.GetBonds():
            if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
                continue
            cut = Chem.RWMol(parent)
            other = bond.GetOtherAtomIdx(idx)
            cut.RemoveBond(idx, other)
            remove = next(part for part in Chem.GetMolFrags(cut) if other in part)
            if len(remove) * 2 >= parent.GetNumAtoms() or set(remove).intersection(fixed):
                continue
            for i in sorted(remove, reverse=True):
                cut.RemoveAtom(i)
            remap = {
                i: j
                for j, i in enumerate(k for k in range(parent.GetNumAtoms()) if k not in remove)
            }
            yield _Site(
                cut.GetMol(), remap[idx], tuple(remap[i] for i in fixed), f"replace:{idx}:{other}"
            )


def _branches(parent, fixed, rng, delta, rules):
    sites = list(_sites(parent, fixed))
    rng.shuffle(sites)
    n = parent.GetNumAtoms()
    if not sites:
        return
    max_size = n + delta - min(site.base.GetNumAtoms() for site in sites)
    for site in sites:
        if 0 < n - site.base.GetNumAtoms() <= delta:
            yield site, Chem.Mol(site.base)

    def edits(texts):
        for text in texts:
            fragment = Chem.MolFromSmiles(text)
            yield from attach(fragment)

    def attach(fragment):
        for site in sites:
            count = site.base.GetNumAtoms()
            if abs(count + fragment.GetNumAtoms() - n) > delta:
                continue
            root = fragment.GetAtomWithIdx(0)
            anchor = site.base.GetAtomWithIdx(site.anchor)
            if anchor.GetAtomicNum() != 6 and root.GetAtomicNum() != 6:
                continue
            if root.GetSymbol() in ("F", "Cl", "Br") and any(
                b.GetBondType() == Chem.BondType.DOUBLE for b in anchor.GetBonds()
            ):
                continue
            edit = Chem.RWMol(site.base)
            edit.InsertMol(fragment)
            edit.AddBond(site.anchor, count, Chem.BondType.SINGLE)
            yield site, edit.GetMol()

    categories = _fragment_groups(rng, max_size, rules)
    for group in zip_longest(*(edits(texts) for texts in categories)):
        yield from (edit for edit in group if edit is not None)


def _hops(parent, fixed, rng):
    """Keep attachment directions by changing a single divalent linker or ring atom."""
    edits = []
    for a in parent.GetAtoms():
        i = a.GetIdx()
        if (
            i in fixed
            or a.GetDegree() != 2
            or a.GetFormalCharge()
            or a.GetNoImplicit()
            or a.GetNumExplicitHs()
        ):
            continue
        if a.GetIsAromatic():
            if a.GetSymbol() not in ("C", "N"):
                continue
            options = ("C", "N")
        elif all(b.GetBondType() == Chem.BondType.SINGLE for b in a.GetBonds()):
            options = (
                ("C", "N", "O", "S")
                if all(b.GetAtomicNum() == 6 for b in a.GetNeighbors())
                else ("C",)
            )
        else:
            continue
        for symbol in options:
            if symbol != a.GetSymbol():
                edits.append((i, symbol))
    rng.shuffle(edits)
    for i, symbol in edits:
        a = parent.GetAtomWithIdx(i)
        replacement = Chem.Atom(symbol)
        replacement.SetIsAromatic(a.GetIsAromatic())
        edit = Chem.RWMol(parent)
        edit.ReplaceAtom(i, replacement)
        kind = "ring" if a.IsInRing() else "linker"
        yield _Site(parent, i, fixed, f"{kind}:{i}"), edit.GetMol()


def _stereo(edits):
    for site, mol in edits:
        with rdBase.BlockLogs():
            error = Chem.SanitizeMol(mol, catchErrors=True)
        if (
            error
            or Chem.GetFormalCharge(mol)
            or any(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
        ):
            yield site, None
            continue
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        unknown = [
            s
            for s in Chem.FindPotentialStereo(mol)
            if s.specified != Chem.StereoSpecified.Specified
        ]
        if not unknown:
            yield site, mol
        elif len(unknown) <= 2 and all(s.type == Chem.StereoType.Atom_Tetrahedral for s in unknown):
            for isomer in StereoisomerEnumerator(mol, verbose=False):
                yield site, isomer
        else:
            yield site, None


def core_signature(mol, fixed):
    """Induced heavy graph in seed order, independent of external ordinary H.

    An RDKit tetrahedral tag is relative to bond order. Compare parity in
    fixed-neighbor order, then order any remaining neighbors canonically.
    Fragment SMILES alone loses chirality at a partially retained center.
    """
    positions = {index: pos for pos, index in enumerate(fixed)}
    atoms, bonds = [], []
    ranks = None
    for pos, index in enumerate(fixed):
        atom = mol.GetAtomWithIdx(index)
        tag = atom.GetChiralTag()
        if tag in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
            neighbors = [a.GetIdx() for a in atom.GetNeighbors()]
            if ranks is None and sum(i not in positions for i in neighbors) > 1:
                ranks = Chem.CanonicalRankAtoms(mol, includeAtomMaps=False)
            order = [
                positions[i] if i in positions else len(fixed) + (ranks[i] if ranks else 0)
                for i in neighbors
            ]
            swaps = sum(x > y for i, x in enumerate(order) for y in order[i + 1 :])
            if swaps % 2:
                tag = (
                    Chem.ChiralType.CHI_TETRAHEDRAL_CCW
                    if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW
                    else Chem.ChiralType.CHI_TETRAHEDRAL_CW
                )
        atoms.append(
            (
                atom.GetAtomicNum(),
                atom.GetIsotope(),
                atom.GetFormalCharge(),
                atom.GetIsAromatic(),
                tag,
            )
        )
        for bond in atom.GetBonds():
            other = positions.get(bond.GetOtherAtomIdx(index), -1)
            if other > pos:
                bonds.append((pos, other, bond.GetBondType(), bond.GetStereo()))
    return atoms, sorted(bonds)


def generate(
    parent: Chem.Mol,
    *,
    config: Config,
    fixed: tuple[int, ...],
    seed: int,
    seen: set[str],
    limit: int,
    max_attempts: int,
    progress: Callable[[int], None] | None = None,
    on_duplicate: Callable[[str, str], None] | None = None,
    on_outside: Callable[[int, str, str, str, float], None] | None = None,
) -> Iterator[Proposal]:
    """Yield distinct neighbors, consulting but never changing the caller's live seen set."""
    g = config.generation
    if g.provider != "rdkit_local":
        raise ValueError("Local generator requires provider rdkit_local")
    parent = _heavy(parent)
    parent.RemoveAllConformers()
    for prop in parent.GetPropNames():
        parent.ClearProp(prop)
    if Chem.GetFormalCharge(parent) or len(Chem.GetMolFrags(parent)) != 1:
        raise ValueError("Expected a single neutral parent")
    if any(a.GetSymbol() not in _ELEMENTS or a.GetNumRadicalElectrons() for a in parent.GetAtoms()):
        raise ValueError("Unsupported element or radical")
    if any(s.specified != Chem.StereoSpecified.Specified for s in Chem.FindPotentialStereo(parent)):
        raise ValueError("Undefined parent stereochemistry")
    if len(set(fixed)) != len(fixed) or any(not 0 <= i < parent.GetNumAtoms() for i in fixed):
        raise ValueError("Invalid fixed indices")
    core = core_signature(parent, fixed)
    blocked = [Chem.MolFromSmarts(s) for s in config.structural_filters.forbidden_smarts]
    reference = _FP.GetFingerprint(parent)
    emitted = {Chem.MolToSmiles(parent)}
    rng = Random(seed)
    branches = _stereo(
        _branches(parent, fixed, rng, g.max_heavy_atom_delta_from_parent, config.predock_filter)
    )
    hops = _stereo(_hops(parent, fixed, rng))
    fraction = g.local_scaffold_hop_fraction
    hop_count = count = 0
    limit = min(limit, g.proposals_per_parent, g.proposals_per_generation)
    for attempt in range(1, min(max_attempts, g.max_attempts_per_parent) + 1):
        if count >= limit:
            return
        hop = hop_count < int((count + 1) * fraction)
        item = next(hops, None) if hop else None
        if item is None:
            if fraction == 1:
                return
            hop = False
            item = next(branches, None)
            if item is None:
                return
        site, mol = item
        if progress:
            progress(attempt)
        if mol is None or any(mol.HasSubstructMatch(q, useChirality=True) for q in blocked):
            continue
        if fixed and core != core_signature(mol, site.fixed):
            continue
        text = Chem.MolToSmiles(mol, isomericSmiles=True)
        similarity = DataStructs.TanimotoSimilarity(reference, _FP.GetFingerprint(mol))
        if similarity < g.min_parent_tanimoto:
            if hop and on_outside:
                on_outside(attempt, site.label, text, "parent_similarity", similarity)
            continue
        if text in seen or text in emitted:
            if on_duplicate and text in seen:
                on_duplicate(text, site.label)
            continue
        count += 1
        hop_count += hop
        emitted.add(text)
        yield Proposal(mol, text, site.fixed, site.label, attempt)
