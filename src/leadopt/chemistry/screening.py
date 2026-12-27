"""Structural checks for generated molecules prior to template docking."""

from collections import Counter
from functools import cache
from itertools import combinations
from math import isfinite

from rdkit import Chem
from rdkit.Chem import FilterCatalog, rdMolDescriptors

from leadopt.chemistry.generate import _ELEMENTS
from leadopt.chemistry.properties import calculate_properties
from leadopt.config import PredockFilter

_BOND = Chem.BondType
_UNSATURATED = frozenset((_BOND.DOUBLE, _BOND.TRIPLE, _BOND.AROMATIC))


@cache
def pains_catalog():
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(params.FilterCatalogs.PAINS)
    return FilterCatalog.FilterCatalog(params)


def _query(expression: str) -> Chem.Mol:
    pattern = Chem.MolFromSmarts(expression)
    if pattern is None:
        raise RuntimeError(f"Invalid structural alert {expression}")
    return pattern


# Check local charges even for a net-neutral molecule.
_ION = _query("[-1&!$(*~[+1,+2,+3,+4]),+1&!h0&!$(*~[-1,-2,-3,-4])]")
_IMINE = _query("[#7]=[#6]")
_PARTNER = "[#6,#7,#8,#16]"
_TETRA = _query("C" + f"({_PARTNER})" * 3 + _PARTNER)
_AROMATIC_BRIDGES = tuple(_query(f"a1aaa2aa1{link}2") for link in ("aa", "A=A"))


def _alerts():
    # Uppercase symbols select aliphatic atoms. Atomic numbers include aromatic sites.
    yield from (
        "[Br,I]",
        "[F,Cl,Br,I][CH2;X4]",
        "[F,Cl,Br,I,#7,#8]N",
        "n[N,O,S]",
        "[#8]~[#8]",
        "[#7,#8,#32][#8,#32][#7,#8,#32]",
        "[N;v2;D2;+]",
        "[N;v3;+]",
        "[N+]C=O",
        "[N+,N+0]=O",
        "[N+]#*",
        "N=[N+]",
        "N=S",
        "S=[#16]",
        "S#[C,N]",
        "[C,N,O][C+]=C",
        "N=C",
        "NC=C",
        "C=C=C",
        "C=CC=C",
        "[c,n]C=C",
        "[CH2]=C*",
        "[CH2]=[#6]",
        "[NH,NH2]C[#7]",
        "[N&!H0&v3,N&!H0&+&v4,O&H1&+0,S&H1&+0,n&H1&+0]C[N,O]",
        "[N&!H0&v3,N&!H0&+&v4,O&+0,S&+0]C=C",
    )
    for chain in ("NNN", "NON", "ONN"):
        yield "~".join(chain)
    yield "~".join(["[#7,#8]"] * 5)
    # Ring and fusion alerts.
    yield from (
        "[#6,#7,#8;R][C;R]([#6,#7,#8;R])=[C;R]",
        "[*;R]#[#6;R]",
        "[#16;r3]",
        "O=C1CC1",
        "[OH,NH2]C1CC1",
        "C1[O,N,S]C[O,N,S]1",
        "N1=NCOC1",
        "C1CN=SC1",
        "C1cccC1",
        "[OH,NH2]c1c[nH]c2ccccc12",
        "n1nn[c,n][c,n][c,n]1",
        "n1n[c,n]n[c,n][c,n]1",
        "[cH]1nocc1",
        "a1aaa1",
        "[C;H1,H2]1aaA=A1",
        "[C;H1,H2]1aaaa1",
        "A1A(A2)A12",
        "A1A2A(A2)A1",
        "A1A2A(AA2)A1",
        "[C;R]1=[C;R]-[C;R]=[C;R]-A1",
        "[C;R]1=[C;R]-[C;R]=[C;R]-[A;h1]-[A;h1]1",
        "[C,N]1=[C,N][C,N]([C,N]=CC=[C,N]2)[C,N]2[C,N]=[C,N]1",
    )
    for size in (3, 4):
        yield f"[A;r{size}]=[A;r{size}]"
        yield f"[a;r{size}]1[a;r{size}]" + ("[A;r3]" if size == 3 else "[A;r4]~[A;r4]") + "1"
    for prefix, suffix, lengths in (
        ("aaa", "aa", (2, 3, 5)),
        ("aa", "aa", range(2, 6)),
        ("aa", "aaa", range(1, 6)),
    ):
        for length in lengths:
            yield f"a1{prefix}({'A' * length}2){suffix}12"
    for before, after in (("c", "ccc"), ("cc", "cc")):
        yield f"[n,o,s]1{before}([O,N,$([S;X2])][#6]){after}1"


_UNSTABLE = tuple(map(_query, _alerts()))


def _strained(mol, rings):
    for ring in rings:
        if len(ring) in (3, 4):
            for i, j in combinations(ring, 2):
                bond = mol.GetBondBetweenAtoms(i, j)
                if bond is not None and bond.GetBondType() in _UNSATURATED:
                    return True
    return False


def _bridge_violation(mol: Chem.Mol) -> bool:
    # Count endpoints over all overlapping ring paths before checking bonds.
    rings = mol.GetRingInfo().BondRings()
    incidence = Counter()
    for first, second in combinations(map(set, rings), 2):
        shared = first & second
        if len(shared) >= 2:
            for index in shared:
                bond = mol.GetBondWithIdx(index)
                incidence.update((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
    for index, degree in incidence.items():
        if degree == 1 and any(
            b.GetBondType() in (_BOND.AROMATIC, _BOND.DOUBLE)
            for b in mol.GetAtomWithIdx(index).GetBonds()
        ):
            return True

    if any(mol.HasSubstructMatch(q) for q in _AROMATIC_BRIDGES):
        return True
    # Fused junctions have an adjacent junction of the same aromaticity.
    junctions = {False: set(), True: set()}
    check = set()
    for atom in mol.GetAtoms():
        index = atom.GetIdx()
        if atom.GetIsAromatic():
            if sum(n.GetIsAromatic() for n in atom.GetNeighbors()) >= 3:
                junctions[True].add(index)
                check.add(index)
        elif atom.IsInRing():
            bonds = [b.GetBondType() for b in atom.GetBonds() if b.IsInRing()]
            if len(bonds) >= 3:
                junctions[False].add(index)
                if _BOND.DOUBLE in bonds:
                    check.add(index)
    for index in check:
        atom = mol.GetAtomWithIdx(index)
        neighbors = (n.GetIdx() for n in atom.GetNeighbors())
        if junctions[atom.GetIsAromatic()].isdisjoint(neighbors):
            return True
    return False


def _allowed_sulfur(atom: Chem.Atom) -> bool:
    charge = atom.GetFormalCharge()
    if abs(charge) > 1:
        return False
    neighbors = {_BOND.SINGLE: [], _BOND.DOUBLE: []}
    for bond in atom.GetBonds():
        kind = bond.GetBondType()
        if kind not in neighbors:
            return False
        neighbors[kind].append(bond.GetOtherAtom(atom).GetAtomicNum())
    singles, doubles = neighbors[_BOND.SINGLE], neighbors[_BOND.DOUBLE]
    adjusted = len(singles) - charge
    if (adjusted, len(doubles)) == (0, 1):
        return True
    if 6 in doubles:
        return False
    return (adjusted == 2 and len(doubles) <= 2) or (
        len(singles) == 6 and not doubles and singles.count(9) >= 4
    )


def _sulfur_alert(mol):
    explicit = Chem.Mol(mol)
    Chem.SanitizeMol(explicit)
    Chem.Kekulize(explicit)
    explicit = Chem.AddHs(explicit)
    return any(not _allowed_sulfur(a) for a in explicit.GetAtoms() if a.GetAtomicNum() == 16)


def screen(mol: Chem.Mol, rules: PredockFilter) -> tuple[str, ...]:
    """Collect every matching rule without changing input coordinates or charge."""
    if not rules.enabled:
        return ()
    m = Chem.RemoveHs(mol)
    rings = m.GetRingInfo().AtomRings()
    reasons = []
    if any(a.GetSymbol() not in _ELEMENTS for a in m.GetAtoms()):
        reasons.append("element")
    if rules.max_ring_size is not None and any(len(r) > rules.max_ring_size for r in rings):
        reasons.append("max_ring_size")
    if rules.charged and m.HasSubstructMatch(_ION):
        reasons.append("charged")
    if rules.unstable_rings and _strained(m, rings):
        reasons.append("unstable_rings")
    if rules.quaternary and m.HasSubstructMatch(_TETRA):
        reasons.append("quaternary")
    if rules.imine and m.HasSubstructMatch(_IMINE):
        reasons.append("imine")
    if rules.unstable_structure and any(m.HasSubstructMatch(q) for q in _UNSTABLE):
        reasons.append("unstable_structure")
    if rules.bredt_rule and _bridge_violation(m):
        reasons.append("bredt_rule")
    if rules.sulfur_cation or rules.unstable_sulfur:
        sulfur = [a for a in m.GetAtoms() if a.GetAtomicNum() == 16]
        charged = [a for a in sulfur if a.GetFormalCharge() == 1]
        if rules.sulfur_cation and charged:
            balance = 1 + sum(a.GetFormalCharge() for a in charged[-1].GetNeighbors())
            if balance:
                reasons.append("sulfur_cation")
        if rules.unstable_sulfur and sulfur and _sulfur_alert(m):
            reasons.append("unstable_sulfur")
    if (
        rules.max_bridgeheads is not None
        and rdMolDescriptors.CalcNumBridgeheadAtoms(m) > rules.max_bridgeheads
    ):
        reasons.append("max_bridgeheads")
    if rules.exclude_pains and pains_catalog().HasMatch(m):
        reasons.append("pains")
    if rules.minimums:
        values = calculate_properties(m)
        reasons.extend(
            f"min_{key}"
            for key, low in sorted(rules.minimums.items())
            if not isfinite(values[key]) or values[key] < low
        )
    return tuple(reasons)
