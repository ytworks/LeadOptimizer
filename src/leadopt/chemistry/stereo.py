"""Compare the stereochemistry of corresponding heavy atoms on the intact molecules."""

from collections import Counter

from rdkit import Chem

_TETRA = (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
_CIS = (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS)
_TRANS = (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS)


def _atom(atom):
    return atom.GetAtomicNum(), atom.GetIsotope(), atom.GetFormalCharge(), atom.GetIsAromatic()


def _branch(mol, center, index):
    """Root at the attachment, excluding the stereocenter and all other branches."""
    if index < 0:
        return ("H" if index == -1 else "lone pair", "")
    seen = {center, index}
    pending = [index]
    while pending:
        for atom in mol.GetAtomWithIdx(pending.pop()).GetNeighbors():
            if atom.GetIdx() not in seen:
                seen.add(atom.GetIdx())
                pending.append(atom.GetIdx())
    seen.remove(center)
    if any(mol.GetAtomWithIdx(i).GetAtomMapNum() for i in seen):
        mol = Chem.Mol(mol)
        for i in seen:
            mol.GetAtomWithIdx(i).SetAtomMapNum(0)
    text = Chem.MolFragmentToSmiles(mol, atomsToUse=list(seen), rootedAtAtom=index)
    bond = mol.GetBondBetweenAtoms(center, index)
    return (_atom(mol.GetAtomWithIdx(index)), bond.GetBondType()), text


def _neighbors(atom):
    indices = [a.GetIdx() for a in atom.GetNeighbors()]
    # RDKit places implicit H (or a lone pair) last in the bond order.
    if atom.GetTotalNumHs():
        indices.append(-1)
    elif len(indices) == 3 and atom.GetChiralTag() in _TETRA:
        indices.append(-2)
    return indices


def _correspondence(left, right, mapping):
    """Resolve unchanged ligands first. Infer a single remaining substitution."""
    before, after = _neighbors(left), _neighbors(right)
    local = {i: mapping[i] for i in before if i in mapping}
    a = [i for i in before if i not in local]
    b = [i for i in after if i not in local.values()]
    if len(a) != len(b):
        return None
    if len(a) > 1:
        # Independent canonical ranks can reverse when just one side chain grows.
        labels = [
            {i: _branch(atom.GetOwningMol(), atom.GetIdx(), i) for i in indices}
            for atom, indices in ((left, a), (right, b))
        ]
        for exact in (True, False):
            first, second = (
                {i: label[i] if exact else label[i][0] for i in group}
                for group, label in zip((a, b), labels, strict=True)
            )
            for key in set(first.values()) & set(second.values()):
                src = [i for i in a if first[i] == key]
                dst = [i for i in b if second[i] == key]
                if len(src) == len(dst) == 1:
                    local[src[0]] = dst[0]
                    a.remove(src[0])
                    b.remove(dst[0])
    if len(a) > 1:
        return None
    local.update(zip(a, b, strict=True))
    return local


def _same_atom(left, right, mapping, strict):
    tag, other = left.GetChiralTag(), right.GetChiralTag()
    if tag not in _TETRA or other not in _TETRA:
        return tag == other or (not strict and tag == Chem.ChiralType.CHI_UNSPECIFIED)
    local = _correspondence(left, right, mapping)
    if local is None:
        return False
    after = _neighbors(right)
    order = [after.index(local[i]) for i in _neighbors(left)]
    swaps = sum(x > y for i, x in enumerate(order) for y in order[i + 1 :])
    return (swaps % 2 == 0) == (tag == other)


def _same_bond(left, right, mapping, strict):
    tag, other = left.GetStereo(), right.GetStereo()
    if tag not in _CIS + _TRANS or other not in _CIS + _TRANS:
        return tag == other or (not strict and tag == Chem.BondStereo.STEREONONE)
    # E/Z and cis/trans are relative to GetStereoAtoms(), in begin/end order.
    # Changing one reference ligand reverses the label for the same geometry.
    refs = dict(zip((right.GetBeginAtomIdx(), right.GetEndAtomIdx()), right.GetStereoAtoms()))
    if len(refs) != 2 or len(left.GetStereoAtoms()) != 2:
        return False
    flipped = (tag in _CIS) != (other in _CIS)
    for atom, ref in zip((left.GetBeginAtom(), left.GetEndAtom()), left.GetStereoAtoms()):
        dst = mapping[atom.GetIdx()]
        local = _correspondence(atom, right.GetOwningMol().GetAtomWithIdx(dst), mapping)
        if local is None:
            return False
        flipped ^= local[ref] != refs[dst]
    return not flipped


class CoreSignature:
    """Keep external neighbors available until both sides of an edit are known."""

    def __init__(self, mol, indices):
        self.mol = mol
        self.indices = tuple(indices)
        self.atoms = [mol.GetAtomWithIdx(i) for i in self.indices]
        self.labels = [_atom(atom) for atom in self.atoms]
        positions = {i: pos for pos, i in enumerate(self.indices)}
        self.bonds = {}
        for pos, atom in enumerate(self.atoms):
            for bond in atom.GetBonds():
                other = positions.get(bond.GetOtherAtomIdx(atom.GetIdx()), -1)
                if other > pos:
                    self.bonds[pos, other] = bond

    def matches(self, other, *, strict=True):
        if self.labels != other.labels or self.bonds.keys() != other.bonds.keys():
            return False
        mapping = dict(zip(self.indices, other.indices, strict=True))
        return all(
            _same_atom(left, right, mapping, strict)
            for left, right in zip(self.atoms, other.atoms, strict=True)
        ) and all(
            bond.GetBondType() == other.bonds[key].GetBondType()
            and _same_bond(bond, other.bonds[key], mapping, strict)
            for key, bond in self.bonds.items()
        )

    def __eq__(self, other):
        if not isinstance(other, CoreSignature):
            return NotImplemented
        return self.matches(other)


def topology(mol, indices):
    """Make a query in the requested order. Check stereo only on the intact graph."""
    chosen = set(indices)
    order = [*indices, *(i for i in range(mol.GetNumAtoms()) if i not in chosen)]
    query = Chem.RWMol(Chem.RenumberAtoms(mol, order))
    Chem.RemoveStereochemistry(query)
    for i in reversed(range(len(indices), len(order))):
        query.RemoveAtom(i)
    query.UpdatePropertyCache(strict=False)
    return query


def extend_order(mol, indices, order):
    """Find one stereochemical automorphism with the specified core permutation."""
    query, target = Chem.Mol(mol), Chem.Mol(mol)
    for graph, sequence in ((query, indices), (target, order)):
        for pos, i in enumerate(sequence):
            graph.GetAtomWithIdx(i).SetIntProp("_corePosition", pos)
    params = Chem.SubstructMatchParameters()
    params.atomProperties = ["_corePosition"]
    params.useChirality = True
    return target.GetSubstructMatch(query, params)


def _attachments(mol, indices):
    chosen = set(indices)
    groups = [
        (pos, *_branch(mol, i, neighbor.GetIdx()))
        for pos, i in enumerate(indices)
        for neighbor in mol.GetAtomWithIdx(i).GetNeighbors()
        if neighbor.GetIdx() not in chosen
    ]
    # Prefer a conserved branch, then matching attachment chemistry, then
    # the same substituted position even when the attached element changed.
    return tuple(Counter(group[:size] for group in groups) for size in (3, 2, 1))


def bridge_core(parent, indices, child):
    """Resolve symmetric orientations by conserving attachment sites and groups."""
    query = topology(parent, indices)
    signature = CoreSignature(parent, indices)
    before = _attachments(parent, indices)

    choices = {}
    selected = None
    for match in child.GetSubstructMatches(query, uniquify=False, maxMatches=0):
        if signature != CoreSignature(child, match):
            continue
        if selected is not None and set(match) != selected:
            return None
        selected = set(match)
        after = _attachments(child, match)
        choices[match] = tuple(sum((a & b).values()) for a, b in zip(before, after, strict=True))
    if not choices:
        return None
    best = max(choices.values())
    first, *ties = [match for match, score in choices.items() if score == best]
    if any(not extend_order(child, first, match) for match in ties):
        return None
    return first
