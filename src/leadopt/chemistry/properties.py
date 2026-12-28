"""RDKit descriptors and interval penalties for a single protonation state."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import fsum, isfinite
from typing import Literal, TypedDict

from rdkit import Chem, rdBase
from rdkit.Chem import QED, Crippen, Descriptors
from rdkit.Chem import rdMolDescriptors as D

RDKIT_VERSION = rdBase.rdkitVersion


class PropertyRule(TypedDict):
    final: Sequence[float | None]
    target: Sequence[float | None]
    scale: float
    weight: float


@dataclass(frozen=True)
class IntervalEvaluation:
    penalties: dict[str, float | None]
    total: float | None

    @property
    def violations(self) -> tuple[str, ...]:
        return tuple(name for name, penalty in self.penalties.items() if penalty != 0)

    @property
    def passed(self) -> bool:
        return not self.violations


@dataclass(frozen=True)
class PropertyEvaluation:
    final: IntervalEvaluation
    target: IntervalEvaluation


def calculate_properties(mol: Chem.Mol) -> dict[str, int | float]:
    """Compute all descriptors on a copy, without changing charge or rounding."""
    if mol is None or not mol.GetNumHeavyAtoms():
        raise ValueError("Expected a molecule containing heavy atoms")
    m = Chem.RemoveHs(mol)
    return {
        "mw": Descriptors.MolWt(m),
        "clogp": Crippen.MolLogP(m),
        "tpsa": D.CalcTPSA(m),
        "hbd": D.CalcNumHBD(m),
        "hba": D.CalcNumHBA(m),
        "rotatable_bonds": D.CalcNumRotatableBonds(m, D.NumRotatableBondsOptions.Strict),
        "rings": D.CalcNumRings(m),
        "aromatic_rings": D.CalcNumAromaticRings(m),
        "fraction_csp3": D.CalcFractionCSP3(m),
        "qed": QED.qed(m),
        "formal_charge": Chem.GetFormalCharge(m),
        "heavy_atoms": D.CalcNumHeavyAtoms(m),
        "stereocenters": D.CalcNumAtomStereoCenters(m),
    }


def evaluate_properties(
    values: Mapping[str, float | None], constraints: Mapping[str, PropertyRule]
) -> PropertyEvaluation:
    """Score the enabled, schema-validated rules. Missing data makes a score unavailable."""

    def evaluate(interval: Literal["final", "target"]) -> IntervalEvaluation:
        penalties: dict[str, float | None] = {}
        weighted = []
        for name, rule in constraints.items():
            value = values.get(name)
            if value is None or not isfinite(value):
                penalties[name] = None
                continue
            low, high = rule[interval]
            below = low - value if low is not None else 0.0
            above = value - high if high is not None else 0.0
            penalty = max(0.0, below, above) / rule["scale"]
            penalties[name] = penalty
            weighted.append(rule["weight"] * penalty)

        if len(weighted) != len(constraints):
            return IntervalEvaluation(penalties, None)
        weight = fsum(rule["weight"] for rule in constraints.values())
        return IntervalEvaluation(penalties, fsum(weighted) / weight if constraints else 0.0)

    return PropertyEvaluation(final=evaluate("final"), target=evaluate("target"))
