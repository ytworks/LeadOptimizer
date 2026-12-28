"""Strict, offline validation for fixed (v1) and parent-scaled (v2) runs."""

import re
from pathlib import Path
from typing import Annotated, ClassVar, Literal, Self

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    field_validator,
    model_validator,
)
from rdkit import Chem, rdBase


class _Loader(yaml.SafeLoader):
    """Use decimal numbers and true/false, leaving strings such as off intact."""

    yaml_implicit_resolvers: ClassVar[dict] = {}

    def compose_node(self, parent, index):
        # Explicit YAML tags bypass the scalar resolvers, e.g. !!bool yes.
        event = self.peek_event()
        if getattr(event, "tag", None) is not None:
            raise ValueError(f"Explicit YAML tag on line {event.start_mark.line + 1}")
        return super().compose_node(parent, index)

    def construct_mapping(self, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node)
            if not isinstance(key, str) or key in result:
                raise ValueError(
                    f"Invalid or duplicate key {key!r} on line {key_node.start_mark.line + 1}"
                )
            result[key] = self.construct_object(value_node, deep=deep)
        return result


for _tag, _pattern in {
    "null": r"(?:null|~|)",
    "bool": r"(?:true|false)",
    "int": r"[-+]?(?:0|[1-9][0-9]*)",
    "float": r"[-+]?(?:(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:e[-+]?[0-9]+)?|[0-9]+e[-+]?[0-9]+)",
}.items():
    _Loader.add_implicit_resolver(
        f"tag:yaml.org,2002:{_tag}", re.compile(f"^{_pattern}$", re.IGNORECASE), None
    )


class _Section(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, validate_default=True
    )


def _smarts(text: str) -> str:
    params = Chem.SmartsParserParams()
    params.parseName = False
    with rdBase.BlockLogs():
        query = Chem.MolFromSmarts(text, params)
    if query is None or not query.GetNumAtoms():
        raise ValueError(f"Invalid SMARTS {text!r}")
    return text


Smarts = Annotated[str, AfterValidator(_smarts)]
Fraction = Annotated[float, Field(ge=0, le=1)]
Interval = Annotated[list[int | float | None], Field(min_length=2, max_length=2)]


class Search(_Section):
    max_generations: PositiveInt = 6
    parents_per_generation: PositiveInt = 10
    max_children_per_lineage: PositiveInt = 2
    recommended_count: PositiveInt = 10
    max_resamples_without_promotion: int = Field(1, ge=0, le=1)
    stop_after_stale_generations: PositiveInt = 6
    min_best_gain_kcal_mol: NonNegativeFloat = 0.20
    target_vs_seed_kcal_mol: float | None = Field(None, le=0)


class Generation(_Section):
    provider: Literal["rdkit_local", "flowr_root", "hybrid"] = "rdkit_local"
    flowr_mode: Literal[
        "substructure_inpainting", "scaffold_elaboration", "fragment_growing", "scaffold_hopping"
    ] = "substructure_inpainting"
    flowr_batch_size: int = Field(128, ge=1, le=1024)
    hybrid_flowr_fraction: float = Field(0.5, gt=0, lt=1)
    proposals_per_generation: PositiveInt = 30_000
    proposals_per_parent: PositiveInt = 30_000
    max_attempts_per_parent: PositiveInt = 240_000
    resample_proposals_per_parent: PositiveInt = 128
    edit_sites_per_proposal: int = Field(1, ge=1, le=1)
    local_scaffold_hop_fraction: Fraction = 0.10
    fixed_core_smarts: Smarts | None = None
    fixed_seed_heavy_atom_indices: list[NonNegativeInt] = []
    max_fixed_core_rmsd_A: NonNegativeFloat = 0.50
    max_heavy_atom_delta_from_parent: NonNegativeInt = 5
    min_parent_tanimoto: Fraction = 0.45
    max_tanimoto_between_templates: Fraction = 0.85

    @model_validator(mode="after")
    def validate_generation(self) -> Self:
        if self.proposals_per_parent > self.max_attempts_per_parent:
            raise ValueError("max_attempts_per_parent must cover proposals_per_parent")
        if (
            self.provider != "rdkit_local"
            and self.flowr_mode == "fragment_growing"
            and not self.max_heavy_atom_delta_from_parent
        ):
            raise ValueError("fragment_growing needs a positive heavy atom allowance")
        indices = self.fixed_seed_heavy_atom_indices
        if len(indices) != len(set(indices)):
            raise ValueError("Duplicate fixed_seed_heavy_atom_indices")
        if self.fixed_core_smarts is not None:
            if indices:
                raise ValueError("Specify fixed_core_smarts or fixed_seed_heavy_atom_indices")
            if len(Chem.GetMolFrags(Chem.MolFromSmarts(self.fixed_core_smarts))) != 1:
                raise ValueError("fixed_core_smarts must be connected")
        return self


class BioHop(_Section):
    enabled: bool = False
    extended: bool = False
    reverse: bool = False
    enumerate_new_stereocenters: bool = False
    template_fraction: Fraction = 0.5
    max_seeds_per_parent: PositiveInt | None = None
    num_conformers: int = Field(4, ge=1, le=64)


class Property(_Section):
    final: Interval
    target: Interval
    scale: PositiveFloat
    weight: PositiveFloat

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        for low, high in (self.final, self.target):
            if low is not None and high is not None and low > high:
                raise ValueError("Lower bound exceeds upper bound")
        low, high = self.final
        start, end = self.target
        if (low is not None and (start is None or start < low)) or (
            high is not None and (end is None or end > high)
        ):
            raise ValueError("target must be contained in final")
        return self


PropertyName = Literal[
    "mw",
    "clogp",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
    "rings",
    "aromatic_rings",
    "fraction_csp3",
    "qed",
    "formal_charge",
    "heavy_atoms",
    "stereocenters",
]


_DEFAULT_PROPERTIES = {
    name: Property(final=final, target=target, scale=scale, weight=weight)
    for name, final, target, scale, weight in (
        ("mw", [180, 450], [250, 400], 50, 1),
        ("clogp", [0.0, 4.5], [1.0, 3.5], 1, 1.5),
        ("tpsa", [30, 120], [45, 95], 20, 1),
        ("hbd", [0, 3], [0, 2], 1, 0.5),
        ("hba", [0, 9], [2, 7], 2, 0.5),
        ("rotatable_bonds", [0, 8], [0, 6], 2, 1),
        ("rings", [1, 5], [2, 4], 1, 0.5),
        ("aromatic_rings", [0, 3], [0, 2], 1, 0.5),
        ("fraction_csp3", [0.15, 1.0], [0.25, 1.0], 0.15, 0.5),
        ("qed", [0.45, 1.0], [0.65, 1.0], 0.15, 0.5),
        ("formal_charge", [0, 0], [0, 0], 1, 1),
        ("heavy_atoms", [12, 34], [17, 30], 5, 0.5),
        ("stereocenters", [0, 4], [0, 2], 1, 0.5),
    )
}


class StructuralFilters(_Section):
    forbidden_smarts: list[Smarts] = []
    required_final_smarts: list[Smarts] = []
    pains: Literal["report", "exclude_final", "off"] = "report"


class PredockFilter(_Section):
    """Hard rejections before a candidate can consume any docking work."""

    enabled: bool = True
    max_ring_size: Annotated[int, Field(ge=3)] | None = 7
    charged: bool = True
    unstable_rings: bool = True
    quaternary: bool = True
    imine: bool = True
    unstable_structure: bool = True
    bredt_rule: bool = True
    sulfur_cation: bool = True
    max_bridgeheads: NonNegativeInt | None = 2
    unstable_sulfur: bool = True
    exclude_pains: bool = False
    minimums: dict[PropertyName, float] = {}


class Docking(_Section):
    engine: Literal["unidock2"] = "unidock2"
    box_padding_per_side_A: NonNegativeFloat = 5.0
    min_box_edge_A: PositiveFloat = 20.0
    max_candidates_per_parent: PositiveInt = 128
    shortlist_per_parent: PositiveInt = 12
    min_core_atoms: PositiveInt | None = None
    max_pose_transfer_rmsd_A: NonNegativeFloat = 1.0
    max_parent_core_rmsd_A: NonNegativeFloat = 1.0


class Boltz2(_Section):
    enabled: bool = False
    candidates_per_parent: PositiveInt = 24
    msa_database_dir: str = "/data/colabfold"

    @field_validator("msa_database_dir")
    @classmethod
    def absolute_directory(cls, path):
        if not Path(path).is_absolute() or "\x00" in path:
            raise ValueError("msa_database_dir must be an absolute path")
        return path


class Mapping(_Section):
    backend: Literal["cpu"] = "cpu"
    intermediates: Literal["off", "bridge", "auto"] = "auto"
    max_intermediates_per_path: int = Field(2, ge=1, le=2)
    hard_quality: Fraction = 0.45
    min_improvement: float = Field(0.10, gt=0, le=1)


class RBFE(_Section):
    protocol: Literal["cufep_rbfe_defaults"] = "cufep_rbfe_defaults"
    require_reliable: Literal[True] = True
    require_sufficient_samples: bool = True
    cycle_z_max: PositiveFloat = 3.0
    uncertainty_multiplier: NonNegativeFloat = 1.0
    min_gain_vs_parent_kcal_mol: NonNegativeFloat = 0.0
    min_gain_vs_seed_kcal_mol: NonNegativeFloat = 0.0
    initial_endpoints: PositiveInt = 6
    initial_edges: PositiveInt = 8
    endpoints_per_parent: PositiveInt = 2
    edges_per_parent: PositiveInt = 3
    max_new_endpoints_per_generation: PositiveInt | Literal["auto"] = "auto"
    reserved_repair_edges_per_generation: NonNegativeInt | Literal["auto"] = "auto"

    @field_validator("require_reliable", mode="before")
    @classmethod
    def require_true(cls, value):
        # Literal[True] alone also accepts the integer 1.
        if value is not True:
            raise ValueError("require_reliable must be true")
        return value


class Budget(_Section):
    max_docking_evaluations: PositiveInt = 200_000
    max_rbfe_edges_per_generation: PositiveInt | Literal["auto"] = "auto"
    max_rbfe_edges_total: PositiveInt | Literal["auto"] = "auto"
    max_gpu_hours: PositiveFloat | None = None
    max_wall_hours: PositiveFloat | None = None
    max_transient_retries: NonNegativeInt = 1


class Resources(_Section):
    gpu_count: PositiveInt = 8
    scheduling: Literal["stage_exclusive"] = "stage_exclusive"
    generation_gpu_limit: NonNegativeInt = 1
    docking_gpu_limit: PositiveInt = 2
    boltz2_gpu_limit: PositiveInt = 1
    rbfe_gpu_limit: PositiveInt = 8
    cpu_workers: Literal["auto"] | Annotated[int, Field(ge=1, le=1024)] = "auto"


class Config(_Section):
    schema_version: int = Field(2, ge=1, le=2)
    seed: int = Field(42, ge=0, le=2**31 - 1)
    search: Search = Search()
    generation: Generation = Generation()
    biohop: BioHop = BioHop()
    properties: dict[PropertyName, Property] = _DEFAULT_PROPERTIES
    structural_filters: StructuralFilters = StructuralFilters()
    predock_filter: PredockFilter = PredockFilter()
    docking: Docking = Docking()
    boltz2: Boltz2 = Boltz2()
    mapping: Mapping = Mapping()
    rbfe: RBFE = RBFE()
    budget: Budget = Budget()
    resources: Resources = Resources()

    @field_validator("properties")
    @classmethod
    def validate_properties(cls, rules):
        for name, rule in rules.items():
            for bound in rule.final + rule.target:
                if bound is None:
                    continue
                if name in {"fraction_csp3", "qed"} and not 0 <= bound <= 1:
                    raise ValueError(f"{name} bounds must be in [0, 1]")
                if name not in {"mw", "tpsa", "clogp", "fraction_csp3", "qed"} and not isinstance(
                    bound, int
                ):
                    raise ValueError(f"{name} bounds must be integers")
                if name not in {"clogp", "formal_charge"} and bound < 0:
                    raise ValueError(f"{name} bounds must be nonnegative")
        return rules

    @model_validator(mode="after")
    def validate_limits(self) -> Self:
        if self.boltz2.enabled:
            if self.schema_version != 2:
                raise ValueError("Boltz-2 screening requires schema_version 2")
            if self.boltz2.candidates_per_parent < self.docking.shortlist_per_parent:
                raise ValueError(
                    "boltz2.candidates_per_parent is below docking.shortlist_per_parent"
                )
        if self.schema_version == 1:
            if self.search.recommended_count != Search.model_fields["recommended_count"].default:
                raise ValueError("Changing search.recommended_count requires schema_version 2")
            # Preserve v1's fixed defaults without mutating shared section objects
            # or treating a newly added default as an explicitly requested value.
            for name, defaults in (
                ("search", {"parents_per_generation": 3, "stop_after_stale_generations": 2}),
                (
                    "rbfe",
                    {
                        "max_new_endpoints_per_generation": 6,
                        "reserved_repair_edges_per_generation": 2,
                    },
                ),
                ("budget", {"max_rbfe_edges_per_generation": 8, "max_rbfe_edges_total": 48}),
            ):
                section = getattr(self, name)
                if any(
                    getattr(section, k) == "auto"
                    for k in defaults.keys() & section.model_fields_set
                ):
                    raise ValueError("Automatic FEP limits require schema_version 2")
                setattr(
                    self,
                    name,
                    section.model_copy(
                        update={
                            k: v for k, v in defaults.items() if k not in section.model_fields_set
                        }
                    ),
                )
            if (
                self.rbfe.initial_endpoints,
                self.rbfe.initial_edges,
                self.rbfe.endpoints_per_parent,
                self.rbfe.edges_per_parent,
            ) != (6, 8, 2, 3):
                raise ValueError("Parent-based FEP limits require schema_version 2")
        repair = self.rbfe.reserved_repair_edges_per_generation
        edges = self.budget.max_rbfe_edges_per_generation
        if repair != "auto" and edges != "auto" and repair > edges:
            raise ValueError(
                "reserved_repair_edges_per_generation exceeds max_rbfe_edges_per_generation"
            )
        r = self.resources
        limits = (r.generation_gpu_limit, r.docking_gpu_limit, r.boltz2_gpu_limit, r.rbfe_gpu_limit)
        if max(limits) > r.gpu_count:
            raise ValueError("GPU limits cannot exceed gpu_count")
        if self.generation.provider != "rdkit_local" and not r.generation_gpu_limit:
            raise ValueError("FLOWR.ROOT requires a positive generation_gpu_limit")
        return self


def load_config(path: Path) -> Config:
    """Parse one YAML document, rejecting duplicate keys before model validation."""
    try:
        data = yaml.load(path.read_text(encoding="utf-8-sig"), Loader=_Loader)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    # Unversioned files predate v2. Do not silently expand a user's MD budget.
    if isinstance(data, dict):
        data.setdefault("schema_version", 1)
    return Config.model_validate(data)
