"""Read back the prepared network inside the isolated cuFEP Python environment."""

import json
import sys
from pathlib import Path


def verify(path: Path, expected: list[tuple[str, str]]) -> None:
    from cufep.rbfe.config import load_rbfe_config
    from cufep.rbfe.prep import prepared_edge
    from cufep.rbfe.run import edges_of, experiment_of, ligands_of
    from rdkit import Chem

    if not Chem.GetUseLegacyStereoPerception():
        raise ValueError("cuFEP requires RDK_USE_LEGACY_STEREO_PERCEPTION=1")
    cfg = load_rbfe_config(path)
    if (cfg.backend.name, cfg.backend.platform, cfg.backend.fallback) != (
        "cupotential",
        "CUDA",
        "none",
    ):
        raise ValueError("cuPotential/CUDA without fallback is required")
    ligands = ligands_of(cfg)
    if experiment_of(cfg, ligands) or edges_of(cfg, ligands)[0] != expected:
        raise ValueError("Native loader changed the requested network or found experimental data")
    by_name = {lig.name: lig for lig in ligands}
    for a, b in expected:
        directory = path.parent / cfg.output.dir / "edges" / f"{a}~{b}"
        if prepared_edge(cfg, by_name[a], by_name[b], directory, cfg.solvation.box_shape) is None:
            raise ValueError(f"cuFEP would rebuild the validated edge {a}~{b}")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), [(a, b) for a, b in json.load(sys.stdin)])
