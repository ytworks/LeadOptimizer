"""Pre-charge counterpart of ankyra's connected template-core check."""

from concurrent.futures import ThreadPoolExecutor

from rdkit import Chem
from rdkit.Chem import rdFMCS

from leadopt.chemistry.generate import canonical
from leadopt.config import Config
from leadopt.workers import cpu_workers


def threshold(parent: Chem.Mol, fixed: tuple[int, ...], config: Config) -> int:
    """Use an explicit lower bound, the specified anchor, or ankyra's default."""
    if config.docking.min_core_atoms is not None:
        return config.docking.min_core_atoms
    if fixed:
        return len(fixed)
    return max(6, (parent.GetNumHeavyAtoms() + 1) // 2)


def core_size(parent: Chem.Mol, child: Chem.Mol) -> int | None:
    """Follow ankyra.prep.template.common_core_size and reject partial timeout results."""
    result = rdFMCS.FindMCS(
        [Chem.RemoveHs(parent), Chem.RemoveHs(child)],
        ringMatchesRingOnly=True,
        completeRingsOnly=False,
        timeout=10,
    )
    return None if result.canceled else int(result.numAtoms)


def rejections(parent, fixed, config, candidates) -> dict[str, str]:
    minimum = threshold(parent, fixed, config)

    def check(item):
        name, mol = item
        if min(parent.GetNumHeavyAtoms(), mol.GetNumHeavyAtoms()) < minimum:
            return name, "no_common_core"
        n = core_size(parent, mol)
        if n is None:
            return name, "common_core_timeout"
        return name, "no_common_core" if n < minimum else ""

    # RDKit's FMCS releases the GIL. Keep the order of the reserved inputs.
    workers = min(cpu_workers(config.resources.cpu_workers), 16, len(candidates) // 8)
    if workers <= 1:
        return {k: reason for k, reason in map(check, candidates.items()) if reason}
    with ThreadPoolExecutor(workers) as pool:
        return {k: reason for k, reason in pool.map(check, candidates.items()) if reason}


def screened_out(db, batch_id, parent, fixed, config, candidates) -> dict[str, str]:
    """Replay the original pre-charge decision, including timeouts and sparse IDs."""
    if not candidates:
        return {}
    checkpoint = f"docking-core-{batch_id}"
    request = [
        canonical(parent),
        fixed,
        threshold(parent, fixed, config),
        [(k, canonical(m)) for k, m in candidates.items()],
    ]
    cached = db.get(checkpoint, request)
    if cached is not None:
        return cached
    rejected = rejections(parent, fixed, config, candidates)
    db.put(checkpoint, request, rejected)
    return rejected
