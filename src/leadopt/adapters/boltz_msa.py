"""Prepare one local ColabFold search and a matching Boltz template per run."""

import json
import re
from itertools import batched
from pathlib import Path
from string import ascii_lowercase, ascii_uppercase, digits
from tempfile import TemporaryDirectory

from fastmapper.receptor import pdb_records

from leadopt.config import Config
from leadopt.state import State, digest, key
from leadopt.workers import cpu_workers

_RESIDUES = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}
_INSERTIONS = str.maketrans("", "", ascii_lowercase)
_STANDARD = {
    **dict.fromkeys(("HID", "HIE", "HIP", "HSD", "HSE", "HSP"), "HIS"),
    "CYX": "CYS",
    "CYM": "CYS",
    "ASH": "ASP",
    "GLH": "GLU",
    "LYN": "LYS",
}
_CHAINS = (ascii_uppercase + ascii_lowercase + digits).replace("L", "")  # Ligand is L.


def _template(receptor: Path) -> tuple[str, dict[str, str]]:
    """Keep prepared coordinates, deriving both SEQRES and queries from observed residues."""
    atoms, headers = [], []
    residues = {}
    previous = None
    for _, segment, record, line, *_ in pdb_records(receptor):
        if record not in {"ATOM", "HETATM"}:
            continue
        name = line[17:20].strip().upper()
        if name in {"ACE", "NME", "NMA"}:
            continue
        element = line[76:78].strip() or line[12:16].strip().lstrip("0123456789")[:1]
        if element == "H":
            continue
        name = _STANDARD.get(name, name)
        if name not in _RESIDUES:
            raise ValueError(f"Unknown Boltz-2 template residue {name}")
        if previous is None or segment != previous[0]:
            if len(residues) == len(_CHAINS):
                raise ValueError("Too many Boltz-2 PDB chains")
            if residues:
                atoms.append("TER")
            chain = _CHAINS[len(residues)]
            residues[chain] = []
        residue = segment, line[22:27]
        if previous != residue:
            residues[chain].append(name)
            previous = residue
        if len(residues[chain]) > 9999:
            raise ValueError("Too many residues in Boltz-2 PDB chain")
        atoms.append(
            f"ATOM  {line[6:17]}{name} {chain}{len(residues[chain]):4} {line[27:].rstrip()}"
        )
    if not residues:
        raise ValueError("Empty Boltz-2 template")
    sequences = {}
    for chain, names in residues.items():
        sequences[chain] = "".join(_RESIDUES[name] for name in names)
        for n, group in enumerate(batched(names, 13), 1):
            headers.append(f"SEQRES {n:3} {chain} {len(names):4}  {' '.join(group)}")
    return "\n".join([*headers, *atoms, "TER", "END", ""]), sequences


def _rows(a3m: str, query: str) -> list[str]:
    """MMseqs2 emits one line per hit. Lowercase insertions do not occupy query columns."""
    rows = []
    lines = [line.strip() for line in a3m.splitlines() if line.strip() and not line.startswith("#")]
    for pair in batched(lines, 2):
        if len(pair) != 2 or not pair[0].startswith(">") or not re.fullmatch("[A-Za-z-]+", pair[1]):
            raise ValueError("Invalid local A3M record")
        row = pair[1]
        if len(row.translate(_INSERTIONS)) != len(query):
            raise ValueError("Local MSA alignment length differs from the receptor")
        rows.append(row)
    if not rows or rows[0] != query:
        raise ValueError("Local MSA query differs from the receptor")
    return rows


def _check_depth(hits: list[str], query: str) -> None:
    # Boltz deduplicates alignments after removing gaps and normalizing case.
    if not any(hit.replace("-", "").upper() not in {"", query} for hit in hits):
        raise ValueError("No homologs in local MSA")


def _alignments(folder: Path, queries: dict[str, Path]) -> None:
    if len(queries) == 1:
        ((query, destination),) = queries.items()
        data = (folder / "receptor.a3m").read_text()
        _check_depth(_rows(data, query), query)
        destination.write_text(data)
        return
    # ColabFold's multimer A3M concatenates chains. Its AF3 JSON contains the
    # individual alignments and preserves the matching row numbers for Boltz.
    entries = json.loads((folder / "receptor.json").read_text())["sequences"]
    chains = [entry["protein"] for entry in entries]
    if [c["sequence"] for c in chains] != list(queries):
        raise ValueError("Local MSA chain mismatch")
    paired = [_rows(c["pairedMsa"], c["sequence"]) if c["pairedMsa"] else [] for c in chains]
    if len(set(map(len, paired))) != 1:
        raise ValueError("Local MSA paired rows do not match across chains")
    for c, pairs in zip(chains, paired, strict=True):
        query = c["sequence"]
        hits = _rows(c["unpairedMsa"], query)
        # Chain queries always pair at key 0, even when no homologs pair.
        # Skip gap-only partners without renumbering subsequent pairs.
        rows = [(0, hits[0])]
        rows.extend((i, hit) for i, hit in enumerate(pairs[1:8192], 1) if hit.strip("-"))
        rows.extend((-1, hit) for hit in hits[1:])
        rows = rows[:16384]
        _check_depth([hit for _, hit in rows], query)
        queries[query].write_text("key,sequence\n" + "".join(f"{k},{s}\n" for k, s in rows))


def prepare_msa(*, receptor: Path, out: Path, config: Config, db: State, runtime) -> dict:
    """Share verified per-sequence files across candidates, generations and resume."""
    database = Path(config.boltz2.msa_database_dir).resolve()
    manifest = database / "LEADOPT_DB.json"
    source = digest(receptor)
    template, sequences = _template(receptor)
    folder = out.resolve() / "boltz2" / "msa"
    pdb = folder / "template.pdb"
    unique = list(dict.fromkeys(sequences.values()))
    suffix = "a3m" if len(unique) == 1 else "csv"
    paths = {seq: folder / f"{i}.{suffix}" for i, seq in enumerate(unique)}
    options = ["--use-env", "1", "--use-templates", "0"]
    if len(unique) > 1:
        options.append("--af3-json")
    # An auto CPU budget may resolve to a different cpuset during CPU-only replay.
    request = [source, sequences, options, config.resources.cpu_workers]
    saved = db.get("boltz2-msa", request)
    replay = getattr(runtime, "analysis_only", None) or getattr(runtime, "replaying", False)
    if replay and saved is None:
        raise ValueError("Missing verified MSA on replay")
    # Keep the database identity in the verified checkpoint. A CPU recovery
    # can replay its frozen rankings without mounting the search databases.
    if replay and not manifest.exists():
        identity = saved["database"]
    else:
        identity = key(json.loads(manifest.read_text()))
    if saved is None:
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as tmp:
            work = Path(tmp)
            fasta = work / "receptor.fasta"
            fasta.write_text(">receptor\n" + ":".join(unique) + "\n")
            runtime(
                [
                    "colabfold_search",
                    str(fasta),
                    str(database),
                    str(work / "hits"),
                    *options,
                    "--threads",
                    str(cpu_workers(config.resources.cpu_workers)),
                ],
                cwd=work,
                stage="boltz2_msa",
                gpus=0,
            )
            _alignments(work / "hits", {seq: work / p.name for seq, p in paths.items()})
            if source != digest(receptor) or key(json.loads(manifest.read_text())) != identity:
                raise ValueError("Receptor or database changed during MSA search")
            (work / pdb.name).write_text(template)
            for target in (pdb, *paths.values()):
                (work / target.name).replace(target)
    checkpoint = {
        "database": identity,
        "files": {p.name: digest(p) for p in (pdb, *paths.values())},
    }
    if saved is None:
        db.put("boltz2-msa", request, checkpoint)
    elif saved != checkpoint:
        raise ValueError("Changed Boltz-2 template, MSA or database on resume")
    return {
        "template": str(pdb),
        "proteins": [
            {"id": chain, "sequence": seq, "msa": str(paths[seq])}
            for chain, seq in sequences.items()
        ],
        "fingerprint": key([request, checkpoint]),
    }
