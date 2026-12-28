"""Local MMseqs input preparation, chain pairing and content-bound replay."""

import json
from pathlib import Path

import pytest

from leadopt.adapters.boltz_msa import prepare_msa
from leadopt.config import Config
from leadopt.state import State


def _atom(n, name, number, insertion=" ", *, element="C"):
    atom = "CA" if element == "C" else "H"
    return (
        f"ATOM  {n:5} {atom:>4} {name} Z{number:4}{insertion}"
        f"      1.234   2.345   3.456  1.00  0.00          {element:>2}\n"
    )


@pytest.fixture
def args(tmp_path):
    database = tmp_path / "db"
    database.mkdir()
    (database / "LEADOPT_DB.json").write_text('{"revision":"one"}')
    config = Config(
        boltz2={"enabled": True, "msa_database_dir": str(database)},
        resources={"cpu_workers": 2},
    )
    receptor = tmp_path / "receptor.pdb"
    receptor.write_text(
        _atom(1, "ACE", 10)
        + _atom(2, "ALA", 11)
        + _atom(3, "ALA", 11, element="H")
        + _atom(4, "HID", 11, "A")
        + _atom(5, "NME", 12)
    )
    return {
        "receptor": receptor,
        "out": tmp_path,
        "db": State(tmp_path / "state.sqlite", config),
        "config": config,
    }


def _search(text=">101\nAH\n>hit\nAcR\n"):
    def run(argv, *, cwd, stage, gpus):
        assert stage == "boltz2_msa" and gpus == 0
        assert argv[0] == "colabfold_search"
        assert (Path(argv[2]) / "LEADOPT_DB.json").is_file()
        assert argv[4:] == ["--use-env", "1", "--use-templates", "0", "--threads", "2"]
        assert Path(argv[1]).read_text() == ">receptor\nAH\n"
        folder = Path(argv[3])
        assert folder.parent == cwd
        folder.mkdir()
        (folder / "receptor.a3m").write_text(text)

    return run


def test_normalized_receptor_and_alignment_are_shared_across_homomer_copies_and_resume(args):
    receptor = args["receptor"]
    with receptor.open("a") as stream:
        stream.write("TER\n" + _atom(6, "ALA", 11) + _atom(7, "HSP", 12))
    original = receptor.read_bytes()
    result = prepare_msa(**args, runtime=_search())
    assert len(result["fingerprint"]) == 64
    a, b = result["proteins"]
    assert b == dict(a, id="B")
    assert a["id"] == "A" and a["sequence"] == "AH"
    assert Path(a["msa"]).read_text().splitlines() == [">101", "AH", ">hit", "AcR"]
    lines = Path(result["template"]).read_text().splitlines()
    assert lines[:2] == ["SEQRES   1 A    2  ALA HIS", "SEQRES   1 B    2  ALA HIS"]
    assert [l[17:27] for l in lines if l.startswith("ATOM")] == [
        "ALA A   1 ",
        "HIS A   2 ",
        "ALA B   1 ",
        "HIS B   2 ",
    ]
    assert lines.count("TER") == 2 and lines[-1] == "END"
    assert receptor.read_bytes() == original
    assert prepare_msa(**args, runtime=pytest.fail) == result


@pytest.mark.parametrize("field", ["receptor", "msa", "template", "database"])
def test_resume_never_silently_replaces_changed_inputs_or_outputs(args, field):
    result = prepare_msa(**args, runtime=_search())
    if field == "database":
        path = Path(args["config"].boltz2.msa_database_dir) / "LEADOPT_DB.json"
        path.write_text('{"revision":"two"}')
    else:
        path = {
            "receptor": args["receptor"],
            "msa": Path(result["proteins"][0]["msa"]),
            "template": Path(result["template"]),
        }[field]
        path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="Stale|Changed"):
        prepare_msa(**args, runtime=pytest.fail)


@pytest.mark.parametrize(
    "data", ["", ">query\nRH\n", ">query\nAH\n>hit\nAt-CC\n", "AH\nAH\n", ">query\nAH\n>copy\nAH\n"]
)
def test_bad_msa_is_rejected_before_inference_and_can_be_regenerated(args, data):
    with pytest.raises(ValueError, match="MSA|A3M"):
        prepare_msa(**args, runtime=_search(data))
    assert prepare_msa(**args, runtime=_search())["proteins"][0]["sequence"] == "AH"


def test_no_cpu_analysis_replay_can_launch_a_missing_msa(args):
    run = _search()
    run.analysis_only = True
    with pytest.raises(ValueError, match="Missing verified MSA"):
        prepare_msa(**args, runtime=run)


@pytest.mark.parametrize("mode", ["analysis_only", "replaying"])
def test_verified_msa_replay_without_database_still_checks_saved_files(args, mode):
    expected = prepare_msa(**args, runtime=_search())
    manifest = Path(args["config"].boltz2.msa_database_dir) / "LEADOPT_DB.json"
    manifest.unlink()

    def run(*args, **kwargs):
        pytest.fail("Replay launched an MSA search")

    setattr(run, mode, True)
    assert prepare_msa(**args, runtime=run) == expected
    with pytest.raises(FileNotFoundError):
        prepare_msa(**args, runtime=pytest.fail)
    Path(expected["proteins"][0]["msa"]).write_text(">101\nAH\n>hit\nTT\n")
    with pytest.raises(ValueError, match="Changed"):
        prepare_msa(**args, runtime=run)


def test_replay_rejects_a_changed_database_when_mounted(args):
    prepare_msa(**args, runtime=_search())
    manifest = Path(args["config"].boltz2.msa_database_dir) / "LEADOPT_DB.json"
    manifest.write_text('{"revision":"changed"}')
    run = _search()
    run.replaying = True
    with pytest.raises(ValueError, match="Stale|Changed"):
        prepare_msa(**args, runtime=run)


def test_verified_msa_can_replay_on_a_smaller_cpuset(args, monkeypatch):
    args["config"].resources.cpu_workers = "auto"
    monkeypatch.setattr("leadopt.workers.available_cpus", lambda: 2)
    result = prepare_msa(**args, runtime=_search())
    monkeypatch.setattr("leadopt.workers.available_cpus", lambda: 1)
    assert prepare_msa(**args, runtime=pytest.fail) == result


def test_paired_hits_keep_matching_keys_across_gap_only_partners(args):
    with args["receptor"].open("a") as stream:
        stream.write("TER\n" + _atom(6, "CYX", 1) + _atom(7, "GLH", 2))

    def run(argv, **kwargs):
        assert "--af3-json" in argv and Path(argv[1]).read_text() == ">receptor\nAH:CE\n"
        folder = Path(argv[3])
        folder.mkdir()
        entries = [
            {
                "protein": {
                    "sequence": query,
                    "pairedMsa": f">q\n{query}\n>a\n{first}\n>b\n{second}\n",
                    "unpairedMsa": f">q\n{query}\n>other\nCC\n",
                }
            }
            for query, first, second in [("AH", "--", "AL"), ("CE", "CA", "DaE")]
        ]
        (folder / "receptor.json").write_text(json.dumps({"sequences": entries}))

    a, b = prepare_msa(**args, runtime=run)["proteins"]
    assert Path(a["msa"]).read_text() == "key,sequence\n0,AH\n2,AL\n-1,CC\n"
    assert Path(b["msa"]).read_text() == "key,sequence\n0,CE\n1,CA\n2,DaE\n-1,CC\n"


@pytest.mark.parametrize("paired", ["", None, ">q\n{query}\n>gap\n--\n"])
def test_multimer_query_keeps_shared_key_without_paired_hits(args, paired):
    with args["receptor"].open("a") as stream:
        stream.write("TER\n" + _atom(6, "CYX", 1) + _atom(7, "GLH", 2))

    def run(argv, **kwargs):
        folder = Path(argv[3])
        folder.mkdir()
        entries = [
            {
                "protein": {
                    "sequence": query,
                    "pairedMsa": paired.format(query=query) if paired else paired,
                    "unpairedMsa": f">query\n{query}\n>a\nAR\n>b\nC-a\n",
                }
            }
            for query in ("AH", "CE")
        ]
        (folder / "receptor.json").write_text(json.dumps({"sequences": entries}))

    for protein in prepare_msa(**args, runtime=run)["proteins"]:
        assert Path(protein["msa"]).read_text() == (
            f"key,sequence\n0,{protein['sequence']}\n-1,AR\n-1,C-a\n"
        )
