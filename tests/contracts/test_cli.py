"""The schema command is usable without any GPU or external engines."""

import json
from pathlib import Path

from leadopt.cli import main
from leadopt.config import Config


def test_schema_is_one_json_document(capsys):
    assert main(["schema", "--json"]) == 0
    output = capsys.readouterr()
    assert not output.err and len(output.out.splitlines()) == 1
    assert json.loads(output.out) == Config.model_json_schema()


def test_schema_checks_the_example(capsys):
    example = Path(__file__).parents[2] / "examples" / "leadopt.example.yaml"
    assert main(["schema", "--config", str(example), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["status"] == "ok"
    expected = Config(boltz2={"enabled": True}, resources={"boltz2_gpu_limit": 8})
    assert data["resolved"] == expected.model_dump(mode="json")
    assert data["schema"] == Config.model_json_schema()


def test_invalid_yaml_reports_a_reason_and_exit_two(tmp_path, capsys):
    config = tmp_path / "invalid.yaml"
    config.write_text("seed: 1\nseed: 2\n")
    assert main(["schema", "--config", str(config), "--json"]) == 2
    data = json.loads(capsys.readouterr().out)
    assert data["status"] == "invalid_input"
    assert "duplicate key" in data["error"]


def test_run_invalid_cli_still_returns_one_json_document(capsys):
    assert main(["run", "--json", "--protein", "target.pdb"]) == 2
    streams = capsys.readouterr()
    assert len(streams.out.splitlines()) == 1
    summary = json.loads(streams.out)
    assert summary["status"] == summary["stop_reason"] == "invalid_input"
    assert summary["run_id"] is None and summary["n_final"] == 0 and summary["best"] is None
    assert "--ligand" in summary["error"]


def test_diagnostic_failure_preserves_run_identity(tmp_path, capsys, monkeypatch):
    from rdkit import Chem

    from leadopt.runtime import DiagnosticError, Runtime

    def diagnose(self):
        raise DiagnosticError("missing GPU")

    monkeypatch.setattr(Runtime, "diagnose", diagnose)
    target, seed, config, out = (
        tmp_path / name for name in ["target.pdb", "seed.sdf", "config.yml", "run01"]
    )
    target.write_text(
        "ATOM      1  CA  ALA A   1      -4.000  26.000 -22.000  1.00  0.00           C  \nEND\n"
    )
    with Chem.SDWriter(str(seed)) as writer:
        writer.write(
            Chem.SDMolSupplier(str(Path(__file__).parents[1] / "fixtures/tyk2/ligands.sdf"))[0]
        )
    config.write_text("schema_version: 1\n")
    args = [
        "run",
        "--protein",
        str(target),
        "--ligand",
        str(seed),
        "--config",
        str(config),
        "--out",
        str(out),
        "--json",
    ]
    assert main(args) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "invalid_environment"
    assert result["run_id"] == json.loads((out / "inputs.json").read_text())["run_id"]
    assert result == json.loads((out / "summary.json").read_text())
    assert "missing GPU" in (out / "events.jsonl").read_text()
