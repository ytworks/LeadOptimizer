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
    assert data["resolved"] == Config().model_dump(mode="json")
    assert data["schema"] == Config.model_json_schema()


def test_invalid_yaml_reports_a_reason_and_exit_two(tmp_path, capsys):
    config = tmp_path / "invalid.yaml"
    config.write_text("seed: 1\nseed: 2\n")
    assert main(["schema", "--config", str(config), "--json"]) == 2
    data = json.loads(capsys.readouterr().out)
    assert data["status"] == "invalid_input"
    assert "duplicate key" in data["error"]
