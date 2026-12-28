from types import SimpleNamespace

import pytest

from leadopt.config import Config
from leadopt.state import State


def test_path_reservation_is_atomic_and_idempotent(tmp_path):
    cfg = Config.model_validate(
        {"budget": {"max_rbfe_edges_per_generation": 2, "max_rbfe_edges_total": 3}}
    )
    path = tmp_path / "state.sqlite"
    db = State(path, cfg)
    job = SimpleNamespace(
        endpoints=("C",), manifest_sha256="m", calculations={"pi": ("P", "I"), "ic": ("I", "C")}
    )
    db.reserve(1, job, "p")
    State(path, cfg).reserve(1, job, "p")
    assert db.count() == 2
    with pytest.raises(ValueError, match="Conflicting"):
        db.reserve(1, job, "other")
    job.calculations = {"cq": ("C", "Q"), "qd": ("Q", "D")}
    with pytest.raises(ValueError, match="budget"):
        db.reserve(2, job, "p")
    assert db.count() == 2
    job.calculations = {"cd": ("C", "D")}
    with pytest.raises(ValueError, match="budget"):
        db.reserve(1, job, "p")
    db.reserve(2, job, "p")
    assert db.count() == 3


def test_replay_requires_unchanged_input(tmp_path):
    db = State(tmp_path / "state.sqlite", Config())
    db.put("stage", {"input": "a"}, [1])
    assert db.get("stage", {"input": "a"}) == [1]
    with pytest.raises(ValueError, match="checkpoint"):
        db.get("stage", {"input": "b"})
