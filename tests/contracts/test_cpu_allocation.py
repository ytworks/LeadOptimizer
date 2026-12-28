"""Mapping, history and rechecks honor the same CPU limit."""

import os

import pytest
from test_native import inputs as inputs  # noqa: PLC0414 - expose pytest fixture

from leadopt.adapters import history, native
from leadopt.config import Config


@pytest.mark.parametrize("cpus,requested,expected", [(3, "auto", 3), (16, "auto", 8), (16, 2, 2)])
def test_mapping_worker_limits(inputs, monkeypatch, cpus, requested, expected):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(cpus)), raising=False)
    config = Config(resources={"cpu_workers": requested})
    parent = inputs["parent"]
    target = inputs["candidates"]["C"]
    calls = []

    def check(mols, pairs, pocket, cfg):
        calls.append(cfg.workers)
        return {(0, 1): {"quality": 1}}, {}, {}

    monkeypatch.setattr(history, "assess_pairs", check)
    monkeypatch.setattr(history, "closure_quality", lambda row, cfg: True)
    anchors = {"P": parent}
    history.extension(parent, target, anchors, inputs["receptor"], config)
    history.verification_anchor("P", "C", target, anchors, inputs["receptor"], config)
    monkeypatch.setattr(native, "assess_pairs", check)
    assert native.plan(**dict(inputs, config=config))
    assert calls == [expected] * 3
