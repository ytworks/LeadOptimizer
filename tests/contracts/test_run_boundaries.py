"""Public run behavior at the seed and generation boundaries."""

import pytest
from test_run import _invoke
from test_run import example as example  # noqa: PLC0414 - expose pytest fixture


def test_seed_screening_only_warns_and_never_blocks_generation(example, capsys):
    example.config.write_text(
        example.config.read_text() + "predock_filter: {minimums: {mw: 500}}\n"
    )
    result = _invoke(example.argv, capsys)
    assert result["stop_reason"] == "all_filtered"
    assert any("seed" in w.lower() and "min_mw" in w for w in result["warnings"])
    assert result["generations"][0]["generated"] == 2
    assert not example.calls


@pytest.mark.parametrize("docks,edges", [(3, 2), (5, 1), (3, 1)])
def test_last_generation_takes_precedence_over_next_generation_budget(
    example, capsys, docks, edges
):
    text = example.config.read_text().replace("max_generations: 2", "max_generations: 1")
    text = text.replace("max_docking_evaluations: 5", f"max_docking_evaluations: {docks}")
    example.config.write_text(
        text.replace("max_rbfe_edges_total: 2", f"max_rbfe_edges_total: {edges}")
    )
    result = _invoke(example.argv, capsys)
    assert result["generations_completed"] == 1
    assert result["stop_reason"] == "max_generations"
