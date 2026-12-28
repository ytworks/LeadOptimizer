"""Informative progress only. Engine log lines can never authorize promotion."""

from leadopt.sampling_progress import sample_progress


def test_sampling_time_reports_the_slowest_leg_when_every_leg_is_known(tmp_path):
    run = tmp_path / "runs/0001"
    edge = run / "edges/L00001~L00002"
    (edge / "prep").mkdir(parents=True)
    (run / "resolved_config.yaml").write_text(
        "sampling: {equilibration_ns: 1, production_ns: 5, time_per_iteration_ps: 2.5, repeats: 1}"
    )
    for name in ["solvent", "complex"]:
        leg = edge / "repeat_0" / name
        leg.mkdir(parents=True)
        (leg / "log.txt").write_text(
            "05:49:25 [L00001~L00002/r0/" + name + "] iteration 1200: 0.50 s/iteration, 86%\n"
        )
        if name == "solvent":
            assert sample_progress(tmp_path)["eta_seconds"] is None
    result = sample_progress(tmp_path)
    assert result["eta_seconds"] == 600
    assert result["eta_scope"] == "rbfe_sampling"
    assert result["sampling"]["L00001~L00002/complex"]["iteration"] == 1200
    assert result["sampling"]["L00001~L00002/complex"]["total"] == 2400
    (leg / "result.json").write_text("{}")
    assert sample_progress(tmp_path)["sampling"]["L00001~L00002/complex"] == {"state": "reported"}


def test_no_estimate_from_incomplete_or_unparseable_progress(tmp_path):
    assert sample_progress(tmp_path) == {}
    run = tmp_path / "runs/0001"
    run.mkdir(parents=True)
    (run / "resolved_config.yaml").write_text("sampling: [")
    assert sample_progress(tmp_path) == {}
