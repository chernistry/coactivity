"""Independent arithmetic checks for the predeclared window calibration."""

from dataclasses import replace
import json

import pytest

from examples import calibrate_windows as cal


@pytest.mark.parametrize("planted", [False, True])
def test_window_probabilities_match_period_intersection_oracle(planted):
    events = cal._panel(4, planted)
    by_actor = {a: {} for a in "ABCD"}
    for event in events:
        seconds = int((event.event_time - cal.START).total_seconds())
        cycle, phase = divmod(seconds, cal.PERIOD_SECONDS)
        by_actor[event.actor_id][cycle] = phase
    assert all(len(index) == cal.ACTIVE for index in by_actor.values())
    run = cal._run(events)
    assert len(run.results) == 4
    for result in run.results:
        params = result.null_model.parameters
        left, right = params["actors"]
        width = params["window_us"] / 1_000_000
        # A/C occur at phase 10. Windows are too short to reach an adjacent cycle.
        assert set(by_actor[left].values()) == {10}
        active = set(by_actor[left])
        other = {k for k, p in by_actor[right].items() if abs(p - 10) <= width}
        counts = [
            len(active & {(k + j) % cal.PERIODS for k in other})
            for j in range(cal.PERIODS)
        ]
        assert result.estimate == counts[0]
        assert result.p_value == sum(s >= counts[0] for s in counts) / cal.PERIODS


def test_count_false_discoveries_per_panel_and_include_threshold():
    run = cal._run(cal._panel(1, True))
    cells = tuple(
        replace(r, p_value=0.01, q_value=q)
        for r, q in zip(run.results, (cal.ALPHA, 1, 1, cal.ALPHA))
    )
    selected = replace(run, results=cells)
    missed = replace(run, results=tuple(replace(r, q_value=1.0) for r in cells))
    mixed = cal._metrics(selected, True)
    assert mixed == dict(false=1, selected=2, fdp=0.5, recovered=True)
    assert cal._metrics(selected, False)["fdp"] == 1
    summary = cal._mixed_summary([mixed, cal._metrics(missed, True)])
    assert summary["mean_fdp"]["value"] == 0.25
    assert summary["planted_pair_recovery"]["rate"] == 0.5
    assert summary["any_false"]["rate"] == 0.5
    with pytest.raises(ValueError, match="complete_declared_family"):
        cal._metrics(replace(run, results=cells[:-1]), True)
    with pytest.raises(ValueError, match="complete_declared_family"):
        cal._metrics(cal._run(cal._panel(1, False), complete=False), False)


def test_scheduler_coverage_and_shared_drift_are_separate_controls():
    controls = cal._controls()
    assert controls["periodic_scheduler_period_seconds"] == 1440
    assert controls["periodic_scheduler_p"] == [1] * 4
    assert controls["misspecified_minute_p"] == [1 / 24] * 4
    assert controls["incomplete_abstentions"] == 4
    step = controls["shared_activity_step"]
    assert step["valid_rotation_null"] is False
    assert step["p"] == [1 / cal.PERIODS] * 4
    assert step["by_selected"] == 4


def test_binary_intervals_and_deterministic_replay():
    assert cal._binary(0, 20)["ci95"] == pytest.approx([0, 1 - 0.025 ** (1 / 20)])
    assert cal._binary(20, 20)["ci95"] == pytest.approx([0.025 ** (1 / 20), 1])
    report = cal.calibrate(6)
    assert report == cal.calibrate(6)
    assert report["global_null_fdr"]["panels"] == 6
    assert report["mixed"]["planted_pair_recovery"]["panels"] == 6
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("bad", [0, True, 1.5, 10_001])
def test_replicate_budget(bad):
    with pytest.raises(ValueError, match="replicates"):
        cal.calibrate(bad)
