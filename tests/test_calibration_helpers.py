"""Tests for the frozen Jaccard calibration laws and panel summaries."""

import numpy as np
import pytest

from examples import calibrate_jaccard as calibration


@pytest.mark.parametrize("case_id, replicate", [(0, 0), (1, 7), (5, 499)])
def test_public_shift_seed_matches_explicit_pcg64_seed_sequence(case_id, replicate):
    expected = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([20261220, case_id, replicate, 2]))
    )
    actual = np.random.default_rng(calibration._shift_seed(case_id, replicate))
    assert actual.bit_generator.state == expected.bit_generator.state
    np.testing.assert_array_equal(
        actual.integers(0, 3072, size=999), expected.integers(0, 3072, size=999)
    )


def test_circular_bursts_use_modular_four_bin_blocks_and_independent_rotations():
    rng = np.random.default_rng([20261220, 1, 7, 0])
    starts = rng.random((3072, 3)) < 0.02
    rotations = rng.integers(0, 3072, size=3)
    assert starts[-3:].any()
    assert len(set(rotations)) == 3
    expected = np.zeros((3072, 3), dtype=bool)
    for time, column in zip(*np.nonzero(starts)):
        for lag in range(4):
            expected[(time + lag + rotations[column]) % 3072, column] = True
    np.testing.assert_array_equal(calibration._activity_values(1, 7), expected)


def test_missing_law_masks_only_last_column_on_independent_stream():
    expected = (
        np.random.default_rng([20261220, 5, 11, 0]).random((3072, 3)) < 0.08
    ).astype(float)
    random_missing = np.random.default_rng([20261220, 5, 11, 1]).random(3072) < 0.05
    expected[random_missing, 2] = np.nan
    expected[:24, 2] = np.nan

    actual = calibration._activity_values(5, 11)
    np.testing.assert_array_equal(actual, expected)
    assert np.isnan(actual[:24, 2]).all()
    assert np.isnan(actual[24:, 2]).any()
    assert np.isfinite(actual[:, :2]).all()


def test_panel_counts_use_unique_pairs_and_include_threshold_equality():
    pvalues = np.array(
        [[np.nan, 0.02, 0.01], [0.02, np.nan, np.nan], [0.01, np.nan, np.nan]]
    )
    qvalues = np.array(
        [[np.nan, 0.05, 0.03], [0.05, np.nan, np.nan], [0.03, np.nan, np.nan]]
    )
    support = np.array([[3072, 3072, 2860], [3072, 3072, 2860], [2860, 2860, 2860]])
    row = calibration._panel_metrics("strong_pair", pvalues, qvalues, support, 2)
    assert row["raw_pair_01_reject"] == 1
    assert row["eligible_pairs"] == row["selected_by_pairs"] == ((0, 1), (0, 2))
    assert row["tested_pairs"] == row["by_rejections"] == 2
    assert row["false_discoveries"] == row["true_hits"] == 1
    assert (row["support_01"], row["support_02"], row["support_12"]) == (
        3072,
        2860,
        2860,
    )
    stress = calibration._panel_metrics("shared_shock", pvalues, qvalues, support, 2)
    assert stress["by_rejections"] == 2
    assert stress["false_discoveries"] is None


def test_exact_binomial_confidence_limits_at_both_endpoints():
    zero = calibration._binomial_summary(0, 20)
    all_events = calibration._binomial_summary(20, 20)
    assert zero["rate"] == 0.0
    assert all_events["rate"] == 1.0
    assert zero["ci95"] == pytest.approx([0.0, 1.0 - 0.025 ** (1 / 20)])
    assert all_events["ci95"] == pytest.approx([0.025 ** (1 / 20), 1.0])


def test_mixed_fdp_uses_panel_means_and_upper_bound_for_zero_false_discoveries():
    no_flags = {"false_discoveries": 0, "by_rejections": 0, "true_hits": 0}
    one_false = {"false_discoveries": 1, "by_rejections": 2, "true_hits": 1}
    mixed = calibration._mixed_family(4, [one_false, no_flags])
    assert mixed["mean_fdp"]["value"] == 0.25
    assert mixed["mean_fdp"]["ci95"] == [0.0, 0.5]
    assert (
        mixed["any_false_discovery"]["rate"]
        == mixed["planted_pair_recall"]["rate"]
        == 0.5
    )

    zero = calibration._mixed_family(4, [no_flags, no_flags])
    assert zero["mean_fdp"]["value"] == 0.0
    assert zero["mean_fdp"]["ci95"] == pytest.approx([0.0, 1.0 - 0.025**0.5])


def test_release_gates_use_full_valid_null_cases_only():
    row = {
        "raw_pair_01_reject": 0,
        "by_rejections": 0,
        "tested_pairs": 3,
        "eligible_pairs": ((0, 1), (0, 2), (1, 2)),
        "support_01": 3072,
        "support_02": 3072,
        "support_12": 3072,
    }
    assert calibration._summarize_case(0, [row] * 10)["release_gates"] == {}
    full = calibration._summarize_case(0, [row] * 500)
    assert full["release_gates"] == {
        "raw_pair_01_rejection": True,
        "any_by_rejection": True,
    }
    assert full["eligible_panel_counts"] == {"0-1": 500, "0-2": 500, "1-2": 500}
    high_raw_rejection = {**row, "raw_pair_01_reject": 1}
    failed = calibration._summarize_case(1, [high_raw_rejection] * 500)
    assert failed["release_gates"]["raw_pair_01_rejection"] is False
    assert (
        calibration._summarize_case(2, [high_raw_rejection] * 500)["release_gates"]
        == {}
    )
