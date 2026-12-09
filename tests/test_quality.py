import numpy as np
import pandas as pd
import pytest

from speech_selection.augmentation import add_noise
from speech_selection.quality import (
    clipping_ratio,
    compute_frame_powers,
    compute_quality_scores,
    compute_recording_metrics,
    estimate_snr,
    speech_activity_ratio,
)


@pytest.mark.parametrize(
    ("waveform", "frame", "hop", "expected"),
    [
        ([1, 2, 3, 4], 2, 1, [2.5, 6.5, 12.5]),
        ([1, 2, 3, 4], 2, 2, [2.5, 12.5]),
        ([1, 2, 3, 4, 99], 2, 2, [2.5, 12.5]),
        ([1, 2, 3], 3, 4, [14 / 3]),
    ],
)
def test_complete_frame_powers(waveform, frame, hop, expected):
    np.testing.assert_array_equal(compute_frame_powers(waveform, frame, hop), expected)


@pytest.mark.parametrize(
    ("waveform", "frame", "hop"),
    [
        ([], 2, 1),
        ([1], 2, 1),
        (1, 1, 1),
        ([[1, 2]], 2, 1),
        ([0, np.nan], 2, 1),
        ([0, np.inf], 2, 1),
        ([1, 2], 0, 1),
        ([1, 2], 2, -1),
        ([1, 2], 2.0, 1),
        ([1, 2], 2, True),
    ],
)
def test_frame_validation(waveform, frame, hop):
    with pytest.raises(ValueError):
        compute_frame_powers(waveform, frame, hop)


@pytest.mark.parametrize(
    ("waveform", "percentile"),
    [
        (np.zeros(1600), 10),
        (np.ones(1600), 10),
        (np.full(1601, 0.1), 10),
        (np.r_[np.ones(800), np.full(800, 2)], 100),
    ],
)
def test_snr_undefined_powers(waveform, percentile):
    assert np.isnan(estimate_snr(waveform, percentile))


def test_snr_uses_total_waveform_power_including_unframed_tail():
    waveform = np.r_[np.ones(400), 21]
    assert estimate_snr(waveform) == pytest.approx(10 * np.log10(440 / 401))


@pytest.mark.parametrize("target", [-5, 0, 10, 30])
def test_snr_recovers_injected_levels_with_noise_only_frames(target):
    signal = np.r_[np.zeros(8000), np.ones(8000)]
    noise = np.tile([1, -1], 8000)
    mixture = add_noise(signal, noise, target)
    assert estimate_snr(mixture) == pytest.approx(target, abs=1e-10)
    assert estimate_snr(mixture * 0.125) == pytest.approx(target, abs=1e-10)


@pytest.mark.parametrize("percentile", [-1, 101, np.nan, np.inf])
def test_percentile_validation(percentile):
    for metric in (estimate_snr, speech_activity_ratio):
        with pytest.raises(ValueError, match="percentile"):
            metric(np.ones(400), noise_percentile=percentile)


def test_clipping_counts_both_polarities_and_threshold_boundary():
    samples = [-1, -0.99, -0.98, 0, 0.98, 0.99, 1]
    assert clipping_ratio(samples) == 4 / 7
    assert clipping_ratio(samples, threshold=1) == 2 / 7


@pytest.mark.parametrize(
    ("waveform", "threshold"),
    [
        ([], 1),
        ([[1]], 1),
        ([np.nan], 1),
        ([np.inf], 1),
        ([1], 0),
        ([1], 1.1),
        ([1], np.nan),
    ],
)
def test_clipping_validation(waveform, threshold):
    with pytest.raises(ValueError):
        clipping_ratio(waveform, threshold)


def test_activity_silence_constant_known_regions_and_strict_boundary():
    assert speech_activity_ratio(np.zeros(1040)) == 0
    assert speech_activity_ratio(np.ones(1040), threshold_multiplier=1) == 0
    waveform = np.r_[np.ones(560), np.full(480, 3)]
    assert speech_activity_ratio(waveform, noise_percentile=0) == 3 / 5
    assert speech_activity_ratio(0.125 * waveform, noise_percentile=0) == 3 / 5


@pytest.mark.parametrize("multiplier", [0, -1, np.nan, np.inf])
def test_activity_multiplier_validation(multiplier):
    with pytest.raises(ValueError, match="multiplier"):
        speech_activity_ratio(np.ones(400), threshold_multiplier=multiplier)


def test_composite_order_ties_penalty_and_input_unchanged():
    original = pd.DataFrame(
        {
            "snr_db": [30, 30, 30, 20, np.nan],
            "speech_activity": [0.9, 0.9, 0.5, 0.9, 0.9],
            "clipping_ratio": [0, 0.05, 0, 0, 0],
        },
        index=list("ABCDE"),
    )
    before = original.copy(deep=True)
    scored = compute_quality_scores(original)
    pd.testing.assert_frame_equal(original, before)
    np.testing.assert_allclose(scored.snr_rank, [2 / 3, 2 / 3, 2 / 3, 0, np.nan])
    np.testing.assert_allclose(scored.activity_rank, [2 / 3, 2 / 3, 0, 2 / 3, np.nan])
    assert scored.quality_score.sort_values(ascending=False).index.tolist() == list(
        "ACBDE"
    )
    assert scored.loc["A", "quality_score"] == pytest.approx(2 / 3)
    assert scored.loc["C", "quality_score"] == pytest.approx(0.7 * 2 / 3)
    assert scored.loc["D", "quality_score"] == pytest.approx(0.3 * 2 / 3)
    assert scored.loc["A", "quality_score"] - scored.loc[
        "B", "quality_score"
    ] == pytest.approx(0.25)


@pytest.mark.parametrize(
    ("snr", "ranks"),
    [
        ([30, 30, 30], [0.5, 0.5, 0.5]),
        ([1, np.nan, np.inf, -np.inf, 2], [0, np.nan, np.nan, np.nan, 1]),
        ([np.inf, 42, -np.inf], [np.nan, 0.5, np.nan]),
        ([np.nan, np.inf, -np.inf], [np.nan, np.nan, np.nan]),
        ([], []),
    ],
)
def test_composite_missing_ranks_and_degenerate_pools(snr, ranks):
    df = pd.DataFrame(
        {
            "snr_db": snr,
            "speech_activity": [0.5] * len(snr),
            "clipping_ratio": [0] * len(snr),
        }
    )
    scored = compute_quality_scores(df, snr_weight=0)
    np.testing.assert_array_equal(scored.snr_rank, ranks)
    np.testing.assert_array_equal(
        scored.activity_rank, np.where(np.isnan(ranks), np.nan, 0.5)
    )
    np.testing.assert_array_equal(scored.quality_score.isna(), np.isnan(ranks))


def test_composite_uses_same_pool_for_both_ranks_with_missing_metrics():
    df = pd.DataFrame(
        {
            "snr_db": [10, 20, np.nan, 100, -500],
            "speech_activity": [0.8, 0.2, 1, np.inf, 0],
            "clipping_ratio": [0, 0.2, 0, 0, None],
        },
        index=[1, 1, 2, 2, 3],
    )
    scored = compute_quality_scores(df)
    assert scored.index.equals(df.index)
    np.testing.assert_array_equal(scored.snr_rank, [0, 1, np.nan, np.nan, np.nan])
    np.testing.assert_array_equal(scored.activity_rank, [1, 0, np.nan, np.nan, np.nan])
    np.testing.assert_allclose(
        scored.quality_score, [0.3, -0.3, np.nan, np.nan, np.nan]
    )


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("speech_activity", -0.1),
        ("clipping_ratio", 1.1),
        ("clipping_ratio", -0.01),
        ("snr_db", "wrong"),
    ],
)
def test_composite_metric_validation(column, value):
    values = {"snr_db": 42, "speech_activity": 0.5, "clipping_ratio": 0}
    values[column] = value
    with pytest.raises(ValueError):
        compute_quality_scores(pd.DataFrame([values]))


def test_composite_requires_columns_and_valid_weights():
    with pytest.raises(ValueError, match="Missing"):
        compute_quality_scores(pd.DataFrame())
    frame = pd.DataFrame(
        {"snr_db": [1], "speech_activity": [0.5], "clipping_ratio": [0]}
    )
    for kwargs in (
        {"snr_weight": -1},
        {"activity_weight": np.nan},
        {"clipping_penalty": np.inf},
    ):
        with pytest.raises(ValueError):
            compute_quality_scores(frame, **kwargs)


def test_digital_silence_is_excluded_only_from_noise_floor():
    waveform = np.repeat([0, 0.25, 1], 3200)
    powers = compute_frame_powers(waveform)
    noise = np.percentile(powers[powers > 0], 10)
    revised = compute_recording_metrics(waveform)
    original = compute_recording_metrics(waveform, exclude_zero_frames=False)
    assert np.isnan(original["snr_db"])
    assert revised["snr_db"] == pytest.approx(
        10 * np.log10((np.mean(waveform**2) - noise) / noise)
    )
    assert (
        revised["speech_activity"] == np.count_nonzero(powers > 4 * noise) / powers.size
    )
    assert revised["speech_activity"] < original["speech_activity"]


def test_recording_metrics_share_frames_and_noise_floor(monkeypatch):
    from unittest.mock import Mock

    from speech_selection import quality

    frames = Mock(wraps=quality.compute_frame_powers)
    percentile = Mock(wraps=np.percentile)
    monkeypatch.setattr(quality, "compute_frame_powers", frames)
    monkeypatch.setattr(quality.np, "percentile", percentile)
    waveform = np.repeat([0.125, 0.25, 1], 3200)
    combined = compute_recording_metrics(waveform)
    frames.assert_called_once()
    percentile.assert_called_once()
    assert combined == compute_recording_metrics(waveform, exclude_zero_frames=False)
    assert combined == {
        "snr_db": estimate_snr(waveform),
        "speech_activity": speech_activity_ratio(waveform),
        "clipping_ratio": clipping_ratio(waveform),
    }


def test_overflowed_powers_and_no_positive_complete_frames_are_explicit():
    huge = compute_recording_metrics(np.full(400, 1e200))
    assert np.isnan(huge["snr_db"])
    assert np.isnan(huge["speech_activity"])
    assert huge["clipping_ratio"] == 1
    silent_frames = compute_recording_metrics(np.r_[np.zeros(400), 0.5])
    assert np.isnan(silent_frames["snr_db"])
    assert silent_frames["speech_activity"] == 0
