"""Frame-energy proxies for recording quality."""

from math import isfinite, log10
from typing import TypedDict

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

FRAME_LENGTH = 400
HOP_LENGTH = 160
NOISE_PERCENTILE = 10
ACTIVITY_MULTIPLIER = 4.0
CLIPPING_THRESHOLD = 0.99


class RecordingMetrics(TypedDict):
    snr_db: float
    speech_activity: float
    clipping_ratio: float


def _waveform_array(waveform: ArrayLike) -> NDArray[np.float64]:
    samples = np.asarray(waveform, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("Waveform must be nonempty, finite, and one-dimensional")
    return samples


def _validate_percentile(percentile: float) -> None:
    if not 0 <= percentile <= 100:
        raise ValueError("noise_percentile must be between 0 and 100")


def compute_frame_powers(
    waveform: ArrayLike, frame_length: int = FRAME_LENGTH, hop_length: int = HOP_LENGTH
) -> NDArray[np.float64]:
    """Return mean squared amplitudes of all complete rectangular frames."""
    for name, length in (("frame_length", frame_length), ("hop_length", hop_length)):
        if (
            isinstance(length, (bool, np.bool_))
            or not isinstance(length, (int, np.integer))
            or length <= 0
        ):
            raise ValueError(f"{name} must be a positive integer")
    samples = _waveform_array(waveform)
    if samples.size < frame_length:
        raise ValueError("Waveform is shorter than one frame")
    frames = np.lib.stride_tricks.sliding_window_view(samples, frame_length)[
        ::hop_length
    ]
    with np.errstate(over="ignore", under="ignore"):
        return np.mean(frames**2, axis=1)


def _noise_floor(
    powers: NDArray[np.float64], percentile: float, exclude_zero_frames: bool
) -> float:
    if not np.isfinite(powers).all():
        return np.nan
    inputs = powers[powers > 0] if exclude_zero_frames else powers
    return float(np.percentile(inputs, percentile)) if inputs.size else 0.0


def _snr(samples: NDArray[np.float64], noise_power: float) -> float:
    if not isfinite(noise_power) or noise_power <= 0 or np.all(samples == samples[0]):
        return np.nan
    with np.errstate(over="ignore", under="ignore"):
        speech_power = float(np.mean(samples**2)) - noise_power
    if not isfinite(speech_power) or speech_power <= 0:
        return np.nan
    ratio = speech_power / noise_power
    if not isfinite(ratio) or ratio == 0:
        return 10 * (log10(speech_power) - log10(noise_power))
    return float(10 * np.log10(ratio))


def _validate_multiplier(multiplier: float) -> None:
    if not isfinite(multiplier) or multiplier <= 0:
        raise ValueError("threshold_multiplier must be finite and positive")


def _activity(
    powers: NDArray[np.float64], noise_power: float, multiplier: float
) -> float:
    if not isfinite(noise_power):
        return np.nan
    return float(np.mean(powers > multiplier * noise_power))


def _validate_threshold(threshold: float) -> None:
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")


def _clipping(samples: NDArray[np.float64], threshold: float) -> float:
    return float(np.mean(np.abs(samples) >= threshold))


def estimate_snr(
    waveform: ArrayLike, noise_percentile: float = NOISE_PERCENTILE
) -> float:
    """Estimate SNR in dB using a percentile of strictly positive frame powers."""
    _validate_percentile(noise_percentile)
    samples = np.asarray(waveform, dtype=np.float64)
    powers = compute_frame_powers(samples)
    return _snr(samples, _noise_floor(powers, noise_percentile, True))


def clipping_ratio(waveform: ArrayLike, threshold: float = CLIPPING_THRESHOLD) -> float:
    """Count near-saturation samples in normalized PCM audio.

    Clipping followed by amplitude rescaling can escape this proxy.
    """
    _validate_threshold(threshold)
    return _clipping(_waveform_array(waveform), threshold)


def speech_activity_ratio(
    waveform: ArrayLike,
    noise_percentile: float = NOISE_PERCENTILE,
    threshold_multiplier: float = ACTIVITY_MULTIPLIER,
) -> float:
    """Measure the share of all frames above a positive-frame noise threshold."""
    _validate_percentile(noise_percentile)
    _validate_multiplier(threshold_multiplier)
    powers = compute_frame_powers(waveform)
    noise_power = _noise_floor(powers, noise_percentile, True)
    return _activity(powers, noise_power, threshold_multiplier)


def compute_recording_metrics(
    waveform: ArrayLike,
    noise_percentile: float = NOISE_PERCENTILE,
    threshold_multiplier: float = ACTIVITY_MULTIPLIER,
    clipping_threshold: float = CLIPPING_THRESHOLD,
    *,
    exclude_zero_frames: bool = True,
) -> RecordingMetrics:
    """Compute all three metrics with one frame-power and noise-floor calculation.

    Set exclude_zero_frames=False only to reproduce the original estimators.
    """
    _validate_percentile(noise_percentile)
    _validate_multiplier(threshold_multiplier)
    _validate_threshold(clipping_threshold)
    samples = np.asarray(waveform, dtype=np.float64)
    powers = compute_frame_powers(samples)
    noise_power = _noise_floor(powers, noise_percentile, exclude_zero_frames)
    return {
        "snr_db": _snr(samples, noise_power),
        "speech_activity": _activity(powers, noise_power, threshold_multiplier),
        "clipping_ratio": _clipping(samples, clipping_threshold),
    }


def compute_quality_scores(
    df: pd.DataFrame,
    snr_weight: float = 0.7,
    activity_weight: float = 0.3,
    clipping_penalty: float = 5.0,
) -> pd.DataFrame:
    """Rank the full candidate pool and return a copy with both ranks and the score.

    Both ranks use the same rows with finite SNR, activity and clipping. A lone
    eligible row receives midpoint ranks. Incomplete rows remain unscored.
    """
    required = ("snr_db", "speech_activity", "clipping_ratio")
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")
    missing = set(required).difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    for name, value in (
        ("snr_weight", snr_weight),
        ("activity_weight", activity_weight),
        ("clipping_penalty", clipping_penalty),
    ):
        if not isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")

    metrics = df.loc[:, list(required)].apply(pd.to_numeric)
    if any(pd.api.types.is_complex_dtype(dtype) for dtype in metrics.dtypes):
        raise ValueError("Quality metrics must be real numbers")
    metrics = metrics.astype("float64")
    finite = np.isfinite(metrics)
    for name in ("speech_activity", "clipping_ratio"):
        if not metrics.loc[finite[name], name].between(0, 1).all():
            raise ValueError(f"Finite {name} must be in [0, 1]")

    eligible = finite.all(axis=1)
    ranks = (
        metrics[["snr_db", "speech_activity"]].where(eligible).rank(method="average")
    )
    n_valid = int(eligible.sum())
    if n_valid == 1:
        ranks = ranks.mask(eligible, 0.5)
    elif n_valid > 1:
        ranks = (ranks - 1) / (n_valid - 1)

    score = (
        snr_weight * ranks["snr_db"]
        + activity_weight * ranks["speech_activity"]
        - clipping_penalty * metrics["clipping_ratio"].where(eligible)
    )
    return df.assign(
        snr_rank=ranks["snr_db"],
        activity_rank=ranks["speech_activity"],
        quality_score=score,
    )
