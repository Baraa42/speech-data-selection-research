"""Frame-energy proxies for recording quality."""

from math import isfinite

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray


def _waveform_array(waveform: ArrayLike) -> NDArray[np.float64]:
    samples = np.asarray(waveform, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("Waveform must be nonempty, finite, and one-dimensional")
    return samples


def _validate_percentile(percentile: float) -> None:
    if not 0 <= percentile <= 100:
        raise ValueError("noise_percentile must be between 0 and 100")


def compute_frame_powers(
    waveform: ArrayLike, frame_length: int = 400, hop_length: int = 160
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
    return np.mean(frames**2, axis=1)


def estimate_snr(waveform: ArrayLike, noise_percentile: float = 10) -> float:
    """Estimate SNR in dB using a low frame-power percentile as the noise floor."""
    _validate_percentile(noise_percentile)
    samples = np.asarray(waveform, dtype=np.float64)
    noise_power = np.percentile(compute_frame_powers(samples), noise_percentile)
    speech_power = np.mean(samples**2) - noise_power
    # Separate means can round differently even when every sample is identical.
    if noise_power <= 0 or speech_power <= 0 or np.all(samples == samples[0]):
        return np.nan
    return float(10 * np.log10(speech_power / noise_power))


def clipping_ratio(waveform: ArrayLike, threshold: float = 0.99) -> float:
    """Count near-saturation samples in normalized PCM audio.

    Clipping followed by amplitude rescaling can escape this proxy.
    """
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    return float(np.mean(np.abs(_waveform_array(waveform)) >= threshold))


def speech_activity_ratio(
    waveform: ArrayLike, noise_percentile: float = 10, threshold_multiplier: float = 4.0
) -> float:
    """Return an energy-based activity proxy with limited noise discrimination."""
    _validate_percentile(noise_percentile)
    if not isfinite(threshold_multiplier) or threshold_multiplier <= 0:
        raise ValueError("threshold_multiplier must be finite and positive")
    powers = compute_frame_powers(waveform)
    noise_power = np.percentile(powers, noise_percentile)
    return float(np.mean(powers > threshold_multiplier * noise_power))


def compute_quality_scores(
    df: pd.DataFrame,
    snr_weight: float = 0.8,
    activity_weight: float = 0.2,
    clipping_penalty: float = 5.0,
) -> pd.DataFrame:
    """Return a copy scored with provisional, nonnegative heuristic weights."""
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
    for name in ("speech_activity", "clipping_ratio"):
        if not metrics[name].between(0, 1).all():
            raise ValueError(f"{name} must be finite and in [0, 1]")

    snr = metrics["snr_db"]
    valid = np.isfinite(snr)
    ranks = snr.where(valid).rank(method="average")
    n_valid = valid.sum()
    if n_valid == 1:
        ranks = ranks.mask(valid, 0.5)
    elif n_valid > 1:
        ranks = (ranks - 1) / (n_valid - 1)

    score = (
        snr_weight * ranks
        + activity_weight * metrics["speech_activity"]
        - clipping_penalty * metrics["clipping_ratio"]
    )
    return df.assign(snr_rank=ranks, quality_score=score)
