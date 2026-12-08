"""Controlled synthetic noise for audio robustness experiments."""

from math import isfinite

import numpy as np
from numpy.typing import ArrayLike, NDArray


def add_noise(
    signal: ArrayLike, noise: ArrayLike, target_snr_db: float
) -> NDArray[np.float64]:
    """Add scaled noise at the requested power ratio without clipping or normalization.

    Both inputs must have positive power. Unrepresentable scaling raises ValueError.
    """
    signal = np.asarray(signal, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)
    if signal.ndim != 1 or signal.size == 0 or noise.shape != signal.shape:
        raise ValueError(
            "Signal and noise must be nonempty, one-dimensional, and equally sized"
        )
    if not np.isfinite(signal).all() or not np.isfinite(noise).all():
        raise ValueError("Signal and noise must be finite")
    if not isfinite(target_snr_db):
        raise ValueError("target_snr_db must be finite")

    try:
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            signal_power = np.mean(signal**2)
            noise_power = np.mean(noise**2)
            if signal_power <= 0 or noise_power <= 0:
                raise ValueError(
                    "Signal and noise must have positive representable power"
                )
            with np.errstate(under="raise"):
                linear_snr = np.power(10.0, target_snr_db / 10)
                alpha = np.sqrt(signal_power / (noise_power * linear_snr))
            mixed = signal + alpha * noise
    except FloatingPointError as error:
        raise ValueError(
            "Target SNR or waveform power is outside the numerical range"
        ) from error
    if alpha == 0 or np.array_equal(mixed, signal):
        raise ValueError("Noise contribution is too small to represent")
    return mixed


def generate_pink_noise(
    n: int, sr: float, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Shape white noise toward an approximate 1/f PSD at finite FFT resolution.

    The frequency resolution is sr/n and the DC bin is removed. Output power is
    left unnormalized. One sample has only a DC bin and therefore returns zero.
    """
    if (
        isinstance(n, (bool, np.bool_))
        or not isinstance(n, (int, np.integer))
        or n <= 0
    ):
        raise ValueError("n must be a positive integer")
    if not isfinite(sr) or sr <= 0:
        raise ValueError("sr must be finite and positive")

    white = rng.standard_normal(n)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1 / sr)
    spectrum[0] = 0
    spectrum[1:] /= np.sqrt(freqs[1:])
    return np.fft.irfft(spectrum, n=n)
