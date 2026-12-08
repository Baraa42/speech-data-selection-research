from itertools import pairwise

import numpy as np
import pytest
from scipy.signal import welch

from speech_selection.augmentation import add_noise, generate_pink_noise


@pytest.mark.parametrize("target", [-20, -5, 0, 10, 40])
def test_add_noise_hits_requested_snr(target):
    rng = np.random.default_rng(42)
    signal, noise = rng.standard_normal((2, 4096))
    result = add_noise(signal, noise, target)
    measured = 10 * np.log10(np.mean(signal**2) / np.mean((result - signal) ** 2))
    assert measured == pytest.approx(target, abs=1e-10)


def test_add_noise_does_not_clip_normalize_or_change_inputs():
    signal = np.array([1.0, -1.0])
    noise = np.array([1.0, -1.0])
    np.testing.assert_array_equal(add_noise(signal, noise, 0), [2.0, -2.0])
    np.testing.assert_array_equal(signal, [1.0, -1.0])
    np.testing.assert_array_equal(noise, [1.0, -1.0])


@pytest.mark.parametrize(
    ("signal", "noise", "target"),
    [
        ([], [], 0),
        ([[1]], [[1]], 0),
        ([1, 2], [1], 0),
        ([1], [[1]], 0),
        ([np.nan], [1], 0),
        ([1], [np.inf], 0),
        ([0], [1], 0),
        ([1], [0], 0),
        ([1], [1], np.inf),
        ([1], [1], np.nan),
        ([1], [1], 4000),
        ([1], [1], -4000),
        ([1e-50], [1], -3200),
        ([1], [1], 1000),
        ([1e200], [1], 0),
        ([1e-200], [1], 0),
    ],
)
def test_add_noise_rejects_invalid_or_unrepresentable_experiments(
    signal, noise, target
):
    with pytest.raises(ValueError):
        add_noise(signal, noise, target)


@pytest.mark.parametrize("n", [1, 4095, 4096])
def test_seeded_pink_noise_preserves_length_and_removes_dc(n):
    pink = generate_pink_noise(n, 16000, np.random.default_rng(42))
    same = generate_pink_noise(n, 16000, np.random.default_rng(42))
    assert pink.shape == (n,)
    assert abs(pink.mean()) < 1e-12
    np.testing.assert_array_equal(pink, same)
    if n > 1:
        assert np.mean(pink**2) > 0
        high_rate = generate_pink_noise(n, 32000, np.random.default_rng(42))
        np.testing.assert_allclose(high_rate * np.sqrt(2), pink, atol=1e-12)


def test_pink_noise_has_approximately_inverse_frequency_psd():
    sr = 16000
    pink = generate_pink_noise(2**17, sr, np.random.default_rng(42))
    frequencies, psd = welch(pink, fs=sr, nperseg=2048)
    octave_edges = 125 * 2 ** np.arange(6)
    powers = [
        psd[(frequencies >= low) & (frequencies < high)].mean()
        for low, high in pairwise(octave_edges)
    ]
    centers = np.sqrt(octave_edges[:-1] * octave_edges[1:])
    slope, _ = np.polyfit(np.log10(centers), np.log10(powers), 1)
    assert slope == pytest.approx(-1, abs=0.07)


@pytest.mark.parametrize(
    ("n", "sr"),
    [
        (0, 16000),
        (-1, 16000),
        (1.5, 16000),
        (True, 16000),
        (1, 0),
        (1, -1),
        (1, np.inf),
        (1, np.nan),
    ],
)
def test_pink_noise_validation(n, sr):
    with pytest.raises(ValueError):
        generate_pink_noise(n, sr, np.random.default_rng(42))
