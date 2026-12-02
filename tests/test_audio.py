from io import BytesIO

import numpy as np
import pytest
import soundfile as sf

from speech_selection.audio import (
    CHUNK_SAMPLES,
    SAMPLE_RATE,
    decode_audio,
    hz_to_mel_slaney,
    mel_to_hz_slaney,
    slaney_mel_filter_bank,
    whisper_log_mel,
)


def test_decode_audio_bytes_preserves_channels_and_rate():
    samples = np.array([[0, -0.5], [0.25, 0.5]], dtype=np.float32)
    audio = BytesIO()
    sf.write(audio, samples, 8_000, format="WAV", subtype="PCM_16")
    decoded, rate = decode_audio(audio.getvalue())
    assert rate == 8_000
    assert decoded.dtype == np.float32
    np.testing.assert_array_equal(decoded, samples)


def test_slaney_scale_landmarks_and_inverse():
    frequencies = np.array([0, 100, 500, 999, 1_000, 1_001, 2_000, 6_400, 8_000])
    mels = hz_to_mel_slaney(frequencies)
    np.testing.assert_allclose(mels[[0, 1, 2, 4, 7]], [0, 1.5, 7.5, 15, 42])
    assert np.all(np.diff(mels) > 0)
    np.testing.assert_allclose(mel_to_hz_slaney(mels), frequencies)


def test_mel_filters_are_area_normalized_triangles():
    filters = slaney_mel_filter_bank()
    assert filters.shape == (80, 201)
    assert filters.dtype == np.float32
    assert (filters >= 0).all()
    np.testing.assert_array_equal(filters[:, [0, -1]], 0)
    # Discrete 40 Hz bins approximate the unit area of the continuous triangles.
    np.testing.assert_allclose(filters[::10].sum(axis=1) * 40, 1, atol=0.07)


def test_silence_hits_log_floor_and_has_whisper_shape():
    features = whisper_log_mel(np.zeros(800, dtype=np.float32), SAMPLE_RATE)
    assert features.shape == (80, 3000)
    assert features.dtype == np.float32
    np.testing.assert_array_equal(features, -1.5)


def test_impulse_verifies_centering_hann_power_and_dynamic_range():
    waveform = np.array([1.0], dtype=np.float32)
    features = whisper_log_mel(waveform, SAMPLE_RATE)
    # In the first centered frame the impulse lands at the Hann peak, so every
    # FFT bin has unit power. In the next frame it lands at window index 40.
    peak_log_power = np.log10(slaney_mel_filter_bank().sum(axis=1))
    hann_at_40 = 0.5 - 0.5 * np.cos(2 * np.pi * 40 / 400)
    np.testing.assert_allclose(features[:, 0], (peak_log_power + 4) / 4, atol=1e-6)
    np.testing.assert_allclose(
        features[:, 1], (peak_log_power + 2 * np.log10(hann_at_40) + 4) / 4, atol=1e-6
    )
    np.testing.assert_allclose(features[:, 2:], features.max() - 2, atol=1e-6)


def test_preprocessing_pads_and_truncates_to_the_same_chunk():
    short = np.ones(321, dtype=np.float32)
    padded = np.pad(short, (0, CHUNK_SAMPLES - short.size))
    long = np.append(padded, np.float32(1))
    expected = whisper_log_mel(short, SAMPLE_RATE)
    np.testing.assert_array_equal(whisper_log_mel(padded, SAMPLE_RATE), expected)
    np.testing.assert_array_equal(whisper_log_mel(long, SAMPLE_RATE), expected)


@pytest.mark.parametrize(
    ("waveform", "rate", "match"),
    [
        (np.zeros(1), 8_000, "16000 Hz"),
        (np.zeros((2, 2)), SAMPLE_RATE, "mono"),
        (np.array([np.nan]), SAMPLE_RATE, "finite"),
    ],
)
def test_preprocessing_rejects_unsupported_waveforms(waveform, rate, match):
    with pytest.raises(ValueError, match=match):
        whisper_log_mel(waveform, rate)
