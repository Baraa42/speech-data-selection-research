import numpy as np
import pytest
from transformers import WhisperFeatureExtractor

from speech_selection.audio import (
    CHUNK_SAMPLES,
    SAMPLE_RATE,
    slaney_mel_filter_bank,
    whisper_log_mel,
)


@pytest.mark.integration
@pytest.mark.parametrize(
    "signal", ["silence", "short_noise", "overlength_noise", "tone"]
)
def test_features_match_official_whisper_extractor(signal):
    # The Tiny.en extractor uses these defaults. Instantiating it needs no Hub assets.
    extractor = WhisperFeatureExtractor()
    if signal == "silence":
        waveform = np.zeros(321, dtype=np.float32)
    elif signal == "tone":
        time = np.arange(16_071) / SAMPLE_RATE
        waveform = (0.25 * np.sin(2 * np.pi * 437 * time)).astype(np.float32)
    else:
        length = 23_491 if signal == "short_noise" else CHUNK_SAMPLES + 161
        waveform = 0.05 * np.random.default_rng(42).standard_normal(
            length, dtype=np.float32
        )

    official = extractor(
        waveform,
        sampling_rate=SAMPLE_RATE,
        return_tensors="np",
        padding="max_length",
        do_normalize=False,
    ).input_features[0]
    np.testing.assert_allclose(
        slaney_mel_filter_bank(), extractor.mel_filters.T, atol=2e-9
    )
    # Tiny FFT differences are amplified by the log in bins with little tone energy.
    atol = 1e-4 if signal == "tone" else 1e-5
    np.testing.assert_allclose(
        whisper_log_mel(waveform, SAMPLE_RATE), official, atol=atol, rtol=1e-5
    )
