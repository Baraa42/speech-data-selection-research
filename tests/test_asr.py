from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from speech_selection import asr
from speech_selection.audio import CHUNK_SAMPLES, SAMPLE_RATE


@pytest.fixture
def recognizer():
    model = Mock(device=torch.device("cpu"), dtype=torch.float64)
    model.eval.return_value = model
    model.generate.return_value = torch.tensor([[42, 43]])
    tokenizer = Mock()
    tokenizer.decode.return_value = " Transcription."
    extractor = Mock(
        return_value=SimpleNamespace(input_features=torch.zeros(1, 80, 3000))
    )
    return asr.WhisperASR(model, tokenizer, extractor)


@pytest.mark.parametrize(
    ("kwargs", "beams", "tokens"),
    [({}, 5, 200), ({"num_beams": 1, "max_new_tokens": 64}, 1, 64)],
)
def test_transcribe_runs_official_extractor_and_generation(
    recognizer, kwargs, beams, tokens
):
    def generate(**options):
        assert torch.is_inference_mode_enabled()
        assert options["input_features"].shape == (1, 80, 3000)
        assert options["input_features"].dtype == torch.float64
        assert options["input_features"].device == recognizer.model.device
        assert options["num_beams"] == beams
        assert options["max_new_tokens"] == tokens
        assert options["do_sample"] is False
        assert options["return_timestamps"] is False
        return torch.tensor([[42, 43]])

    recognizer.model.generate.side_effect = generate
    waveform = np.zeros(400, dtype=np.float32)
    assert recognizer.transcribe(waveform, SAMPLE_RATE, **kwargs) == " Transcription."
    recognizer.model.eval.assert_called_once_with()
    recognizer.feature_extractor.assert_called_once_with(
        waveform,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding="max_length",
        do_normalize=False,
    )
    recognizer.tokenizer.decode.assert_called_once_with(
        [42, 43], skip_special_tokens=True
    )


@pytest.mark.parametrize(
    ("waveform", "rate", "kwargs"),
    [
        (np.zeros(1), 8_000, {}),
        (np.zeros(0), SAMPLE_RATE, {}),
        (np.zeros((2, 2)), SAMPLE_RATE, {}),
        (np.zeros(CHUNK_SAMPLES + 1), SAMPLE_RATE, {}),
        (np.array([np.inf]), SAMPLE_RATE, {}),
        (np.zeros(1), SAMPLE_RATE, {"num_beams": 0}),
        (np.zeros(1), SAMPLE_RATE, {"max_new_tokens": 0}),
    ],
)
def test_transcribe_rejects_unsupported_input(recognizer, waveform, rate, kwargs):
    with pytest.raises(ValueError):
        recognizer.transcribe(waveform, rate, **kwargs)
    recognizer.feature_extractor.assert_not_called()


def test_from_pretrained_loads_matching_assets_and_places_model(
    monkeypatch, recognizer
):
    model = recognizer.model
    model.to.return_value = model
    load_model = Mock(return_value=model)
    load_tokenizer = Mock(return_value=recognizer.tokenizer)
    load_extractor = Mock(return_value=recognizer.feature_extractor)
    monkeypatch.setattr(
        asr,
        "WhisperForConditionalGeneration",
        SimpleNamespace(from_pretrained=load_model),
    )
    monkeypatch.setattr(
        asr, "WhisperTokenizer", SimpleNamespace(from_pretrained=load_tokenizer)
    )
    monkeypatch.setattr(
        asr, "WhisperFeatureExtractor", SimpleNamespace(from_pretrained=load_extractor)
    )

    loaded = asr.WhisperASR.from_pretrained(device="mps", local_files_only=True)
    for loader in (load_model, load_tokenizer, load_extractor):
        loader.assert_called_once_with("openai/whisper-tiny.en", local_files_only=True)
    model.to.assert_called_once_with("mps")
    assert loaded.model is model
    assert loaded.tokenizer is recognizer.tokenizer
    assert loaded.feature_extractor is recognizer.feature_extractor
