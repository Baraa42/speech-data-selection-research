import sys
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from speech_selection.evaluation import (
    compare_paired,
    evaluate,
    evaluate_encoded,
    summarize_results,
)
from speech_selection.metrics import normalize_english
from speech_selection.scribe import ScribeASR, ScribeError


@pytest.fixture
def convert():
    return Mock(return_value=SimpleNamespace(text="Chapter 16.", words=[]))


def recognizer(convert):
    return ScribeASR(SimpleNamespace(speech_to_text=SimpleNamespace(convert=convert)))


def encoded_audio(waveform, rate=16_000):
    audio = BytesIO()
    sf.write(audio, waveform, rate, format="FLAC", subtype="PCM_16")
    return audio.getvalue()


def test_waveform_uses_in_memory_flac_and_benchmark_options(convert):
    waveform = np.array([-1, -0.5, 0, 0.25, 32767 / 32768])

    def inspect(*, file, **options):
        assert isinstance(file, BytesIO)
        assert file.tell() == 0
        info = sf.info(file)
        assert info.format == "FLAC"
        assert info.subtype == "PCM_16"
        file.seek(0)
        decoded, rate = sf.read(file)
        assert rate == 16_000
        np.testing.assert_array_equal(decoded, waveform)
        assert options == {
            "model_id": "scribe_v3",
            "language_code": "eng",
            "tag_audio_events": False,
            "diarize": False,
        }
        return convert.return_value

    convert.side_effect = inspect
    assert recognizer(convert).transcribe(waveform, 16_000) == "Chapter 16."


def test_encoded_audio_is_unchanged_and_word_metadata_is_retained(convert):
    payload = encoded_audio(np.zeros(400))
    word = SimpleNamespace(text="Chapter", start=0.1, end=0.3, logprob=-0.2)
    convert.return_value.words = [word]

    def inspect(*, file, **_):
        assert file.read() == payload
        return convert.return_value

    convert.side_effect = inspect
    result = recognizer(convert).transcribe_bytes(payload)
    assert result is convert.return_value
    assert result.words == [word]


@pytest.mark.parametrize(
    "response", [None, SimpleNamespace(), SimpleNamespace(text=" \n")]
)
def test_empty_response_fails_explicitly(convert, response):
    convert.return_value = response
    with pytest.raises(ScribeError, match="empty transcription"):
        recognizer(convert).transcribe([0], 16_000)


@pytest.mark.parametrize(
    ("waveform", "rate"),
    [
        ([], 16_000),
        ([[0, 0]], 16_000),
        ([np.nan], 16_000),
        ([np.inf], 16_000),
        ([0], 8_000),
        ([1], 16_000),
        ([-1.01], 16_000),
    ],
)
def test_invalid_waveform_never_reaches_api(convert, waveform, rate):
    with pytest.raises(ValueError):
        recognizer(convert).transcribe(waveform, rate)
    convert.assert_not_called()


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"invalid",
        encoded_audio(np.zeros((400, 2))),
        encoded_audio(np.zeros(400), 8_000),
    ],
)
def test_invalid_encoded_audio_never_reaches_api(convert, payload):
    with pytest.raises(ValueError):
        recognizer(convert).transcribe_bytes(payload)
    convert.assert_not_called()


def test_api_failure_hides_sdk_error_details_and_does_not_retry(convert):
    convert.side_effect = RuntimeError("sensitive request context")
    with pytest.raises(ScribeError, match="request failed") as raised:
        recognizer(convert).transcribe([0], 16_000)
    assert "sensitive" not in str(raised.value)
    assert raised.value.__suppress_context__
    convert.assert_called_once()


def test_from_env_requires_a_key(monkeypatch):
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ELEVENLABS_API_KEY"):
        ScribeASR.from_env()


def test_from_env_uses_the_optional_sdk_and_environment_key(monkeypatch, convert):
    client = SimpleNamespace(speech_to_text=SimpleNamespace(convert=convert))
    factory = Mock(return_value=client)
    monkeypatch.setitem(
        sys.modules, "elevenlabs.client", SimpleNamespace(ElevenLabs=factory)
    )
    monkeypatch.setenv("ELEVENLABS_API_KEY", "fake-test-key")
    assert ScribeASR.from_env().transcribe([0], 16_000) == "Chapter 16."
    factory.assert_called_once_with(api_key="fake-test-key")


def test_shared_evaluation_uses_whisper_normalization_and_matches_recordings(convert):
    samples = [
        {
            "id": "recording-a",
            "speaker_id": 37,
            "audio": {"bytes": encoded_audio(np.zeros(400))},
            "text": "CHAPTER SIXTEEN",
        }
    ]
    normalizer = Mock(side_effect=normalize_english)
    whisper = SimpleNamespace(
        transcribe=Mock(return_value="Chapter fifteen."),
        tokenizer=SimpleNamespace(normalize=normalizer),
    )
    scribe = recognizer(convert)
    baseline = evaluate(samples, whisper)
    candidate = evaluate_encoded(
        samples, lambda audio: scribe.transcribe_bytes(audio).text, normalize=normalizer
    )
    assert normalizer.call_count == 4
    assert candidate[0]["id"] == "recording-a"
    assert candidate[0]["reference"] == baseline[0]["reference"] == "CHAPTER SIXTEEN"
    assert summarize_results(candidate)["wer"] == 0
    assert summarize_results(candidate)["total_words"] == 2
    assert compare_paired(baseline, candidate)["error_deltas"] == {"recording-a": -1}
