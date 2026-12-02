from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from speech_selection import evaluation
from speech_selection.metrics import normalize_english


def test_load_subset_uses_notebook_stream_and_selection_defaults(monkeypatch):
    dataset = Mock()
    dataset.cast_column.return_value = dataset
    dataset.shuffle.return_value = dataset
    rows = [{"id": str(i)} for i in range(20)]
    dataset.take.side_effect = lambda limit: iter(rows[:limit])
    load = Mock(return_value=dataset)
    monkeypatch.setattr(evaluation, "load_dataset", load)

    assert evaluation.load_librispeech_validation_subset(revision="revision") == rows
    load.assert_called_once_with(
        "openslr/librispeech_asr",
        "clean",
        split="validation",
        streaming=True,
        revision="revision",
    )
    column, audio_feature = dataset.cast_column.call_args.args
    assert column == "audio"
    assert audio_feature.decode is False
    dataset.shuffle.assert_called_once_with(seed=42, buffer_size=100)
    dataset.take.assert_called_once_with(20)
    with pytest.raises(ValueError, match="found 20"):
        evaluation.load_librispeech_validation_subset(num_samples=21)


def test_evaluate_preserves_metadata_and_scores_with_checkpoint_normalizer(monkeypatch):
    audio = BytesIO()
    sf.write(audio, np.zeros(4_000), 16_000, format="FLAC")
    samples = [
        {
            "id": "speaker-chapter-0001",
            "speaker_id": 37,
            "audio": {"bytes": audio.getvalue()},
            "text": "CHAPTER SIXTEEN",
        }
    ]
    transcribe = Mock(return_value="Chapter 16.")
    normalize = Mock(side_effect=normalize_english)
    recognizer = SimpleNamespace(
        transcribe=transcribe, tokenizer=SimpleNamespace(normalize=normalize)
    )
    clock = iter([1.0, 1.125])
    monkeypatch.setattr(evaluation, "perf_counter", lambda: next(clock))

    assert evaluation.evaluate(iter(samples), recognizer, num_beams=2) == [
        {
            "id": "speaker-chapter-0001",
            "speaker_id": 37,
            "reference": "CHAPTER SIXTEEN",
            "prediction": "Chapter 16.",
            "edit_distance": 0,
            "reference_words": 2,
            "duration": 0.25,
            "inference_time": 0.125,
        }
    ]
    waveform, rate = transcribe.call_args.args
    assert waveform.shape == (4_000,)
    assert waveform.dtype == np.float32
    assert rate == 16_000
    assert transcribe.call_args.kwargs == {"num_beams": 2, "max_new_tokens": 200}
    assert normalize.call_count == 2


def test_evaluate_identifies_missing_audio_bytes():
    with pytest.raises(ValueError, match="missing-recording"):
        evaluation.evaluate(
            [{"id": "missing-recording", "audio": {"bytes": None}}], Mock()
        )


def recording(recording_id, errors, words=10, duration=2, inference_time=0.5):
    return {
        "id": recording_id,
        "speaker_id": 1,
        "reference": "reference",
        "prediction": "prediction",
        "edit_distance": errors,
        "reference_words": words,
        "duration": duration,
        "inference_time": inference_time,
    }


def test_summary_uses_ratios_of_sums():
    results = [recording("a", 1, 1, 1, 0.5), recording("b", 2, 9, 9, 1.5)]
    assert evaluation.summarize_results(iter(results)) == {
        "wer": 0.3,
        "total_errors": 3,
        "total_words": 10,
        "audio_duration": 10,
        "inference_time": 2,
        "rtf": 0.2,
    }


def test_paired_comparison_matches_ids_independent_of_order():
    baseline = [recording("a", 3), recording("b", 2), recording("c", 1)]
    candidate = [recording("b", 2), recording("c", 2), recording("a", 0)]
    assert evaluation.compare_paired(iter(baseline), iter(candidate)) == {
        "improved": 1,
        "unchanged": 1,
        "worsened": 1,
        "error_deltas": {"a": -3, "b": 0, "c": 1},
    }


@pytest.mark.parametrize(
    "candidate", [[], [recording("b", 1)], [recording("a", 1)] * 2]
)
def test_paired_comparison_rejects_missing_or_duplicate_ids(candidate):
    with pytest.raises(ValueError, match="recording IDs"):
        evaluation.compare_paired([recording("a", 1)], candidate)


def test_paired_comparison_rejects_different_references_for_same_id():
    before = recording("a", 2)
    after = {**before, "reference": "different"}
    with pytest.raises(ValueError, match="mismatched reference"):
        evaluation.compare_paired([before], [after])
