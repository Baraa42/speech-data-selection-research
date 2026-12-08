"""Run and compare short-form LibriSpeech validation experiments."""

from collections.abc import Callable, Iterable
from time import perf_counter
from typing import TYPE_CHECKING, TypedDict

from datasets import Audio, load_dataset
from numpy.typing import NDArray

from speech_selection.audio import decode_audio
from speech_selection.metrics import (
    aggregate_word_errors,
    real_time_factor,
    word_error_counts,
)

if TYPE_CHECKING:
    from speech_selection.asr import WhisperASR


class EncodedAudio(TypedDict):
    bytes: bytes | None


class LibriSpeechSample(TypedDict):
    id: str
    speaker_id: int
    audio: EncodedAudio
    text: str


class RecordingResult(TypedDict):
    id: str
    speaker_id: int
    reference: str
    prediction: str
    edit_distance: int
    reference_words: int
    duration: float
    inference_time: float


class PairedComparison(TypedDict):
    improved: int
    unchanged: int
    worsened: int
    error_deltas: dict[str, int]


def load_librispeech_validation_subset(
    *,
    num_samples: int = 20,
    seed: int = 42,
    buffer_size: int = 100,
    revision: str | None = None,
) -> list[LibriSpeechSample]:
    """Stream dev-clean and select a seeded, buffer-shuffled subset without audio decoding."""
    if num_samples < 1 or buffer_size < 1:
        raise ValueError("num_samples and buffer_size must be positive")
    dataset = load_dataset(
        "openslr/librispeech_asr",
        "clean",
        split="validation",
        streaming=True,
        revision=revision,
    ).cast_column("audio", Audio(decode=False))
    samples = list(
        dataset.shuffle(seed=seed, buffer_size=buffer_size).take(num_samples)
    )
    if len(samples) != num_samples:
        raise ValueError(
            f"Requested {num_samples} recordings, but found {len(samples)}"
        )
    return samples


def evaluate(
    samples: Iterable[LibriSpeechSample],
    asr: "WhisperASR",
    *,
    num_beams: int = 5,
    max_new_tokens: int = 200,
) -> list[RecordingResult]:
    """Score each recording separately. Time feature extraction, generation, and decoding."""
    return _evaluate(
        samples,
        lambda _encoded, waveform, rate: asr.transcribe(
            waveform, rate, num_beams=num_beams, max_new_tokens=max_new_tokens
        ),
        normalize=asr.tokenizer.normalize,
    )


def evaluate_encoded(
    samples: Iterable[LibriSpeechSample],
    transcribe: Callable[[bytes], str],
    *,
    normalize: Callable[[str], str],
) -> list[RecordingResult]:
    """Score an encoded-audio backend with the same normalizer as the baseline."""
    return _evaluate(
        samples,
        lambda encoded, _waveform, _rate: transcribe(encoded),
        normalize=normalize,
    )


def _evaluate(
    samples: Iterable[LibriSpeechSample],
    transcribe: Callable[[bytes, NDArray, int], str],
    *,
    normalize: Callable[[str], str],
) -> list[RecordingResult]:
    results: list[RecordingResult] = []
    for sample in samples:
        audio_bytes = sample["audio"]["bytes"]
        if audio_bytes is None:
            raise ValueError(f"Recording {sample['id']} is missing encoded audio bytes")
        waveform, sample_rate = decode_audio(audio_bytes)

        start = perf_counter()
        prediction = transcribe(audio_bytes, waveform, sample_rate)
        inference_time = perf_counter() - start
        errors, words = word_error_counts(
            sample["text"], prediction, normalize=normalize
        )
        results.append(
            {
                "id": sample["id"],
                "speaker_id": sample["speaker_id"],
                "reference": sample["text"],
                "prediction": prediction,
                "edit_distance": errors,
                "reference_words": words,
                "duration": len(waveform) / sample_rate,
                "inference_time": inference_time,
            }
        )
    return results


def summarize_results(results: Iterable[RecordingResult]) -> dict[str, int | float]:
    """Report corpus WER and RTF as ratios of sums across recordings."""
    results = list(results)
    errors, words, wer = aggregate_word_errors(
        (result["edit_distance"], result["reference_words"]) for result in results
    )
    duration = sum(result["duration"] for result in results)
    inference_time = sum(result["inference_time"] for result in results)
    return {
        "wer": wer,
        "total_errors": errors,
        "total_words": words,
        "audio_duration": duration,
        "inference_time": inference_time,
        "rtf": real_time_factor(inference_time, duration),
    }


def compare_paired(
    baseline: Iterable[RecordingResult], candidate: Iterable[RecordingResult]
) -> PairedComparison:
    """Match recordings by ID and report candidate-minus-baseline edit differences."""
    baseline = list(baseline)
    candidate = list(candidate)
    baseline_by_id = {result["id"]: result for result in baseline}
    candidate_by_id = {result["id"]: result for result in candidate}
    if len(baseline_by_id) != len(baseline) or len(candidate_by_id) != len(candidate):
        raise ValueError("Paired comparisons require unique recording IDs in each run")
    if not baseline_by_id or baseline_by_id.keys() != candidate_by_id.keys():
        raise ValueError(
            "Paired comparisons require the same nonempty set of recording IDs"
        )

    deltas = {}
    for recording_id, before in baseline_by_id.items():
        after = candidate_by_id[recording_id]
        for field in ("speaker_id", "reference", "reference_words", "duration"):
            if before[field] != after[field]:
                raise ValueError(f"Recording {recording_id} has mismatched {field}")
        deltas[recording_id] = after["edit_distance"] - before["edit_distance"]
    return {
        "improved": sum(delta < 0 for delta in deltas.values()),
        "unchanged": sum(delta == 0 for delta in deltas.values()),
        "worsened": sum(delta > 0 for delta in deltas.values()),
        "error_deltas": deltas,
    }
