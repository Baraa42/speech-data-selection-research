"""Run and compare short-form LibriSpeech validation experiments."""

import json
from collections.abc import Callable, Iterable, Iterator
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import torch
from datasets import Audio, load_dataset
from numpy.typing import NDArray
from transformers.generation import GenerationMixin

from speech_selection.audio import (
    CHUNK_SAMPLES,
    HOP_LENGTH,
    SAMPLE_RATE,
    decode_audio,
    whisper_log_mel,
)
from speech_selection.candidates import DATASET_ID, REVISION
from speech_selection.metrics import (
    aggregate_word_errors,
    real_time_factor,
    word_error_breakdown,
    word_error_counts,
)
from speech_selection.runtime import synchronize
from speech_selection.training_data import FEATURE_CONFIG, FEATURE_SHAPE, fingerprint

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


LIBRISPEECH_EVALUATION_SPLITS = {
    "dev-clean": ("clean", "validation", 2703),
    "dev-other": ("other", "validation", 2864),
    "test-clean": ("clean", "test", 2620),
    "test-other": ("other", "test", 2939),
}


@dataclass(frozen=True)
class EvaluationCache:
    recordings: list[dict]
    features: np.ndarray
    attention_masks: np.ndarray
    fingerprint: str


def iter_evaluation_features(
    waveform: np.ndarray,
    sample_rate: int,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Extract complete consecutive chunks and their Whisper attention masks."""
    if sample_rate != SAMPLE_RATE or waveform.ndim != 1 or not waveform.size:
        raise ValueError(f"Expected nonempty mono {SAMPLE_RATE} Hz evaluation audio")
    for start in range(0, len(waveform), CHUNK_SAMPLES):
        chunk = waveform[start : start + CHUNK_SAMPLES]
        features = whisper_log_mel(chunk, sample_rate)
        if features.shape != FEATURE_SHAPE or not np.isfinite(features).all():
            raise ValueError("Invalid evaluation features")
        mask = np.zeros(FEATURE_SHAPE[1], dtype=np.uint8)
        mask[: (len(chunk) + HOP_LENGTH - 1) // HOP_LENGTH] = 1
        yield features, mask


def join_segment_predictions(pieces: list[str]) -> str:
    if len(pieces) == 1:
        return pieces[0]
    return " ".join(piece.strip() for piece in pieces if piece.strip())


def prepare_evaluation_cache(
    split: str,
    cache_dir: Path,
    *,
    offline: bool = False,
) -> EvaluationCache:
    """Stream a complete pinned split once and memory-map its features and masks."""
    if split not in LIBRISPEECH_EVALUATION_SPLITS:
        raise ValueError(f"Unknown LibriSpeech evaluation split {split}")
    config, source_split, expected_count = LIBRISPEECH_EVALUATION_SPLITS[split]
    spec = {
        "dataset": DATASET_ID,
        "revision": REVISION,
        "split": split,
        "expected_count": expected_count,
        "features": FEATURE_CONFIG,
        "long_recordings": "consecutive_30_second_chunks",
        "attention_mask": "ceil_audio_samples_divided_by_hop",
    }
    key = fingerprint(spec)
    path = cache_dir / f"{split}-{key}"
    if not path.exists():
        if offline:
            raise FileNotFoundError(f"No prepared feature cache for {split}")
        samples = load_dataset(
            DATASET_ID, config, split=source_split, revision=REVISION, streaming=True
        ).cast_column("audio", Audio(decode=False))
        cache_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache_dir) as temporary:
            staging = Path(temporary)
            recordings = []
            seen = set()
            with (
                (staging / "features.bin").open("wb") as mel,
                (staging / "masks.bin").open("wb") as masks,
            ):
                for sample in samples:
                    sample_id = sample["id"]
                    if not sample_id or sample_id in seen:
                        raise ValueError(
                            f"Invalid or duplicate evaluation ID {sample_id}"
                        )
                    seen.add(sample_id)
                    payload = sample["audio"]["bytes"]
                    if not payload:
                        raise ValueError(f"Missing evaluation audio for {sample_id}")
                    waveform, rate = decode_audio(payload)
                    count = 0
                    try:
                        for features, mask in iter_evaluation_features(waveform, rate):
                            features.astype(np.float32, copy=False).tofile(mel)
                            mask.tofile(masks)
                            count += 1
                    except ValueError as error:
                        raise ValueError(
                            f"Invalid evaluation audio for {sample_id}: {error}"
                        ) from error
                    recordings.append(
                        {
                            "id": sample_id,
                            "speaker_id": sample["speaker_id"],
                            "reference": sample["text"],
                            "duration": len(waveform) / rate,
                            "segments": count,
                        }
                    )
            if len(recordings) != expected_count:
                raise ValueError(
                    f"Incomplete {split}: expected {expected_count}, got {len(recordings)}"
                )
            (staging / "index.json").write_text(
                json.dumps({"spec": spec, "recordings": recordings}), encoding="utf-8"
            )
            try:
                staging.rename(path)
            except OSError:
                if not path.is_dir():
                    raise

    metadata = json.loads((path / "index.json").read_bytes())
    recordings = metadata["recordings"]
    if (
        metadata["spec"] != spec
        or len(recordings) != expected_count
        or len({row["id"] for row in recordings}) != expected_count
        or any(
            type(row["segments"]) is not int or row["segments"] < 1
            for row in recordings
        )
    ):
        raise ValueError(f"Evaluation cache metadata mismatch at {path}")
    segments = sum(row["segments"] for row in recordings)
    mel_path, mask_path = path / "features.bin", path / "masks.bin"
    if (
        mel_path.stat().st_size != segments * FEATURE_SHAPE[0] * FEATURE_SHAPE[1] * 4
        or mask_path.stat().st_size != segments * FEATURE_SHAPE[1]
    ):
        raise ValueError(f"Evaluation cache size mismatch at {path}")
    return EvaluationCache(
        recordings,
        np.memmap(
            mel_path, mode="r", dtype=np.float32, shape=(segments, *FEATURE_SHAPE)
        ),
        np.memmap(
            mask_path, mode="r", dtype=np.uint8, shape=(segments, FEATURE_SHAPE[1])
        ),
        key,
    )


@dataclass(frozen=True)
class GreedyDecoding:
    batch_size: int = 8
    max_new_tokens: int = 128

    def __post_init__(self) -> None:
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("Evaluation batch size must be a positive integer")
        if type(self.max_new_tokens) is not int or not 1 <= self.max_new_tokens <= 446:
            raise ValueError("Expected 1–446 new tokens for Whisper Tiny.en")


def _generate_greedy(
    model,
    features: torch.Tensor,
    masks: torch.Tensor,
    decoding: GreedyDecoding,
) -> tuple[torch.Tensor, int]:
    # The Tiny.en short-form prefix is exactly SOT + no-timestamps. Use the
    # standard Transformers generator with that prefix explicitly to avoid the
    # deprecated forced-token and duplicate suppression arguments in the wrapper.
    config = deepcopy(model.generation_config)
    prefix = [config.decoder_start_token_id, config.no_timestamps_token_id]
    if getattr(config, "is_multilingual", False) or any(
        token is None for token in prefix
    ):
        raise ValueError("This greedy decoder expects the Whisper Tiny.en prefix")
    config.forced_decoder_ids = None
    config.max_new_tokens = None
    config.max_length = len(prefix) + decoding.max_new_tokens
    config.num_beams = 1
    config.do_sample = False
    config.use_cache = True
    config.return_dict_in_generate = False
    config.return_timestamps = False
    prompt = torch.tensor(prefix, dtype=torch.long, device=features.device).expand(
        len(features), -1
    )
    ids = GenerationMixin.generate(
        model,
        features,
        generation_config=config,
        decoder_input_ids=prompt,
        attention_mask=masks,
    )
    return ids[:, len(prefix) :].cpu(), config.eos_token_id


@torch.inference_mode()
def evaluate_model(
    model,
    tokenizer,
    cache: EvaluationCache,
    *,
    device: torch.device,
    decoding: GreedyDecoding = GreedyDecoding(),
) -> dict:
    """Greedily decode, report truncation and score full recordings with corpus WER."""
    was_training = model.training
    model.eval()
    try:
        synchronize(device)
        start_time = perf_counter()
        predictions = []
        truncated = []
        for start in range(0, len(cache.features), decoding.batch_size):
            end = start + decoding.batch_size
            features = torch.from_numpy(cache.features[start:end].copy()).to(device)
            masks = torch.from_numpy(cache.attention_masks[start:end].copy()).to(
                device, dtype=torch.long
            )
            ids, eos = _generate_greedy(model, features, masks, decoding)
            if len(ids) != len(features):
                raise ValueError(
                    "Generation output count differs from the evaluation batch"
                )
            sequences = ids.tolist()
            for sequence in sequences:
                stopped = eos in sequence
                truncated.append(
                    not stopped and len(sequence) >= decoding.max_new_tokens
                )
                if stopped:
                    del sequence[sequence.index(eos) :]
            predictions.extend(
                tokenizer.batch_decode(
                    sequences,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
            )
        synchronize(device)
        generation_seconds = perf_counter() - start_time
        results = []
        offset = 0
        for row in cache.recordings:
            end = offset + row["segments"]
            prediction = join_segment_predictions(predictions[offset:end])
            s, d, i, n = word_error_breakdown(
                row["reference"], prediction, normalize=tokenizer.normalize
            )
            results.append(
                {
                    **row,
                    "prediction": prediction,
                    "edit_distance": s + d + i,
                    "reference_words": n,
                    "substitutions": s,
                    "deletions": d,
                    "insertions": i,
                    "truncated_segments": sum(truncated[offset:end]),
                }
            )
            offset = end
        if offset != len(predictions):
            raise ValueError(
                "Evaluation segment coverage differs from the recording index"
            )
        errors, words, wer = aggregate_word_errors(
            (row["edit_distance"], row["reference_words"]) for row in results
        )
        breakdown = {
            key: sum(row[key] for row in results)
            for key in ("substitutions", "deletions", "insertions")
        }
        truncated_recordings = sum(row["truncated_segments"] > 0 for row in results)
        return {
            "wer": wer,
            "total_errors": errors,
            "total_words": words,
            "n_recordings": len(results),
            **breakdown,
            "substitution_rate": breakdown["substitutions"] / words,
            "deletion_rate": breakdown["deletions"] / words,
            "insertion_rate": breakdown["insertions"] / words,
            "n_truncated_recordings": truncated_recordings,
            "n_truncated_segments": sum(truncated),
            "n_segments": len(truncated),
            "recording_truncation_rate": truncated_recordings / len(results),
            "segment_truncation_rate": sum(truncated) / len(truncated),
            "generation_seconds": generation_seconds,
            "elapsed_seconds": perf_counter() - start_time,
            "recordings": results,
        }
    finally:
        model.train(was_training)
