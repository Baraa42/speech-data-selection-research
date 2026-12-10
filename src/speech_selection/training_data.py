"""Shared on-disk Whisper features and deterministic training batches."""

import json
from collections.abc import Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from speech_selection.audio import (
    CHUNK_SAMPLES,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    whisper_log_mel,
)
from speech_selection.candidates import (
    CandidateRow,
    iter_candidate_audio,
    parse_candidate_manifest,
)

FEATURE_SHAPE = (N_MELS, CHUNK_SAMPLES // HOP_LENGTH)
FEATURE_CONFIG = {
    "version": 1,
    "sample_rate": SAMPLE_RATE,
    "chunk_samples": CHUNK_SAMPLES,
    "n_fft": N_FFT,
    "hop_length": HOP_LENGTH,
    "mel_bins": N_MELS,
    "waveform_normalization": False,
}


def fingerprint(metadata: dict) -> str:
    """Hash a JSON-compatible cache or experiment specification."""
    return sha256(
        json.dumps(metadata, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def tokenize_transcript(
    transcript: str, tokenizer: Any, *, decoder_start_token_id: int, max_length: int
) -> list[int]:
    """Lowercase a transcript and remove the decoder start while keeping EOS."""
    if not isinstance(transcript, str) or not transcript.strip():
        raise ValueError("Expected a nonempty training transcript")
    ids = list(tokenizer(transcript.lower(), add_special_tokens=True).input_ids)
    if not ids or ids[0] != decoder_start_token_id:
        raise ValueError(
            "Training labels must begin with the Whisper decoder start token"
        )
    labels = ids[1:]
    _validate_labels(labels, tokenizer.eos_token_id, max_length)
    return labels


def _validate_labels(labels: list[int], eos: int, max_length: int) -> None:
    if (
        not isinstance(labels, list)
        or not 1 <= len(labels) <= max_length
        or any(type(token) is not int or token < 0 for token in labels)
        or labels[-1] != eos
    ):
        raise ValueError("Invalid training label length, token ID, or missing EOS")


class WhisperTrainingDataset(Dataset):
    """Index a single arm into the union's read-only memory-mapped Mel features."""

    def __init__(
        self,
        features: np.ndarray,
        sample_ids: Sequence[str],
        positions: Sequence[int],
        labels: Sequence[list[int]],
    ) -> None:
        self.features = features
        self.sample_ids = tuple(sample_ids)
        self.positions = tuple(positions)
        self.labels = labels
        if (
            features.shape != (len(labels), *FEATURE_SHAPE)
            or features.dtype != np.float32
            or len(self.sample_ids) != len(self.positions)
            or any(not 0 <= index < len(labels) for index in self.positions)
        ):
            raise ValueError("Training metadata and feature dimensions differ")

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, index: int) -> dict:
        position = self.positions[index]
        return {
            "sample_id": self.sample_ids[index],
            "input_features": torch.from_numpy(self.features[position].copy()),
            "labels": torch.tensor(self.labels[position], dtype=torch.long),
        }


def collate_training_batch(batch: list[dict]) -> dict[str, torch.Tensor]:
    """Stack fixed-size features and mask only newly padded label positions."""
    return {
        "input_features": torch.stack([example["input_features"] for example in batch]),
        "labels": pad_sequence(
            [example["labels"] for example in batch],
            batch_first=True,
            padding_value=-100,
        ),
    }


def make_training_loader(dataset: Dataset, batch_size: int, seed: int) -> DataLoader:
    """Shuffle with a dedicated generator and retain the incomplete last batch."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=collate_training_batch,
    )


def prepare_training_cache(
    manifests: Mapping[str, Path],
    audio_root: Path,
    cache_dir: Path,
    tokenizer: Any,
    *,
    tokenizer_revision: str,
    decoder_start_token_id: int,
    max_target_positions: int,
) -> tuple[dict[str, WhisperTrainingDataset], dict]:
    """Validate manifests and cache each shared candidate once across the arms."""
    if not manifests or set(manifests) - {"E1", "E2", "E3"}:
        raise ValueError("Expected one or more E1/E2/E3 manifests")
    if not tokenizer_revision or max_target_positions < 1:
        raise ValueError("Expected a tokenizer revision and positive label limit")

    # The English-only checkpoint emits SOT, no-timestamps, text, then EOS.
    tokenizer.set_prefix_tokens(predict_timestamps=False)
    rows: dict[str, CandidateRow] = {}
    arm_ids = {}
    hashes = {}
    for arm, path in sorted(manifests.items()):
        content = path.read_bytes()
        hashes[arm] = sha256(content).hexdigest()
        arm_rows = parse_candidate_manifest(content)
        arm_ids[arm] = [row["sample_id"] for row in arm_rows]
        for row in arm_rows:
            sample_id = row["sample_id"]
            duration = row["duration_seconds"]
            if type(duration) not in (int, float) or not 1 <= duration <= 30:
                raise ValueError(f"Invalid training duration for {sample_id}")
            if sample_id in rows and any(
                rows[sample_id][field] != row[field]
                for field in ("audio_reference", "duration_seconds", "transcript")
            ):
                raise ValueError(f"Conflicting manifest metadata for {sample_id}")
            rows[sample_id] = row

    configuration = {
        "features": FEATURE_CONFIG,
        "tokenizer_revision": tokenizer_revision,
        "decoder_start_token_id": decoder_start_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "prefix_tokens": list(tokenizer.prefix_tokens),
        "max_target_positions": max_target_positions,
        "lowercase": True,
    }
    spec = {"manifest_sha256": hashes, "configuration": configuration}
    key = fingerprint(spec)
    sample_ids = sorted(rows)
    positions = {sample_id: index for index, sample_id in enumerate(sample_ids)}
    path = cache_dir / key
    expected = {**spec, "sample_ids": sample_ids, "arm_sample_ids": arm_ids}

    if not path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache_dir) as temporary:
            staging = Path(temporary)
            features = np.lib.format.open_memmap(
                staging / "features.npy",
                mode="w+",
                dtype=np.float32,
                shape=(len(rows), *FEATURE_SHAPE),
            )
            seen: set[str] = set()
            for sample_id, waveform, rate in iter_candidate_audio(
                rows.values(), audio_root
            ):
                if sample_id not in positions or sample_id in seen:
                    raise ValueError(
                        f"Unexpected or repeated training audio for {sample_id}"
                    )
                mel = whisper_log_mel(waveform, rate)
                if (
                    mel.shape != FEATURE_SHAPE
                    or mel.dtype != np.float32
                    or not np.isfinite(mel).all()
                ):
                    raise ValueError(f"Invalid Mel features for {sample_id}")
                features[positions[sample_id]] = mel
                seen.add(sample_id)
            if seen != positions.keys():
                raise ValueError("Incomplete training feature coverage")
            features.flush()
            del features
            labels = [
                tokenize_transcript(
                    rows[sample_id]["transcript"],
                    tokenizer,
                    decoder_start_token_id=decoder_start_token_id,
                    max_length=max_target_positions,
                )
                for sample_id in sample_ids
            ]
            (staging / "index.json").write_text(
                json.dumps({**expected, "labels": labels}), encoding="utf-8"
            )
            try:
                staging.rename(path)
            except OSError:
                # A concurrent builder may have published the same immutable cache.
                if not path.is_dir():
                    raise

    metadata = json.loads((path / "index.json").read_bytes())
    labels = metadata.pop("labels", [])
    if metadata != expected or len(labels) != len(rows):
        raise ValueError(f"Training cache metadata mismatch at {path}")
    for label in labels:
        _validate_labels(label, tokenizer.eos_token_id, max_target_positions)
    features = np.load(path / "features.npy", mmap_mode="r", allow_pickle=False)
    datasets = {
        arm: WhisperTrainingDataset(
            features, ids, [positions[sample_id] for sample_id in ids], labels
        )
        for arm, ids in arm_ids.items()
    }
    return datasets, {"fingerprint": key, **spec}
