import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from speech_selection import training_data as td


class Tokenizer:
    eos_token_id = 9
    prefix_tokens = (7, 8)

    def set_prefix_tokens(self, *, predict_timestamps):
        assert predict_timestamps is False

    def __call__(self, text, *, add_special_tokens):
        assert text == "hello, world!"
        assert add_special_tokens
        return SimpleNamespace(input_ids=[7, 8, 1, 9])


def row(sample_id):
    return {
        "sample_id": sample_id,
        "speaker_id": 1,
        "chapter_id": 2,
        "duration_seconds": 1.0,
        "transcript": "Hello, WORLD!",
        "audio_reference": {"shard": "speech", "row_group": 0, "row_in_group": 0},
    }


def write_manifest(path, rows):
    path.write_text("".join(json.dumps(value) + "\n" for value in rows))


def test_cache_mmaps_union_aligns_labels_and_invalidates(tmp_path, monkeypatch):
    first, second = tmp_path / "E1.jsonl", tmp_path / "E3.jsonl"
    write_manifest(first, [row("b"), row("a")])
    write_manifest(second, [row("a"), row("c")])
    audio = Mock(
        side_effect=lambda rows, _: (
            (item["sample_id"], np.full(16000, ord(item["sample_id"])), 16000)
            for item in rows
        )
    )
    monkeypatch.setattr(td, "iter_candidate_audio", audio)
    monkeypatch.setattr(
        td,
        "whisper_log_mel",
        lambda wave, _: np.full(td.FEATURE_SHAPE, wave[0], dtype=np.float32),
    )
    kwargs = {
        "tokenizer_revision": "checkpoint-v1",
        "decoder_start_token_id": 7,
        "max_target_positions": 4,
    }
    inputs = ({"E1": first, "E3": second}, tmp_path, tmp_path / "cache", Tokenizer())
    arms, meta = td.prepare_training_cache(*inputs, **kwargs)
    assert arms["E1"].features is arms["E3"].features
    assert isinstance(arms["E1"].features, np.memmap)
    assert len(arms["E1"].features) == 3
    assert arms["E1"][0]["sample_id"] == "b"
    assert arms["E1"][0]["input_features"][0, 0].item() == ord("b")
    assert arms["E3"][0]["labels"].tolist() == [8, 1, 9]
    assert td.prepare_training_cache(*inputs, **kwargs)[1] == meta
    audio.assert_called_once()

    write_manifest(first, [row("a"), row("b")])
    _, reordered = td.prepare_training_cache(*inputs, **kwargs)
    assert reordered["fingerprint"] != meta["fingerprint"]
    assert reordered["manifest_sha256"]["E1"] != meta["manifest_sha256"]["E1"]
    kwargs["tokenizer_revision"] = "checkpoint-v2"
    _, revised = td.prepare_training_cache(*inputs, **kwargs)
    assert revised["fingerprint"] != reordered["fingerprint"]
    assert audio.call_count == 3

    feature_path = tmp_path / "cache" / revised["fingerprint"] / "features.npy"
    np.save(feature_path, np.zeros(2, dtype=np.float32))
    with pytest.raises(ValueError, match="feature dimensions"):
        td.prepare_training_cache(*inputs, **kwargs)


def test_manifest_conflicts_and_invalid_duration(tmp_path):
    first, second = tmp_path / "E1.jsonl", tmp_path / "E2.jsonl"
    write_manifest(first, [row("a")])
    kwargs = {
        "tokenizer_revision": "test",
        "decoder_start_token_id": 7,
        "max_target_positions": 4,
    }
    for overrides, message in [
        ({"transcript": "other"}, "Conflicting"),
        ({"duration_seconds": 31}, "Invalid training duration"),
    ]:
        write_manifest(second, [{**row("a"), **overrides}])
        with pytest.raises(ValueError, match=message):
            td.prepare_training_cache(
                {"E1": first, "E2": second},
                tmp_path,
                tmp_path / "cache",
                Tokenizer(),
                **kwargs,
            )


def test_label_start_eos_and_length_validation():
    assert td.tokenize_transcript(
        "Hello, WORLD!", Tokenizer(), decoder_start_token_id=7, max_length=3
    ) == [8, 1, 9]
    with pytest.raises(ValueError, match="decoder start"):
        td.tokenize_transcript(
            "Hello, WORLD!", Tokenizer(), decoder_start_token_id=6, max_length=4
        )
    with pytest.raises(ValueError, match="label length"):
        td.tokenize_transcript(
            "Hello, WORLD!", Tokenizer(), decoder_start_token_id=7, max_length=2
        )


def test_collator_only_masks_padding_and_seeded_loader_keeps_final_batch():
    features = np.zeros((3, *td.FEATURE_SHAPE), dtype=np.float32)
    features[:, 0, 0] = [1, 2, 3]
    dataset = td.WhisperTrainingDataset(
        features, ["a", "b", "c"], [0, 1, 2], [[8, 9], [8, 1, 9], [9]]
    )
    batch = td.collate_training_batch([dataset[0], dataset[1]])
    assert batch["labels"].tolist() == [[8, 9, -100], [8, 1, 9]]
    assert list(batch["input_features"].shape) == [2, *td.FEATURE_SHAPE]
    first = list(td.make_training_loader(dataset, 2, 42))
    second = list(td.make_training_loader(dataset, 2, 42))
    assert [len(batch["labels"]) for batch in first] == [2, 1]
    assert all(
        torch.equal(a["labels"], b["labels"])
        for a, b in zip(first, second, strict=True)
    )
