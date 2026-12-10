from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf
import torch

from speech_selection import evaluation
from speech_selection.metrics import word_error_breakdown, word_error_counts
from speech_selection.training_data import FEATURE_SHAPE


def cached_recordings():
    return evaluation.EvaluationCache(
        [
            {
                "id": "a",
                "reference": "red green gold",
                "speaker_id": 1,
                "duration": 1,
                "segments": 1,
            },
            {
                "id": "b",
                "reference": "blue yellow white black",
                "speaker_id": 2,
                "duration": 31,
                "segments": 2,
            },
        ],
        np.zeros((3, *FEATURE_SHAPE), dtype=np.float32),
        np.ones((3, FEATURE_SHAPE[1]), dtype=np.uint8),
        "test",
    )


def test_eval_aggregates_errors_restores_mode_and_detects_token_cap(monkeypatch):
    model = torch.nn.Linear(1, 1)
    model.train()
    generated = iter([torch.tensor([[1, 9], [2, 3]]), torch.tensor([[4, 9]])])

    def generate(_, features, masks, decoding):
        assert not model.training
        assert torch.is_inference_mode_enabled()
        assert masks.dtype == torch.long
        assert len(features) == len(masks)
        assert decoding.max_new_tokens == 2
        return next(generated), 9

    monkeypatch.setattr(evaluation, "_generate_greedy", generate)
    decoded = {1: " red pink", 2: " blue yellow", 4: " purple white extra"}
    tokenizer = SimpleNamespace(
        normalize=str.lower,
        batch_decode=lambda sequences, **_: [decoded[ids[0]] for ids in sequences],
    )
    result = evaluation.evaluate_model(
        model,
        tokenizer,
        cached_recordings(),
        device=torch.device("cpu"),
        decoding=evaluation.GreedyDecoding(batch_size=2, max_new_tokens=2),
    )
    assert model.training
    assert result["total_words"] == 7
    assert result["total_errors"] == 4
    assert result["wer"] == 4 / 7
    assert result["substitutions"] == 2
    assert result["deletions"] == 1
    assert result["insertions"] == 1
    assert result["n_truncated_recordings"] == result["n_truncated_segments"] == 1
    assert result["n_segments"] == 3
    assert result["recording_truncation_rate"] == 1 / 2
    assert result["segment_truncation_rate"] == 1 / 3
    assert [row["prediction"] for row in result["recordings"]] == [
        " red pink",
        "blue yellow purple white extra",
    ]


@pytest.mark.parametrize("initial", [True, False])
def test_evaluation_mode_restored_after_exception(monkeypatch, initial):
    model = torch.nn.Linear(1, 1).train(initial)
    monkeypatch.setattr(
        evaluation, "_generate_greedy", Mock(side_effect=RuntimeError("test error"))
    )
    with pytest.raises(RuntimeError, match="test error"):
        evaluation.evaluate_model(
            model, None, cached_recordings(), device=torch.device("cpu")
        )
    assert model.training == initial


def test_cache_streams_entire_split_and_reuses_masks(tmp_path, monkeypatch):
    monkeypatch.setitem(
        evaluation.LIBRISPEECH_EVALUATION_SPLITS, "test-other", ("other", "test", 2)
    )
    payloads = []
    for length in (161, 480001):
        data = BytesIO()
        sf.write(data, np.zeros(length), 16000, format="WAV")
        payloads.append(data.getvalue())
    rows = [
        {"id": str(i), "text": "a test", "speaker_id": 1, "audio": {"bytes": payload}}
        for i, payload in enumerate(payloads)
    ]
    dataset = Mock()
    dataset.cast_column.return_value = rows
    attempts = Mock(return_value=dataset)
    monkeypatch.setattr(evaluation, "load_dataset", attempts)
    with pytest.raises(FileNotFoundError):
        evaluation.prepare_evaluation_cache("test-other", tmp_path, offline=True)
    actual = evaluation.prepare_evaluation_cache("test-other", tmp_path)
    assert attempts.call_args.kwargs["streaming"]
    assert attempts.call_args.kwargs["split"] == "test"
    assert [row["segments"] for row in actual.recordings] == [1, 2]
    assert isinstance(actual.features, np.memmap)
    assert actual.features.shape == (3, *FEATURE_SHAPE)
    assert actual.attention_masks.sum(axis=1).tolist() == [2, 3000, 1]
    assert (
        evaluation.prepare_evaluation_cache(
            "test-other", tmp_path, offline=True
        ).fingerprint
        == actual.fingerprint
    )
    attempts.assert_called_once()


@pytest.mark.parametrize(
    ("reference", "prediction", "expected"),
    [
        ("red green", "red blue", (1, 0, 0, 2)),
        ("red green", "red", (0, 1, 0, 2)),
        ("", "word", (0, 0, 1, 0)),
        ("chapter sixteen", "Chapter 16.", (0, 0, 0, 2)),
        ("a b", "b a", (2, 0, 0, 2)),
    ],
)
def test_word_error_breakdown_matches_existing_normalization_and_distance(
    reference, prediction, expected
):
    breakdown = word_error_breakdown(reference, prediction)
    assert breakdown == expected
    assert word_error_counts(reference, prediction) == (sum(expected[:3]), expected[3])


def test_generation_uses_explicit_prefix_and_one_cap(monkeypatch):
    gc = SimpleNamespace(
        decoder_start_token_id=7,
        no_timestamps_token_id=8,
        eos_token_id=9,
        is_multilingual=False,
        forced_decoder_ids=[[1, 8]],
        suppress_tokens=[1],
    )
    model = SimpleNamespace(generation_config=gc)
    features, masks = torch.zeros(1, 80, 3000), torch.ones(1, 3000, dtype=torch.long)

    def generate(
        _model, _features, *, generation_config, decoder_input_ids, attention_mask
    ):
        assert generation_config.forced_decoder_ids is None
        assert generation_config.suppress_tokens == [1]
        assert generation_config.max_new_tokens is None
        assert generation_config.max_length == 5
        assert generation_config.num_beams == 1
        assert not generation_config.do_sample
        assert attention_mask is masks
        assert decoder_input_ids.tolist() == [[7, 8]]
        return torch.tensor([[7, 8, 2, 9]])

    monkeypatch.setattr(evaluation.GenerationMixin, "generate", generate)
    ids, eos = evaluation._generate_greedy(
        model, features, masks, evaluation.GreedyDecoding(max_new_tokens=3)
    )
    assert ids.tolist() == [[2, 9]]
    assert eos == 9
    assert gc.forced_decoder_ids == [[1, 8]]
