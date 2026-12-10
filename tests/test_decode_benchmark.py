from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from speech_selection import decode_benchmark as benchmark
from speech_selection import runtime
from speech_selection.evaluation import GreedyDecoding


def test_sampling_is_seeded_order_invariant_and_visits_speakers_first():
    rows = [{"speaker_id": i, "id": f"{i}-{j}"} for i in range(6) for j in range(4)]
    selected = benchmark.speaker_round_robin(rows, 9, 42)
    assert selected == benchmark.speaker_round_robin(rows[::-1], 9, 42)
    assert len({row["speaker_id"] for row in selected[:6]}) == 6
    assert len({row["id"] for row in selected}) == 9
    with pytest.raises(ValueError, match="too small"):
        benchmark.speaker_round_robin(rows, 25, 42)


def test_compare_separates_eos_padding_from_content_and_normalized_differences():
    recordings = [
        {"id": "x", "split": "dev-clean", "segments": 1, "reference": "a"},
        {"id": "y", "split": "dev-other", "segments": 2, "reference": "a b"},
    ]
    vocab = {1: "a", 2: "b", 3: "B", 4: "c"}
    tokenizer = SimpleNamespace(
        normalize=str.lower,
        batch_decode=lambda sequences, **_: [
            " ".join(vocab[token] for token in sequence) for sequence in sequences
        ],
    )
    report = benchmark.compare_predictions(
        tokenizer,
        recordings,
        [[1, 9, 9], [1, 9], [3, 9]],
        [[1], [1], [4]],
        eos=9,
        pad=9,
    )
    assert report["raw_mismatched_segments"] == 3
    assert report["eos_or_padding_only_segments"] == 2
    assert (
        report["content_mismatched_segments"]
        == report["normalized_mismatched_recordings"]
        == 1
    )
    assert report["scores"]["all"]["custom"]["wer"] == 0
    assert report["scores"]["all"]["standard"]["wer"] == 1 / 3
    assert report["content_mismatches"][0]["segment_index"] == 2


def test_benchmark_times_each_decoder_with_synchronization(monkeypatch):
    model = torch.nn.Linear(1, 1).train()
    model.generation_config = SimpleNamespace(eos_token_id=9, pad_token_id=9)
    calls = []
    monkeypatch.setattr(benchmark, "synchronize", lambda _: calls.append("sync"))
    monkeypatch.setattr(
        benchmark, "_generate_greedy", lambda *_: (torch.tensor([[1, 9]]), 9)
    )
    monkeypatch.setattr(
        benchmark,
        "_standard_greedy",
        lambda *_: (torch.tensor([[1]]), torch.tensor([[1, 9]])),
    )
    tokenizer = SimpleNamespace(
        normalize=str.lower, batch_decode=lambda sequences, **_: ["a"] * len(sequences)
    )
    report = benchmark.benchmark_decoders(
        model,
        tokenizer,
        [{"id": "a", "split": "dev-clean", "segments": 1, "reference": "a"}],
        np.zeros((1, 80, 3000), dtype=np.float32),
        np.ones((1, 3000), dtype=np.uint8),
        device=torch.device("cpu"),
        decoding=GreedyDecoding(),
        warmup_batches=1,
        repeats=2,
    )
    assert calls == ["sync"] * 10  # Two warmups and both boundaries for four passes.
    assert report["normalized_mismatched_recordings"] == 0
    assert report["underlying_token_mismatched_segments"] == 0
    assert len(report["timings"]["custom"]) == len(report["timings"]["standard"]) == 2
    assert model.training


def test_mps_memory_snapshots_never_report_peak(monkeypatch):
    sync = Mock()
    monkeypatch.setattr(torch.mps, "synchronize", sync)
    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: 100)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 200)
    device = torch.device("mps")
    runtime.synchronize(device)
    sync.assert_called_once()
    assert runtime.accelerator_memory(device) == {
        "mps_current_allocated_bytes": 100,
        "mps_driver_allocated_bytes": 200,
    }
