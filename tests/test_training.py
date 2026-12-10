import random
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from transformers import get_linear_schedule_with_warmup

from speech_selection.training import Trainer, TrainingConfig, seed_training, train_step

CPU = torch.device("cpu")


class ToyModel(torch.nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.layer = torch.nn.Linear(4, 5)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, *, input_features, labels):
        logits = self.layer(self.dropout(input_features)).expand(
            -1, labels.shape[1], -1
        )
        return SimpleNamespace(
            loss=F.cross_entropy(logits.flatten(0, 1), labels.flatten())
        )


def toy_dataset():
    return [
        {
            "input_features": torch.full((1, 4), i / 5),
            "labels": torch.tensor([i % 5] * (1 + i % 3)),
        }
        for i in range(5)
    ]


def test_token_weighted_gradient_matches_combined_batch():
    seed_training(42)
    model = ToyModel()
    other = deepcopy(model)
    batches = [
        {
            "input_features": torch.ones(2, 1, 4),
            "labels": torch.tensor([[0, -100, -100], [1, 2, 3]]),
        },
        {
            "input_features": torch.zeros(1, 1, 4),
            "labels": torch.tensor([[4, -100, -100]]),
        },
    ]
    combined = {key: torch.cat([batch[key] for batch in batches]) for key in batches[0]}
    result = []
    for current, parts in [(model, batches), (other, [combined])]:
        optimizer = torch.optim.AdamW(current.parameters(), lr=1e-2)
        schedule = get_linear_schedule_with_warmup(optimizer, 0, 2)
        result.append(
            train_step(
                current, parts, optimizer, schedule, device=CPU, max_grad_norm=0.2
            )
        )
    for param, expected in zip(model.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(param, expected)
    assert result[0]["target_tokens"] == 5
    assert result[0]["sample_presentations"] == 3
    assert result[0]["clipped"]
    assert result[0]["loss"] == pytest.approx(result[1]["loss"])
    assert result[0]["grad_norm_before_clipping"] == pytest.approx(
        result[1]["grad_norm_before_clipping"]
    )


def test_schedule_and_incomplete_batches_use_fixed_update_budget():
    flags = TrainingConfig(
        optimizer_steps=4, warmup_steps=1, micro_batch_size=2, learning_rate=0.3
    )
    trainer = Trainer(ToyModel(), toy_dataset(), flags, seed=43, device=CPU)
    history = list(trainer.train())
    assert [row["step"] for row in history] == [1, 2, 3, 4]
    assert [row["sample_presentations"] for row in history] == [4, 3, 3, 4]
    assert [row["learning_rate"] for row in history] == pytest.approx(
        [0, 0.3, 0.2, 0.1]
    )
    assert trainer.optimizer.param_groups[0]["lr"] == 0


def test_checkpoint_round_trip_resumes_optimizer_rng_and_data_order(tmp_path):
    config = TrainingConfig(optimizer_steps=5, warmup_steps=1, micro_batch_size=2)
    seed_training(9)
    original = Trainer(ToyModel(0.25), toy_dataset(), config, seed=42, device=CPU)
    stream = original.train()
    next(stream)
    next(stream)
    path = tmp_path / "latest.pt"
    original.save(path, fingerprint="dataset")
    probes = (random.random(), np.random.random(), torch.rand(3))
    continuous = list(stream)

    seed_training(88)
    resumed = Trainer(ToyModel(0.25), toy_dataset(), config, seed=42, device=CPU)
    with pytest.raises(ValueError, match="fingerprints"):
        resumed.restore(path, fingerprint="different")
    resumed.restore(path, fingerprint="dataset")
    assert (random.random(), np.random.random()) == probes[:2]
    torch.testing.assert_close(torch.rand(3), probes[2], atol=0, rtol=0)
    reconstructed = list(resumed.train())
    for actual, expected in zip(reconstructed, continuous, strict=True):
        for key in (
            "loss",
            "step",
            "learning_rate",
            "target_tokens",
            "sample_presentations",
            "grad_norm_before_clipping",
        ):
            assert actual[key] == expected[key]
    for actual, expected in zip(
        resumed.model.parameters(), original.model.parameters(), strict=True
    ):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert resumed.batches.state == original.batches.state


def test_scaled_nonfinite_gradients_skip_weights_and_scheduler():
    model = ToyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    schedule = get_linear_schedule_with_warmup(optimizer, 0, 3)
    scaler = torch.amp.GradScaler("cpu")
    scale = scaler.get_scale()
    before = [param.detach().clone() for param in model.parameters()]
    batch = {
        "input_features": torch.full((1, 1, 4), float("inf")),
        "labels": torch.tensor([[1]]),
    }
    metrics = train_step(
        model,
        [batch],
        optimizer,
        schedule,
        device=CPU,
        max_grad_norm=1.0,
        scaler=scaler,
    )
    assert not metrics["updated"]
    assert metrics["grad_norm_before_clipping"] is None
    assert scale > scaler.get_scale()
    assert schedule.last_epoch == 0
    assert all(
        torch.equal(param, expected)
        for param, expected in zip(model.parameters(), before, strict=True)
    )
