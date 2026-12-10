import json
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from speech_selection import experiment


@pytest.mark.parametrize(
    "options",
    [
        ["--optimizer-steps", "20"],
        ["--micro-batch-size", "0"],
        ["--learning-rate", "nan"],
        ["--seed", "-1"],
        ["--eval-every", "0"],
        ["--weight-decay", "-1"],
        ["--device", "cpu", "--precision", "bf16"],
        ["--resume", "--test-only"],
        ["--model-revision", "main"],
        ["--max-new-tokens", "447"],
    ],
)
def test_invalid_cli_configuration(options):
    with pytest.raises(SystemExit) as error:
        experiment.parse_args(["--arm", "E1", *options])
    assert error.value.code == 2


def test_cli_defaults():
    args = experiment.parse_args(["--arm", "E3"])
    assert args.seed == args.selection_seed == 42
    assert args.eval_every == 50
    assert args.training.optimizer_steps == 200
    assert args.training.micro_batch_size * args.training.gradient_accumulation == 16
    assert args.decoding.max_new_tokens == 128


class ToyWhisper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(4, 3)

    def forward(self, *, input_features, labels):
        logits = self.layer(input_features).expand(-1, labels.shape[-1], -1)
        return SimpleNamespace(
            loss=F.cross_entropy(logits.flatten(0, 1), labels.flatten())
        )


def test_cli_separates_heldout_and_resumes_without_duplicate_logs(
    tmp_path, monkeypatch
):
    cached = []
    scored = []
    dataset = [{"input_features": torch.ones(1, 4), "labels": torch.tensor([1, 2])}]
    monkeypatch.setattr(experiment, "_load_model", lambda *_: (ToyWhisper(), None))
    monkeypatch.setattr(
        experiment,
        "_training_data",
        lambda *_: (
            dataset,
            {"manifest_sha256": {arm: arm for arm in experiment.TRAIN_ARMS}},
        ),
    )
    monkeypatch.setattr(experiment, "hardware_signature", lambda _: {"backend": "cpu"})

    def load(split, *_args, **_kw):
        cached.append(split)
        return SimpleNamespace(fingerprint=split)

    def score(_model, _tokenizer, caches, _device, decoding):
        scored.append(decoding)
        if len(scored) == 2:
            raise RuntimeError("interrupted evaluation")
        return {
            split: {"wer": 0.1, "recording_truncation_rate": 0.0} for split in caches
        }

    monkeypatch.setattr(experiment, "prepare_evaluation_cache", load)
    monkeypatch.setattr(experiment, "_evaluate_splits", score)
    opts = [
        "--arm",
        "E2",
        "--device",
        "cpu",
        "--output-root",
        str(tmp_path),
        "--optimizer-steps",
        "2",
        "--warmup-steps",
        "0",
        "--eval-every",
        "1",
    ]
    with pytest.raises(RuntimeError, match="interrupted"):
        experiment.main(opts)
    run = tmp_path / "E2" / "seed-42"
    assert (run / "model_0001.pt").exists()
    assert not (run / "complete.json").exists()
    assert set(cached) == {"dev-clean", "dev-other"}
    experiment.main([*opts, "--resume"])
    events = [
        json.loads(line) for line in (run / "training.jsonl").read_text().splitlines()
    ]
    assert [event["step"] for event in events] == [1, 2]
    assert (run / "model_0002.pt").exists() and (run / "latest.pt").exists()
    assert "optimizer" not in torch.load(run / "model_0002.pt", weights_only=True)
    with pytest.raises(FileExistsError):
        experiment.main(opts)
    with pytest.raises(ValueError, match="decoding differs"):
        experiment.main(
            [
                "--arm",
                "E0",
                "--device",
                "cpu",
                "--output-root",
                str(tmp_path),
                "--max-new-tokens",
                "64",
            ]
        )
    experiment.main([*opts, "--test-only"])
    assert set(cached[-2:]) == {"test-clean", "test-other"}
    assert scored[-1] == scored[0]
    assert (run / "heldout.json").exists()
    with pytest.raises(FileExistsError):
        experiment.main([*opts, "--test-only"])


@pytest.mark.parametrize(
    ("field", "different", "message"),
    [
        ("training", {"learning_rate": 3e-5}, "training"),
        ("precision", "fp16", "precision"),
        ("hardware", {"backend": "cuda", "accelerator": "different"}, "hardware"),
        (
            "training_data",
            {"manifest_sha256": {"E1": "1", "E2": "changed", "E3": "3"}},
            "manifest_sha256",
        ),
        ("development", {"dev-clean": "changed", "dev-other": "b"}, "development"),
    ],
)
def test_campaign_freezes_training_contract_and_allows_separate_roots(
    tmp_path, field, different, message
):
    first = {
        "arm": "E1",
        "seed": 42,
        "model_revision": "revision",
        "training": {"learning_rate": 1e-5},
        "precision": "bf16",
        "hardware": {"backend": "cuda", "accelerator": "same"},
        "selection_seed": 42,
        "development": {"dev-clean": "a", "dev-other": "b"},
        "eval_every": 50,
        "decoding": {"batch_size": 8, "max_new_tokens": 128},
        "augmentation": False,
        "versions": {"torch": "test"},
        "training_data": {"manifest_sha256": {"E1": "1", "E2": "2", "E3": "3"}},
    }
    experiment._bind_training_campaign(tmp_path, first)
    contract = (tmp_path / "training_campaign.json").read_bytes()
    next_arm = {**first, "arm": "E3", "seed": 44}
    experiment._bind_training_campaign(tmp_path, next_arm)
    with pytest.raises(ValueError, match=message):
        experiment._bind_training_campaign(tmp_path, {**next_arm, field: different})
    assert (tmp_path / "training_campaign.json").read_bytes() == contract
    exploration = tmp_path / "different-root"
    exploration.mkdir()
    experiment._bind_training_campaign(exploration, {**next_arm, field: different})
