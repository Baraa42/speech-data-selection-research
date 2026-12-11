import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from speech_selection import campaign
from speech_selection.campaign_analysis import analyze_campaign, development_metrics
from speech_selection.training_data import fingerprint


@pytest.fixture
def campaign_case(tmp_path):
    config = campaign.load_config(campaign.DEFAULT_CONFIG)
    config["output_root"] = str(tmp_path)
    config["training"] = {**config["training"], "optimizer_steps": 2, "warmup_steps": 0}
    config["eval_every"] = 1
    config["primary_checkpoint"] = 2
    provenance = {
        "config_fingerprint": fingerprint(config),
        "versions": {"torch": "test", "transformers": "test"},
        "hardware": {"backend": "mps"},
        "manifest_sha256": config["manifest_sha256"],
        "development": config["development"],
    }
    campaign.write_json(tmp_path / "campaign_provenance.json", provenance)
    return config, provenance


def _saved_config(config, provenance, arm, seed):
    saved = {
        **{
            key: config[key]
            for key in (
                "device",
                "precision",
                "selection_seed",
                "model",
                "model_revision",
                "eval_every",
                "decoding",
                "training",
                "augmentation",
                "development",
            )
        },
        "arm": arm,
        "seed": seed,
        "versions": provenance["versions"],
    }
    if arm != "E0":
        saved.update(
            hardware=provenance["hardware"],
            training_data={"manifest_sha256": config["manifest_sha256"]},
        )
    return saved


def _evaluation(clean_errors=1, other_errors=9):
    return {
        split: {
            "total_errors": errors,
            "total_words": words,
            "substitutions": errors,
            "deletions": 0,
            "insertions": 0,
            "n_recordings": recordings,
            "n_segments": recordings,
            "n_truncated_recordings": 1,
            "n_truncated_segments": 1,
            "elapsed_seconds": 2,
            "generation_seconds": 1,
            "wer": 0.99,  # Deliberately unusable rounded headline; raw counts are authoritative.
        }
        for split, errors, words, recordings in [
            ("dev-clean", clean_errors, 10, 2),
            ("dev-other", other_errors, 90, 8),
        ]
    }


def _complete(config, provenance, arm, seed):
    path = campaign.run_path(Path(config["output_root"]), arm, seed)
    path.mkdir(parents=True, exist_ok=True)
    saved = _saved_config(config, provenance, arm, seed)
    campaign.write_json(path / "config.json", saved)
    checkpoint = {"fingerprint": fingerprint(saved)}
    if arm == "E0":
        campaign.write_json(path / "development.json", _evaluation())
    else:
        for step in (1, 2):
            campaign.write_json(
                path / f"dev_{step:04d}.json",
                _evaluation(other_errors=seed - 35 + step),
            )
            (path / f"model_{step:04d}.pt").write_bytes(b"fixture")
        (path / "latest.pt").write_bytes(b"fixture")
        log = [
            {
                "attempt": step,
                "step": step,
                "updated": True,
                "loss": 0.5 / step,
                "grad_norm_before_clipping": 5.0,
                "clipped": step == 1,
                "learning_rate": 1e-6,
                "target_tokens": 4,
                "sample_presentations": 2,
                "mps_current_allocated_bytes": 10 * step,
            }
            for step in (1, 2)
        ]
        (path / "training.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in log)
        )
        checkpoint.update(
            final_checkpoint="model_0002.pt",
            totals={
                "step": 2,
                "attempt": 2,
                "clipped_updates": 1,
                "samples": 4,
                "tokens": 8,
                "training_seconds": 2.0,
            },
        )
    campaign.write_json(path / "complete.json", checkpoint)
    return path


def test_frozen_config_and_command():
    config = campaign.load_config(campaign.DEFAULT_CONFIG)
    assert campaign.checkpoints(config) == [50, 100, 150, 200]
    assert campaign.jobs(config) == [
        ("E0", 42),
        *((arm, seed) for arm in ("E1", "E2", "E3") for seed in (42, 43, 44)),
    ]
    command = campaign.experiment_command(config, "E2", 44, resume=True)
    assert command[command.index("--max-grad-norm") + 1] == "5.0"
    assert command[command.index("--learning-rate") + 1] == "1e-06"
    assert "--test-only" not in command
    assert "--offline" in command
    assert "--resume" in command


def test_completion_checks_configuration_cadence_fingerprint_and_artifacts(
    campaign_case,
):
    config, provenance = campaign_case
    path = _complete(config, provenance, "E1", 42)
    campaign.validate_completion(path, config, provenance, "E1", 42)
    saved = campaign.read_json(path / "config.json")
    campaign.write_json(path / "config.json", {**saved, "eval_every": 100})
    with pytest.raises(ValueError, match="eval_every"):
        campaign.validate_completion(path, config, provenance, "E1", 42)
    campaign.write_json(path / "config.json", saved)
    (path / "dev_0001.json").unlink()
    with pytest.raises(ValueError, match="completed artifact"):
        campaign.validate_completion(path, config, provenance, "E1", 42)


def test_sequential_campaign_skips_validated_e0_and_resumes_existing_training(
    campaign_case, monkeypatch
):
    config, provenance = campaign_case
    root = Path(config["output_root"])
    _complete(config, provenance, "E0", 42)
    interrupted = campaign.run_path(root, "E1", 42)
    interrupted.mkdir(parents=True)
    saved = _saved_config(config, provenance, "E1", 42)
    campaign.write_json(interrupted / "config.json", saved)
    torch.save(
        {
            "fingerprint": fingerprint(saved),
            "model": {},
            "optimizer": {},
            "scheduler": {},
            "scaler": None,
            "rng": {},
            "data_order": {"epoch": 0, "offset": 0},
            "totals": {"step": 0, "attempt": 0},
        },
        interrupted / "latest.pt",
    )
    calls = []
    monkeypatch.setattr(campaign, "collect_provenance", lambda _: provenance)

    def launch(command, *, check):
        assert check
        arm, seed = (
            command[command.index("--arm") + 1],
            int(command[command.index("--seed") + 1]),
        )
        calls.append((arm, seed, "--resume" in command))
        _complete(config, provenance, arm, seed)

    monkeypatch.setattr(campaign.subprocess, "run", launch)
    campaign.run_campaign(config)
    assert calls == [
        (arm, seed, (arm, seed) == ("E1", 42))
        for arm, seed in campaign.jobs(config)[1:]
    ]
    assert campaign.read_json(root / "campaign_progress.json")["status"] == "complete"
    campaign.run_campaign(config)
    assert len(calls) == 9


def test_campaign_stops_at_first_failure(campaign_case, monkeypatch):
    config, provenance = campaign_case
    monkeypatch.setattr(campaign, "collect_provenance", lambda _: provenance)
    launch = Mock(side_effect=subprocess.CalledProcessError(1, "experiment"))
    monkeypatch.setattr(campaign.subprocess, "run", launch)
    with pytest.raises(RuntimeError, match="E0 seed 42"):
        campaign.run_campaign(config)
    launch.assert_called_once()
    assert (
        campaign.read_json(Path(config["output_root"]) / "campaign_progress.json")[
            "active"
        ]
        == "E0 seed 42"
    )


def test_analysis_pools_counts_and_keeps_step_two_primary(campaign_case):
    config, provenance = campaign_case
    counts = development_metrics(_evaluation(clean_errors=2))
    assert counts["combined"]["total_errors"] == 11
    assert counts["combined"]["wer"] == 0.11
    assert counts["combined"]["recording_truncation_rate"] == 0.2
    for arm, seed in campaign.jobs(config):
        _complete(config, provenance, arm, seed)
    results = analyze_campaign(config)
    assert results["complete"]
    assert results["baseline"]["combined"]["wer"] == 0.1
    assert results["arms"]["E1"]["combined"]["mean_wer"] == pytest.approx(0.11)
    assert results["arms"]["E1"]["combined"]["sample_std_wer"] == pytest.approx(0.01)
    assert results["arms"]["E1"]["combined"][
        "relative_wer_change_percent"
    ] == pytest.approx(10)
    first = results["runs"][0]
    assert first["primary"]["combined"]["wer"] == 0.1
    assert first["development_trajectory"][1]["combined"]["wer"] == 0.09
    assert first["training"]["clipping_frequency"] == 0.5
    assert first["training"]["examples_per_second"] == 2
    assert (
        first["training"]["memory_maximum_logged"]["mps_current_allocated_bytes"] == 20
    )
    (
        campaign.run_path(Path(config["output_root"]), "E3", 44) / "complete.json"
    ).unlink()
    results = analyze_campaign(config)
    assert not results["complete"] and "E3" not in results["arms"]
    assert [(m["arm"], m["seed"]) for m in results["incomplete"]] == [("E3", 44)]
