import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from speech_selection import heldout_campaign as held
from speech_selection.campaign import (
    DEFAULT_CONFIG,
    jobs,
    load_config,
    run_path,
    write_json,
)
from speech_selection.experiment import TEST_SPLITS
from speech_selection.training_data import fingerprint


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    cfg = load_config(DEFAULT_CONFIG)
    cfg.update(output_root=str(tmp_path), cache_dir=str(tmp_path / "cache"))
    provenance = {
        "config_fingerprint": fingerprint(cfg),
        "development": cfg["development"],
        "manifest_sha256": cfg["manifest_sha256"],
        "hardware": {"backend": "mps"},
        "versions": {"torch": "test"},
        "uv_lock_sha256": "lock",
    }
    models = {
        f"{arm}/seed-{seed}": {
            "run_fingerprint": f"{arm}/{seed}",
            "checkpoint_step": 0 if arm == "E0" else 200,
        }
        for arm, seed in jobs(cfg)
    }
    for arm, seed in jobs(cfg):
        run_path(tmp_path, arm, seed).mkdir(parents=True)
    metadata = {
        split: [
            {
                "id": f"{split}-{i}",
                "reference": "read this",
                "speaker_id": i,
                "segments": i + 1,
                "duration": float(i + 1),
            }
            for i in range(2)
        ]
        for split in TEST_SPLITS
    }
    monkeypatch.setattr(held, "validate_development", lambda *_: (provenance, models))
    monkeypatch.setattr(held, "collect_provenance", lambda _: provenance)
    cache = Mock(
        side_effect=lambda split, *_, **_opts: SimpleNamespace(
            recordings=metadata[split],
            fingerprint=f"cache-{split}",
        )
    )
    monkeypatch.setattr(held, "prepare_evaluation_cache", cache)
    return cfg, provenance, models, metadata, cache


def result_payload(cfg, model, metadata, errors=2):
    splits = {}
    for split in TEST_SPLITS:
        larger = split == "test-other"
        n = 6 if larger else 2
        e = errors + int(larger)
        splits[split] = {
            "recordings": [
                {
                    **row,
                    "prediction": "some words",
                    "edit_distance": e if i else 0,
                    "substitutions": e if i else 0,
                    "deletions": 0,
                    "insertions": 0,
                    "reference_words": n,
                    "truncated_segments": int(i == 1 and larger),
                }
                for i, row in enumerate(metadata[split])
            ],
            "total_errors": e,
            "total_words": 2 * n,
            "substitutions": e,
            "deletions": 0,
            "insertions": 0,
            "n_recordings": 2,
            "n_segments": 3,
            "n_truncated_recordings": int(larger),
            "n_truncated_segments": int(larger),
            "wer": e / (2 * n),
            "substitution_rate": e / (2 * n),
            "deletion_rate": 0,
            "insertion_rate": 0,
            "recording_truncation_rate": int(larger) / 2,
            "segment_truncation_rate": int(larger) / 3,
            "generation_seconds": 1.0,
            "elapsed_seconds": 1.1,
        }
    return {
        "fingerprint": model["run_fingerprint"],
        "device": cfg["device"],
        "decoding": cfg["decoding"],
        "datasets": {split: f"cache-{split}" for split in TEST_SPLITS},
        "splits": splits,
    }


def test_sequential_restart_freezes_provenance_and_aggregates_exact_counts(
    scenario, monkeypatch
):
    cfg, _, models, metadata, cache = scenario
    root = Path(cfg["output_root"])
    commands = []

    def launch(cmd, *, check):
        assert (
            check
            and "--test-only" in cmd
            and "--offline" in cmd
            and "--resume" not in cmd
        )
        assert cmd[cmd.index("--device") + 1] == "mps"
        assert cmd[cmd.index("--precision") + 1] == "fp32"
        assert cmd[cmd.index("--model-revision") + 1] == cfg["model_revision"]
        assert cmd[cmd.index("--eval-batch-size") + 1] == "8"
        assert cmd[cmd.index("--max-new-tokens") + 1] == "128"
        arm, seed = cmd[cmd.index("--arm") + 1], int(cmd[cmd.index("--seed") + 1])
        commands.append((arm, seed))
        if len(commands) == 2:
            raise subprocess.CalledProcessError(1, cmd)
        e = 2 if arm in {"E0", "E1"} else (seed - 41 if arm == "E2" else 1)
        payload = result_payload(cfg, models[f"{arm}/seed-{seed}"], metadata, errors=e)
        write_json(run_path(root, arm, seed) / "heldout.json", payload)

    monkeypatch.setattr(held.subprocess, "run", launch)

    with pytest.raises(RuntimeError, match="E1/seed-42"):
        held.run_heldout_campaign(cfg)
    e0_path = run_path(root, "E0", 42) / "heldout.json"
    baseline_bytes = e0_path.read_bytes()
    assert not (root / "heldout_summary.json").exists()
    assert held.read_json(root / "heldout_progress.json")["active"] == "E1/seed-42"

    changed = held.read_json(e0_path)
    changed["splits"]["test-clean"]["elapsed_seconds"] = 1.2
    write_json(e0_path, changed)
    with pytest.raises(RuntimeError, match="Previously verified result changed"):
        held.run_heldout_campaign(cfg)
    assert held.read_json(e0_path) == changed
    assert len(commands) == 2
    e0_path.unlink()
    with pytest.raises(RuntimeError, match="Previously verified result is missing"):
        held.run_heldout_campaign(cfg)
    assert not e0_path.exists()
    assert len(commands) == 2
    e0_path.write_bytes(baseline_bytes)

    held.run_heldout_campaign(cfg)
    assert commands == [("E0", 42), ("E1", 42), *jobs(cfg)[1:]]
    assert e0_path.read_bytes() == baseline_bytes
    assert [call.kwargs["offline"] for call in cache.call_args_list] == [
        False,
        False,
    ] + [True] * 6
    output = root / "heldout_summary.json"
    summary = held.read_json(output)
    assert summary["verified_runs"] == 10 and summary["complete"]
    assert summary["baseline"]["combined"]["wer"] == 5 / 16
    assert summary["baseline"]["combined"]["total_words"] == 16
    assert summary["baseline"]["combined"]["recording_truncation_rate"] == 1 / 4
    assert summary["baseline"]["combined"]["segment_truncation_rate"] == 1 / 6
    assert summary["arms"]["E2"]["combined"]["mean_wer"] == pytest.approx(5 / 16)
    assert summary["arms"]["E2"]["combined"]["sample_std_wer"] == pytest.approx(2 / 16)
    assert summary["pairwise"]["E3-E1"]["combined"]["mean_wer_difference_pp"] == -12.5
    assert summary["arms"]["E3"]["combined"][
        "relative_wer_improvement_percent"
    ] == pytest.approx(40)
    assert summary["total_evaluation_seconds"] == pytest.approx(22)
    serialized = output.read_bytes()
    held.run_heldout_campaign(cfg)
    assert len(commands) == 11 and output.read_bytes() == serialized

    original = held.read_json(e0_path)
    original["splits"]["test-other"]["recordings"][0]["speaker_id"] = 99
    write_json(e0_path, original)
    with pytest.raises(RuntimeError, match="Recording metadata differs"):
        held.run_heldout_campaign(cfg)
    assert output.read_bytes() == serialized
    assert held.read_json(e0_path) == original


def test_preflight_failure_and_unbound_existing_results_stop_before_heldout(
    scenario, monkeypatch
):
    cfg, provenance, _, _, cache = scenario
    monkeypatch.setattr(
        held,
        "collect_provenance",
        lambda _: {**provenance, "hardware": {"backend": "cpu"}},
    )
    with pytest.raises(ValueError, match="hardware"):
        held.run_heldout_campaign(cfg)
    cache.assert_not_called()
    monkeypatch.setattr(held, "collect_provenance", lambda _: provenance)
    old = run_path(Path(cfg["output_root"]), "E0", 42) / "heldout.json"
    old.write_text("{}")
    with pytest.raises(ValueError, match="lack campaign provenance"):
        held.run_heldout_campaign(cfg)
    assert old.read_text() == "{}"
    cache.assert_not_called()


def test_development_preflight_binds_and_validates_actual_step_200_checkpoint(
    tmp_path, monkeypatch
):
    cfg = load_config(DEFAULT_CONFIG)
    base = {
        "config_fingerprint": fingerprint(cfg),
        "development": cfg["development"],
        "manifest_sha256": cfg["manifest_sha256"],
    }
    write_json(tmp_path / "campaign_provenance.json", base)
    validate = Mock()
    monkeypatch.setattr(held, "validate_completion", validate)
    for arm, seed in jobs(cfg):
        run = run_path(tmp_path, arm, seed)
        run.mkdir(parents=True)
        write_json(run / "complete.json", {"fingerprint": "cfg"})
        if arm != "E0":
            torch.save(
                {
                    "fingerprint": "cfg",
                    "step": 200,
                    "model": {"weight": torch.zeros(1)},
                },
                run / "model_0200.pt",
            )
    _, models = held.validate_development(tmp_path, cfg)
    assert validate.call_count == 10
    assert models["E0/seed-42"]["checkpoint_step"] == 0
    assert len(models["E1/seed-42"]["checkpoint_sha256"]) == 64
    last = run_path(tmp_path, "E3", 44) / "model_0200.pt"
    torch.save(
        {"fingerprint": "cfg", "step": 150, "model": {"weight": torch.zeros(1)}}, last
    )
    with pytest.raises(ValueError, match="E3 seed 44"):
        held.validate_development(tmp_path, cfg)


@pytest.mark.parametrize(
    "damage",
    ["duplicate", "missing", "miscount", "fingerprint", "reference", "decoding"],
)
def test_validate_heldout_rejects_bad_artifacts(scenario, damage):
    cfg, _, models, metadata, _ = scenario
    model = models["E0/seed-42"]
    payload = result_payload(cfg, model, metadata)
    clean = payload["splits"]["test-clean"]
    if damage == "duplicate":
        clean["recordings"][1] = clean["recordings"][0]
    elif damage == "missing":
        clean["recordings"].pop()
    elif damage == "miscount":
        clean["total_errors"] += 1
    elif damage == "reference":
        clean["recordings"][0]["reference"] = "different transcript"
    elif damage == "decoding":
        payload["decoding"] = {**cfg["decoding"], "batch_size": 16}
    else:
        payload["datasets"]["test-clean"] = "different"
    result = Path(cfg["output_root"]) / "synthetic.json"
    write_json(result, payload)
    with pytest.raises(ValueError):
        held.validate_heldout(
            result,
            model,
            cfg,
            {s: {"fingerprint": f"cache-{s}"} for s in TEST_SPLITS},
            {s: held._index(rows) for s, rows in metadata.items()},
        )
