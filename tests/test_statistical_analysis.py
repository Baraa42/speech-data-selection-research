import csv
from hashlib import sha256

import numpy as np
import pytest
from test_heldout_campaign import result_payload

from speech_selection import statistical_analysis as analysis
from speech_selection.campaign import (
    DEFAULT_CONFIG,
    jobs,
    load_config,
    read_json,
    write_json,
)
from speech_selection.heldout_campaign import summarize_heldout, validate_heldout
from speech_selection.training_data import fingerprint


@pytest.fixture
def campaign(tmp_path):
    config = load_config(DEFAULT_CONFIG)
    metadata = {
        split: [
            {
                "id": f"{split}-{i}",
                "reference": "read this",
                "speaker_id": 10 * idx + i,
                "segments": i + 1,
                "duration": float(i + 1),
            }
            for i in range(2)
        ]
        for idx, split in enumerate(analysis.TEST_SPLITS)
    }
    models, results = {}, {}
    datasets = {
        split: {
            "fingerprint": f"cache-{split}",
            "n_recordings": 2,
            "n_segments": 3,
            "recordings_sha256": fingerprint({"recordings": rows}),
        }
        for split, rows in metadata.items()
    }
    for arm, seed in jobs(config):
        name = f"{arm}/seed-{seed}"
        models[name] = {
            "run_fingerprint": name,
            "checkpoint_step": 0 if arm == "E0" else 200,
        }
        errors = {"E0": 3, "E1": seed - 41, "E2": 1, "E3": 0}[arm]
        payload = result_payload(config, models[name], metadata, errors)
        if arm != "E0":
            # Other models have errors on this same recording with no truncation.
            split_result = payload["splits"]["test-other"]
            split_result["recordings"][1]["truncated_segments"] = 0
            for key in (
                "n_truncated_segments",
                "n_truncated_recordings",
                "segment_truncation_rate",
                "recording_truncation_rate",
            ):
                split_result[key] = 0
            split_result["recordings"].reverse()
        path = tmp_path / name / "heldout.json"
        path.parent.mkdir(parents=True)
        write_json(path, payload)
        results[name] = validate_heldout(
            path,
            models[name],
            config,
            datasets,
            {
                split: {row["id"]: row for row in rows}
                for split, rows in metadata.items()
            },
        )
    provenance = {
        "datasets": datasets,
        "models": models,
        "development": {"config_fingerprint": fingerprint(config)},
    }
    write_json(tmp_path / "heldout_provenance.json", provenance)
    write_json(
        tmp_path / "heldout_summary.json",
        summarize_heldout(config, provenance, results),
    )
    return config, tmp_path


def test_paired_stratified_bootstrap_uses_shared_draw_and_pooled_denominator():
    strata = [
        (np.array([2, 8]), np.array([-1.0, 3.5])),
        (np.array([10, 4, 6]), np.array([3.0, 1.0, -0.5])),
    ]
    n = 20
    rng = np.random.default_rng(42)
    a = rng.integers(0, 2, size=(n, 2))
    b = rng.integers(0, 3, size=(n, 3))
    expected = (strata[0][1][a].sum(axis=1) + strata[1][1][b].sum(axis=1)) / (
        strata[0][0][a].sum(axis=1) + strata[1][0][b].sum(axis=1)
    )
    observed, actual = analysis.paired_bootstrap(strata, replications=n)
    assert observed == 6 / 30
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="positive"):
        analysis.paired_bootstrap([(np.array([0]), np.array([0]))])


def test_publication_tables_average_seeds_exclude_common_union_and_are_reproducible(
    campaign,
):
    config, root = campaign
    source_files = list(root.rglob("*.json"))
    original = {path: path.read_bytes() for path in source_files}
    output = root / "publication"
    summary = analysis.run_analysis(config, root, output)
    tables = summary["tables"]
    assert summary["coverage"]["n_recording_results"] == 40
    assert summary["coverage"]["n_truncation_events"] == 1
    assert summary["coverage"]["n_unique_truncated_recordings"] == 1
    assert len(tables["bootstrap"]) == 18
    assert len(tables["bonferroni"]) == 3
    assert len(tables["leave_one_speaker_out"]) == 12
    assert tables["bonferroni"][0]["confidence_level_pct"] == pytest.approx(
        98.3333333333
    )
    combined = {
        row["comparison"]: row
        for row in tables["bootstrap"]
        if row["split"] == "combined"
    }
    assert combined["E1 - E2"]["improvement_pp"] == 12.5
    assert combined["E0 - E3"]["improvement_pp"] == 37.5
    assert tables["failure_matrix"][0]["E0/seed-42"] == 1
    assert tables["failure_matrix"][0]["E3/seed-44"] == 0
    for row in tables["truncation_sensitivity_by_run"]:
        if row["split"] == "combined":
            assert row["n_recordings_filtered"] == 3
            assert row["reference_words_filtered"] == 10
    e1_e2 = tables["leave_one_speaker_out_ranges"][0]
    assert e1_e2["min_pp"] == pytest.approx(100 / 14)
    assert e1_e2["max_pp"] == pytest.approx(20)
    assert summary == read_json(output / "statistical_summary.json")
    with (output / "bootstrap.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 18
    repeat = root / "repeat"
    analysis.run_analysis(config, root, repeat)
    assert {p.name: p.read_bytes() for p in output.iterdir()} == {
        p.name: p.read_bytes() for p in repeat.iterdir()
    }
    with pytest.raises(FileExistsError):
        analysis.run_analysis(config, root, output)
    assert original == {path: path.read_bytes() for path in source_files}


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        ("missing_run", "Incomplete"),
        ("wrong_config", "provenance"),
        ("file_hash", "hash differs"),
        ("metadata", "Recording metadata differs"),
        ("duplicate", "duplicate recording IDs"),
        ("reference_words", "reference word counts"),
    ],
)
def test_recording_coverage_rejects_mixed_or_modified_inputs(campaign, tamper, message):
    config, root = campaign
    summary_path = root / "heldout_summary.json"
    summary = read_json(summary_path)
    run = summary["runs"][-1]
    result_path = root / run["recording_results"]
    payload = read_json(result_path)
    report = payload["splits"]["test-clean"]
    if tamper == "wrong_config":
        config = {**config, "decoding": {**config["decoding"], "batch_size": 4}}
    elif tamper == "missing_run":
        summary["runs"].pop()
    else:
        if tamper == "metadata":
            report["recordings"][0]["reference"] = "different transcript"
        elif tamper == "duplicate":
            report["recordings"][1] = report["recordings"][0]
        elif tamper == "reference_words":
            report["recordings"][0]["reference_words"] += 1
            report["total_words"] += 1
            report["wer"] = report["substitution_rate"] = (
                report["total_errors"] / report["total_words"]
            )
        else:
            report["elapsed_seconds"] = 2.0
        write_json(result_path, payload)
        if tamper != "file_hash":
            run["result_sha256"] = sha256(result_path.read_bytes()).hexdigest()
    write_json(summary_path, summary)
    with pytest.raises(ValueError, match=message):
        analysis.load_recordings(root, config)


def test_no_truncation_yields_empty_matrix_and_zero_sensitivity(campaign):
    config, root = campaign
    recordings, _ = analysis.load_recordings(root, config)
    recordings["truncated_segments"] = 0
    tables = analysis.corpus_tables(recordings, jobs(config))
    assert tables["failure_matrix"] == []
    assert all(row["delta_pp"] == 0 for row in tables["truncation_sensitivity_by_run"])
