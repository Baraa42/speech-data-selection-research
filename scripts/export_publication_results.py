"""Export a compact, deterministic publication bundle from a verified local campaign."""

import csv
import json
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

from speech_selection.campaign import DEFAULT_CONFIG, load_config, write_json
from speech_selection.candidates import DATASET_ID, REVISION
from speech_selection.report_figures import (
    DEV_SCOPES,
    PILOT_ROOT,
    SWEEP_ROOT,
    load_sources,
)
from speech_selection.training_data import fingerprint

AGGREGATE_TABLES = (
    "bonferroni",
    "bootstrap",
    "corpus_by_arm",
    "corpus_by_run",
    "leave_one_speaker_out_ranges",
    "speaker_improvements",
    "truncation_by_arm",
    "truncation_by_run",
    "truncation_sensitivity_by_arm",
    "truncation_sensitivity_by_run",
)


def _without(mapping: dict, *keys: str) -> dict:
    return {key: value for key, value in mapping.items() if key not in keys}


def _csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(config_path: Path, output: Path, sweep_root: Path, pilot_root: Path) -> None:
    """Publish aggregate statistics and source hashes without recording-level rows."""
    if output.exists():
        raise FileExistsError(f"Publication output already exists: {output}")
    config = load_config(config_path)
    data = load_sources(config, sweep_root, pilot_root)
    root = Path(config["output_root"])
    cache = Path(config["cache_dir"])
    source_paths = {
        "frozen_configuration": config_path,
        "candidate_report": cache / "candidate_report.json",
        "candidate_quality_report": cache / "candidate_quality_report.json",
        "selection_report": cache / "selection" / "selection_report.json",
        "campaign_provenance": root / "campaign_provenance.json",
        "development_summary": root / "development_summary.json",
        "heldout_provenance": root / "heldout_provenance.json",
        "heldout_summary": root / "heldout_summary.json",
        "statistical_summary": root
        / "statistical_analysis"
        / "statistical_summary.json",
    }
    payloads = {name: path.read_bytes() for name, path in source_paths.items()}
    source = {name: json.loads(payload) for name, payload in payloads.items()}
    candidate = source["candidate_report"]
    quality = source["candidate_quality_report"]
    selection = source["selection_report"]
    heldout = source["heldout_summary"]
    heldout_provenance = source["heldout_provenance"]
    stats = source["statistical_summary"]
    campaign = source["campaign_provenance"]
    input_hashes = {
        name: sha256(payload).hexdigest() for name, payload in payloads.items()
    }
    if (
        (candidate["dataset"], candidate["revision"]) != (DATASET_ID, REVISION)
        or candidate["manifest_sha256"] != quality["source_manifest_sha256"]
        or quality["quality_manifest_sha256"] != selection["source_manifest_sha256"]
        or not candidate["candidate_utterances"]
        == quality["recordings"]
        == selection["source_recordings"]
        or fingerprint(heldout_provenance) != heldout["provenance_sha256"]
        or heldout_provenance["development"] != campaign
        or stats["provenance"]["heldout_summary_sha256"]
        != input_hashes["heldout_summary"]
    ):
        raise ValueError("Publication inputs disagree with source provenance")

    development = source["development_summary"]
    for run in development["runs"]:
        run["training"].pop("trajectory")
    heldout["runs"] = [_without(run, "recording_results") for run in heldout["runs"]]
    aggregates = {name: stats["tables"][name] for name in AGGREGATE_TABLES}
    aggregates["leave_one_speaker_out_ranges"] = [
        _without(row, "min_excluded_speaker", "max_excluded_speaker")
        for row in aggregates["leave_one_speaker_out_ranges"]
    ]
    hyperparameters = {
        "baseline": data["dev_baseline"],
        "pilot": data["pilot"],
        "sweep": data["sweep"],
    }
    hyper_rows = [
        {
            "run": run["name"],
            "step": step,
            "split": scope,
            "learning_rate": run["lr"],
            "gradient_norm_cap": run["clip"],
            "end_of_run_last_20_mean_loss": run["last_loss"],
            "end_of_run_clipped_updates_pct": run["clipped_pct"],
            "total_errors": metrics[scope]["total_errors"],
            "total_words": metrics[scope]["total_words"],
            "wer": metrics[scope]["wer"],
        }
        for run in (data["pilot"], *data["sweep"])
        for step, metrics in run["metrics"].items()
        for scope in DEV_SCOPES
    ]
    dev_rows = [
        {
            "arm": "E0" if run is None else run["arm"],
            "seed": None if run is None else run["seed"],
            "step": int(step),
            "split": scope,
            **{
                key: metrics[scope][key]
                for key in ("total_errors", "total_words", "wer")
            },
        }
        for run in (None, *development["runs"])
        for step, metrics in (
            {"0": development["baseline"]}
            if run is None
            else run["development_trajectory"]
        ).items()
        for scope in DEV_SCOPES
    ]

    provenance = {
        "schema_version": 1,
        "original_input_sha256": input_hashes,
        "configuration_fingerprint": fingerprint(config),
        "model": {"id": config["model"], "revision": config["model_revision"]},
        "dataset": {
            "id": DATASET_ID,
            "revision": REVISION,
            "candidate": "clean/train.100",
            "development": {
                "dev-clean": "clean/validation",
                "dev-other": "other/validation",
            },
            "heldout": {"test-clean": "clean/test", "test-other": "other/test"},
        },
        "selection_seed": config["selection_seed"],
        "training_seeds": config["training_seeds"],
        "candidate_manifest_sha256": candidate["manifest_sha256"],
        "quality_manifest_sha256": quality["quality_manifest_sha256"],
        "selection_manifest_sha256": config["manifest_sha256"],
        "development_campaign": campaign,
        "heldout_campaign": heldout_provenance,
    }
    documents = {
        "provenance": provenance,
        "dataset_selection": {
            "candidate": _without(candidate, "speaker_durations"),
            "quality": _without(quality, "nonfinite_sample_ids"),
            "selection": _without(selection, "audio_reference_root", "source_manifest"),
        },
        "hyperparameter_summary": hyperparameters,
        "development_summary": development,
        "heldout_summary": heldout,
        "statistical_summary": {**stats, "tables": aggregates},
    }
    output.mkdir(parents=True, exist_ok=False)
    for key, document in documents.items():
        write_json(output / f"{key}.json", document)
    for key, rows in {
        **aggregates,
        "development_wer": dev_rows,
        "hyperparameter_wer": hyper_rows,
        "selection_subsets": [
            {"arm": arm, **row} for arm, row in selection["subsets"].items()
        ],
    }.items():
        _csv(output / f"{key}.csv", rows)
    checksums = [
        f"{sha256(path.read_bytes()).hexdigest()}  {path.name}"
        for path in sorted(output.iterdir())
    ]
    (output / "SHA256SUMS").write_text("\n".join(checksums) + "\n", encoding="utf-8")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--sweep-root", type=Path, default=SWEEP_ROOT)
    parser.add_argument("--pilot-root", type=Path, default=PILOT_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    export(args.config, args.output_dir, args.sweep_root, args.pilot_root)


if __name__ == "__main__":
    main()
