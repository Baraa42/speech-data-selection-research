"""Summarize completed development artifacts from the frozen campaign."""

import json
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean, stdev

from speech_selection.campaign import (
    DEFAULT_CONFIG,
    checkpoints,
    jobs,
    load_config,
    read_json,
    run_path,
    validate_completion,
    write_json,
)
from speech_selection.experiment import DEV_SPLITS
from speech_selection.training_data import fingerprint

SCOPES = (*DEV_SPLITS, "combined")
EDITS = ("substitutions", "deletions", "insertions")
COUNTS = (
    "total_errors",
    "total_words",
    *EDITS,
    "n_recordings",
    "n_segments",
    "n_truncated_recordings",
    "n_truncated_segments",
)


def _rates(counts: dict[str, int]) -> dict:
    words = counts["total_words"]
    recordings, segments = counts["n_recordings"], counts["n_segments"]
    if (
        min(words, recordings, segments) <= 0
        or counts["total_errors"] != sum(counts[key] for key in EDITS)
        or not 0 <= counts["n_truncated_recordings"] <= recordings
        or not 0 <= counts["n_truncated_segments"] <= segments
    ):
        raise ValueError("Inconsistent evaluation counts")
    return {
        **counts,
        "wer": counts["total_errors"] / words,
        "substitution_rate": counts["substitutions"] / words,
        "deletion_rate": counts["deletions"] / words,
        "insertion_rate": counts["insertions"] / words,
        "recording_truncation_rate": counts["n_truncated_recordings"] / recordings,
        "segment_truncation_rate": counts["n_truncated_segments"] / segments,
    }


def development_metrics(report: dict) -> dict:
    """Compute rates from integer counts, including pooled counts across splits."""
    return split_metrics(report, DEV_SPLITS)


def split_metrics(report: dict, splits: tuple[str, ...]) -> dict:
    """Pool integer counts across the requested splits before computing rates."""
    if set(report) != set(splits):
        raise ValueError(f"Expected exactly the splits {', '.join(splits)}")
    out = {}
    for split in splits:
        row = report[split]
        counts = {key: row[key] for key in COUNTS}
        if any(type(value) is not int or value < 0 for value in counts.values()):
            raise ValueError(f"Invalid integer counts for {split}")
        out[split] = {
            **_rates(counts),
            "elapsed_seconds": row["elapsed_seconds"],
            "generation_seconds": row["generation_seconds"],
        }
    out["combined"] = {
        **_rates({key: sum(out[split][key] for split in splits) for key in COUNTS}),
        **{
            key: sum(out[split][key] for split in splits)
            for key in ("elapsed_seconds", "generation_seconds")
        },
    }
    return out


def _relative_to_baseline(current: dict, baseline: dict) -> None:
    for scope in SCOPES:
        result, reference = current[scope], baseline[scope]
        if any(
            result[key] != reference[key]
            for key in ("total_words", "n_recordings", "n_segments")
        ):
            raise ValueError(f"{scope} coverage differs from E0")
        result["relative_wer_change_percent"] = (
            100 * (result["wer"] / reference["wer"] - 1) if reference["wer"] else None
        )


def training_metrics(path: Path, totals: dict) -> dict:
    logs = [json.loads(line) for line in path.read_bytes().splitlines()]
    updates = [row for row in logs if row["updated"]]
    if (
        [row["attempt"] for row in logs] != list(range(1, totals["attempt"] + 1))
        or [row["step"] for row in updates] != list(range(1, totals["step"] + 1))
        or not updates
    ):
        raise ValueError(
            "Training log is incomplete or inconsistent with completion metadata"
        )
    training_seconds = totals["training_seconds"]
    samples = sum(row["sample_presentations"] for row in logs)
    tokens = sum(row["target_tokens"] for row in logs)
    clipped = sum(row["clipped"] for row in updates)
    if (samples, tokens, clipped) != (
        totals["samples"],
        totals["tokens"],
        totals["clipped_updates"],
    ):
        raise ValueError("Training log totals differ from completion metadata")
    snapshot_keys = (
        "process_peak_rss_bytes",
        "mps_current_allocated_bytes",
        "mps_driver_allocated_bytes",
        "cuda_peak_allocated_bytes",
    )
    return {
        "attempts": len(logs),
        "training_seconds": training_seconds,
        "sample_presentations": samples,
        "target_tokens": tokens,
        "examples_per_second": samples / training_seconds,
        "tokens_per_second": tokens / training_seconds,
        "clipped_updates": clipped,
        "clipping_frequency": clipped / len(updates),
        "memory_maximum_logged": {
            key: max(row[key] for row in logs if key in row)
            for key in snapshot_keys
            if any(key in row for row in logs)
        },
        "trajectory": [
            {
                key: row[key]
                for key in (
                    "step",
                    "attempt",
                    "updated",
                    "loss",
                    "grad_norm_before_clipping",
                    "clipped",
                    "learning_rate",
                    "target_tokens",
                    "sample_presentations",
                )
            }
            for row in logs
        ],
    }


def analyze_campaign(config: dict) -> dict:
    root = Path(config["output_root"])
    provenance_path = root / "campaign_provenance.json"
    provenance = read_json(provenance_path) if provenance_path.exists() else None
    if provenance and any(
        provenance[key] != expected
        for key, expected in {
            "config_fingerprint": fingerprint(config),
            "development": config["development"],
            "manifest_sha256": config["manifest_sha256"],
        }.items()
    ):
        raise ValueError("Analysis configuration differs from campaign provenance")

    result = {
        "primary_checkpoint": config["primary_checkpoint"],
        "expected_runs": len(jobs(config)),
        "baseline": None,
        "runs": [],
        "arms": {},
        "incomplete": [],
    }
    for arm, seed in jobs(config):
        path = run_path(root, arm, seed)
        try:
            if not (path / "complete.json").is_file() or provenance is None:
                raise FileNotFoundError(
                    "Missing completion metadata or campaign provenance"
                )
            validate_completion(path, config, provenance, arm, seed)
            if arm == "E0":
                result["baseline"] = development_metrics(
                    read_json(path / "development.json")
                )
                continue
            trajectory = {
                step: development_metrics(read_json(path / f"dev_{step:04d}.json"))
                for step in checkpoints(config)
            }
            if result["baseline"] is not None:
                for validation in trajectory.values():
                    _relative_to_baseline(validation, result["baseline"])
            training = training_metrics(
                path / "training.jsonl", read_json(path / "complete.json")["totals"]
            )
            validation_seconds = sum(
                item["combined"]["elapsed_seconds"] for item in trajectory.values()
            )
            result["runs"].append(
                {
                    "arm": arm,
                    "seed": seed,
                    "primary": trajectory[config["primary_checkpoint"]],
                    "development_trajectory": trajectory,
                    "training": training,
                    "validation_seconds": validation_seconds,
                    "accounted_seconds": training["training_seconds"]
                    + validation_seconds,
                }
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            result["incomplete"].append(
                {"arm": arm, "seed": seed, "reason": str(error)}
            )

    for arm in config["training_arms"]:
        runs = [run for run in result["runs"] if run["arm"] == arm]
        if len(runs) != len(config["training_seeds"]):
            continue
        result["arms"][arm] = {}
        for scope in SCOPES:
            wer = [run["primary"][scope]["wer"] for run in runs]
            baseline = result["baseline"][scope]["wer"] if result["baseline"] else None
            result["arms"][arm][scope] = {
                "n_seeds": len(wer),
                "mean_wer": mean(wer),
                "sample_std_wer": stdev(wer),
                "relative_wer_change_percent": 100 * (mean(wer) / baseline - 1)
                if baseline
                else None,
            }
    result["complete"] = not result["incomplete"]
    return result


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    output = Path(config["output_root"]) / "development_summary.json"
    report = analyze_campaign(config)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    print(f"Development summary written to {output}")
    if not report["complete"]:
        raise SystemExit(
            f"{len(report['incomplete'])} runs are missing, incomplete, or invalid"
        )


if __name__ == "__main__":
    main()
