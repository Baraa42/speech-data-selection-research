"""Evaluate and summarize the completed controlled campaign on held-out speech."""

import fcntl
import json
import subprocess
from argparse import ArgumentParser
from hashlib import file_digest, sha256
from itertools import combinations
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import torch

from speech_selection.campaign import (
    DEFAULT_CONFIG,
    collect_provenance,
    experiment_command,
    jobs,
    load_config,
    read_json,
    run_path,
    validate_completion,
    write_json,
)
from speech_selection.campaign_analysis import EDITS, split_metrics
from speech_selection.evaluation import prepare_evaluation_cache
from speech_selection.experiment import TEST_SPLITS
from speech_selection.training_data import fingerprint

SCOPES = (*TEST_SPLITS, "combined")
IDENTITY_FIELDS = ("speaker_id", "reference", "duration", "segments")


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def validate_development(root: Path, config: dict) -> tuple[dict, dict]:
    """Verify every development run and bind the actual final model files."""
    if config["primary_checkpoint"] != 200:
        raise ValueError("Held-out evaluation requires the frozen step-200 checkpoint")
    provenance = read_json(root / "campaign_provenance.json")
    expected = {
        "config_fingerprint": fingerprint(config),
        "development": config["development"],
        "manifest_sha256": config["manifest_sha256"],
    }
    if any(provenance.get(key) != value for key, value in expected.items()):
        raise ValueError("Frozen configuration differs from development provenance")

    models = {}
    for arm, seed in jobs(config):
        path = run_path(root, arm, seed)
        try:
            validate_completion(path, config, provenance, arm, seed)
            complete = read_json(path / "complete.json")
            model = {"run_fingerprint": complete["fingerprint"], "checkpoint_step": 0}
            if arm != "E0":
                checkpoint = path / "model_0200.pt"
                state = torch.load(
                    checkpoint, map_location="cpu", mmap=True, weights_only=True
                )
                if (
                    state.get("fingerprint") != complete["fingerprint"]
                    or state.get("step") != 200
                    or not state.get("model")
                ):
                    raise ValueError("Invalid final model checkpoint metadata")
                model.update(
                    checkpoint_step=200,
                    checkpoint_sha256=_digest(checkpoint),
                )
            models[f"{arm}/seed-{seed}"] = model
        except Exception as error:
            raise ValueError(
                f"Development preflight failed for {arm} seed {seed}: {error}"
            ) from error
    return provenance, models


def _index(rows: list[dict]) -> dict[str, dict]:
    result = {row["id"]: row for row in rows}
    if not result or len(result) != len(rows) or any(not item for item in result):
        raise ValueError("Empty or duplicate recording IDs")
    return result


def _validate_recordings(report: dict, expected: dict[str, dict], split: str) -> None:
    try:
        actual = _index(report["recordings"])
        if actual.keys() != expected.keys():
            raise ValueError("Recording IDs do not match the cached split")
        counts = dict.fromkeys(
            (
                *EDITS,
                "total_errors",
                "total_words",
                "n_segments",
                "n_truncated_segments",
                "n_truncated_recordings",
            ),
            0,
        )
        for sample_id, row in actual.items():
            if any(row[key] != expected[sample_id][key] for key in IDENTITY_FIELDS):
                raise ValueError(f"Recording metadata differs for {sample_id}")
            if not isinstance(row["prediction"], str):
                raise TypeError(f"Missing prediction for {sample_id}")
            integers = (
                *EDITS,
                "edit_distance",
                "reference_words",
                "truncated_segments",
            )
            if any(type(row[key]) is not int or row[key] < 0 for key in integers):
                raise ValueError(f"Invalid edit or truncation counts for {sample_id}")
            if row["edit_distance"] != sum(row[key] for key in EDITS):
                raise ValueError(f"Edit counts do not sum for {sample_id}")
            if row["truncated_segments"] > row["segments"]:
                raise ValueError(f"Invalid truncated segment count for {sample_id}")
            for key in EDITS:
                counts[key] += row[key]
            counts["total_errors"] += row["edit_distance"]
            counts["total_words"] += row["reference_words"]
            counts["n_segments"] += row["segments"]
            counts["n_truncated_segments"] += row["truncated_segments"]
            counts["n_truncated_recordings"] += int(row["truncated_segments"] > 0)

        counts["n_recordings"] = len(actual)
        if any(report.get(key) != value for key, value in counts.items()):
            raise ValueError("Corpus totals differ from the recording-level counts")
        if not 0 <= report["generation_seconds"] <= report[
            "elapsed_seconds"
        ] or not isfinite(report["elapsed_seconds"]):
            raise ValueError("Invalid evaluation timing")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid coverage or metrics for {split}: {error}") from error


def validate_heldout(
    path: Path,
    model: dict,
    config: dict,
    datasets: dict,
    indexes: dict,
) -> dict:
    """Check one result against frozen decoding, verified models and exact coverage."""
    payload = path.read_bytes()
    report = json.loads(payload)
    expected = {
        "fingerprint": model["run_fingerprint"],
        "device": config["device"],
        "decoding": config["decoding"],
        "datasets": {split: datasets[split]["fingerprint"] for split in TEST_SPLITS},
    }
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Held-out provenance differs at {path}")
    if set(report["splits"]) != set(TEST_SPLITS):
        raise ValueError(f"Held-out split coverage differs at {path}")
    for split in TEST_SPLITS:
        _validate_recordings(report["splits"][split], indexes[split], split)
    metrics = split_metrics(report["splits"], TEST_SPLITS)
    for split in TEST_SPLITS:
        for key in (
            "wer",
            "substitution_rate",
            "deletion_rate",
            "insertion_rate",
            "recording_truncation_rate",
            "segment_truncation_rate",
        ):
            if not isclose(
                report["splits"][split][key], metrics[split][key], abs_tol=1e-12
            ):
                raise ValueError(f"Held-out {split} {key} disagrees with exact counts")
    return {
        "metrics": metrics,
        "result_sha256": sha256(payload).hexdigest(),
        "reference_word_counts_sha256": fingerprint(
            {
                split: {
                    row["id"]: row["reference_words"]
                    for row in report["splits"][split]["recordings"]
                }
                for split in TEST_SPLITS
            }
        ),
    }


def _improvement(wer: float, baseline: float) -> float | None:
    return 100 * (baseline - wer) / baseline if baseline else None


def summarize_heldout(config: dict, provenance: dict, results: dict[str, dict]) -> dict:
    """Aggregate all verified jobs, pairing training-arm differences by seed."""
    expected = {f"{arm}/seed-{seed}" for arm, seed in jobs(config)}
    if results.keys() != expected:
        raise ValueError(
            "Cannot write final held-out summary with missing or extra runs"
        )
    baseline_run = results[f"E0/seed-{config['selection_seed']}"]
    baseline = baseline_run["metrics"]
    runs = []
    for arm, seed in jobs(config):
        key = f"{arm}/seed-{seed}"
        run = results[key]
        if (
            run["reference_word_counts_sha256"]
            != baseline_run["reference_word_counts_sha256"]
        ):
            raise ValueError(
                f"Recording-level reference word counts differ from E0 for {key}"
            )
        metrics = {
            scope: {
                **values,
                "relative_wer_improvement_percent": _improvement(
                    values["wer"], baseline[scope]["wer"]
                ),
            }
            for scope, values in run["metrics"].items()
        }
        runs.append(
            {
                "arm": arm,
                "seed": seed,
                "metrics": metrics,
                "recording_results": f"{key}/heldout.json",
                "result_sha256": run["result_sha256"],
                **provenance["models"][key],
            }
        )

    arms = {}
    seeds = config["training_seeds"]
    for arm in config["training_arms"]:
        arms[arm] = {}
        for scope in SCOPES:
            values = [
                results[f"{arm}/seed-{seed}"]["metrics"][scope]["wer"] for seed in seeds
            ]
            arms[arm][scope] = {
                "mean_wer": mean(values),
                "sample_std_wer": stdev(values),
                "n_seeds": len(values),
                "relative_wer_improvement_percent": _improvement(
                    mean(values), baseline[scope]["wer"]
                ),
            }

    pairs = {}
    for first, second in combinations(config["training_arms"], 2):
        pairs[f"{second}-{first}"] = {}
        for scope in SCOPES:
            differences = {
                str(seed): 100
                * (
                    results[f"{second}/seed-{seed}"]["metrics"][scope]["wer"]
                    - results[f"{first}/seed-{seed}"]["metrics"][scope]["wer"]
                )
                for seed in seeds
            }
            pairs[f"{second}-{first}"][scope] = {
                "per_seed_wer_difference_pp": differences,
                "mean_wer_difference_pp": mean(differences.values()),
                "sample_std_difference_pp": stdev(differences.values()),
            }

    return {
        "complete": True,
        "expected_runs": len(expected),
        "verified_runs": len(runs),
        "primary_checkpoint": config["primary_checkpoint"],
        "reference_word_counts_sha256": baseline_run["reference_word_counts_sha256"],
        "datasets": provenance["datasets"],
        "provenance_sha256": fingerprint(provenance),
        "baseline": baseline,
        "runs": runs,
        "arms": arms,
        "pairwise": pairs,
        "total_evaluation_seconds": sum(
            run["metrics"]["combined"]["elapsed_seconds"] for run in runs
        ),
    }


def run_heldout_campaign(config: dict, *, offline: bool = False) -> None:
    root = Path(config["output_root"])
    if not root.is_dir():
        raise FileNotFoundError(f"No completed development campaign at {root}")
    all_jobs = jobs(config)
    with (root / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        development, models = validate_development(root, config)
        runtime = collect_provenance(config)
        for key in ("versions", "hardware", "uv_lock_sha256"):
            if runtime[key] != development[key]:
                raise ValueError(f"Held-out runtime differs from development in {key}")
        spec = {
            "development": development,
            "evaluation_runtime": runtime,
            "models": models,
        }
        provenance_path = root / "heldout_provenance.json"
        summary_path = root / "heldout_summary.json"
        saved = read_json(provenance_path) if provenance_path.exists() else None
        if saved is not None:
            if any(saved.get(key) != value for key, value in spec.items()):
                raise ValueError(
                    "Held-out provenance changed; existing results were preserved"
                )
        elif summary_path.exists() or any(
            (run_path(root, arm, seed) / "heldout.json").exists()
            for arm, seed in all_jobs
        ):
            raise ValueError(
                "Existing held-out results lack campaign provenance; they were preserved"
            )

        progress_path = root / "heldout_progress.json"
        previous = read_json(progress_path) if progress_path.exists() else {}
        verified_digests = previous.get("verified_result_sha256", {})
        start = perf_counter()
        results: dict[str, dict] = {}

        def progress(
            status: str, active: str | None = None, error: str | None = None
        ) -> None:
            elapsed = previous.get("elapsed_seconds", 0) + perf_counter() - start
            write_json(
                progress_path,
                {
                    "status": status,
                    "active": active,
                    "error": error,
                    "completed": list(results),
                    "verified_result_sha256": verified_digests,
                    "total": len(all_jobs),
                    "elapsed_seconds": elapsed,
                },
            )
            print(
                f"{status}: {len(results)}/{len(all_jobs)} verified, {elapsed:.1f}s"
                + (f" ({active})" if active else ""),
                flush=True,
            )

        active = "prepare shared held-out caches"
        try:
            progress("preparing", active)
            indexes, datasets = {}, {}
            for split in TEST_SPLITS:
                cache = prepare_evaluation_cache(
                    split,
                    Path(config["cache_dir"]) / "evaluation_features",
                    offline=offline or saved is not None,
                )
                indexes[split] = _index(cache.recordings)
                datasets[split] = {
                    "fingerprint": cache.fingerprint,
                    "recordings_sha256": fingerprint({"recordings": cache.recordings}),
                    "n_recordings": len(cache.recordings),
                    "n_segments": sum(row["segments"] for row in cache.recordings),
                }
                del cache
            provenance = {**spec, "datasets": datasets}
            if saved is None:
                write_json(provenance_path, provenance)
            elif saved != provenance:
                raise ValueError(
                    "Cached held-out split fingerprints or recording indexes differ"
                )

            for arm, seed in all_jobs:
                active = f"{arm}/seed-{seed}"
                path = run_path(root, arm, seed) / "heldout.json"
                existing = path.exists()
                if not existing:
                    if active in verified_digests or summary_path.exists():
                        raise ValueError(
                            "Previously verified result is missing; existing artifacts were preserved"
                        )
                    progress("evaluating", active)
                    command = experiment_command(config, arm, seed, resume=False)
                    subprocess.run([*command, "--test-only"], check=True)
                result = validate_heldout(
                    path, models[active], config, datasets, indexes
                )
                digest = result["result_sha256"]
                if active in verified_digests and digest != verified_digests[active]:
                    raise ValueError(
                        "Previously verified result changed; it was preserved"
                    )
                verified_digests[active] = digest
                results[active] = result
                progress(
                    "skipped validated result" if existing else "evaluation complete",
                    active,
                )

            active = "summarize held-out results"
            summary = summarize_heldout(config, provenance, results)
            if summary_path.exists():
                if read_json(summary_path) != summary:
                    raise ValueError(
                        "Existing held-out summary differs; it was preserved"
                    )
            else:
                write_json(summary_path, summary)
        except (Exception, KeyboardInterrupt) as error:
            progress("failed", active, str(error))
            raise RuntimeError(
                f"Held-out campaign stopped at {active}: {error}"
            ) from error
        progress("complete")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require existing held-out feature caches",
    )
    args = parser.parse_args()
    run_heldout_campaign(load_config(args.config), offline=args.offline)


if __name__ == "__main__":
    main()
