"""Reproduce the held-out statistical analysis from saved campaign predictions."""

import csv
import json
from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from speech_selection.campaign import (
    DEFAULT_CONFIG,
    jobs,
    load_config,
    read_json,
    write_json,
)
from speech_selection.campaign_analysis import EDITS
from speech_selection.heldout_campaign import (
    IDENTITY_FIELDS,
    SCOPES,
    TEST_SPLITS,
    validate_heldout,
)
from speech_selection.training_data import fingerprint

ARMS = ("E0", "E1", "E2", "E3")
BOOTSTRAP_REPLICATIONS = 10_000
BOOTSTRAP_SEED = 42
ALPHA = 0.05
PRIMARY_PAIRS = tuple(combinations(ARMS[1:], 2))
RUN_FIELDS = ["arm", "seed"]
COUNT_FIELDS = [
    "reference_words",
    "edit_distance",
    *EDITS,
    "segments",
    "truncated_segments",
]


def load_recordings(root: Path, config: dict) -> tuple[pd.DataFrame, dict]:
    """Load verified campaign predictions without opening audio caches or checkpoints."""
    summary_bytes = (root / "heldout_summary.json").read_bytes()
    summary = json.loads(summary_bytes)
    provenance = read_json(root / "heldout_provenance.json")
    expected = jobs(config)
    runs = summary["runs"]
    by_job = {(run["arm"], run["seed"]): run for run in runs}
    datasets = provenance["datasets"]
    models = provenance["models"]
    if (
        summary["complete"] is not True
        or summary["expected_runs"] != len(expected)
        or summary["verified_runs"] != len(expected)
        or len(runs) != len(expected)
        or set(by_job) != set(expected)
        or set(models) != {f"{arm}/seed-{seed}" for arm, seed in expected}
        or summary["primary_checkpoint"] != config["primary_checkpoint"]
        or summary["provenance_sha256"] != fingerprint(provenance)
        or provenance["development"]["config_fingerprint"] != fingerprint(config)
        or set(datasets) != set(TEST_SPLITS)
        or summary["datasets"] != datasets
    ):
        raise ValueError("Incomplete held-out campaign or incompatible provenance")

    anchors, frames, result_hashes = {}, [], {}
    for arm, seed in expected:
        name = f"{arm}/seed-{seed}"
        run = by_job[arm, seed]
        model = models[name]
        relative_path = f"{name}/heldout.json"
        if (
            run["recording_results"] != relative_path
            or model["checkpoint_step"]
            != (0 if arm == "E0" else config["primary_checkpoint"])
            or any(run.get(key) != value for key, value in model.items())
        ):
            raise ValueError(f"Incompatible held-out model or path for {name}")

        path = root / relative_path
        payload = path.read_bytes()
        digest = sha256(payload).hexdigest()
        if digest != run["result_sha256"]:
            raise ValueError(f"Held-out result hash differs for {name}")
        report = json.loads(payload)
        if arm == "E0":
            for split in TEST_SPLITS:
                rows = report["splits"][split]["recordings"]
                identities = [
                    {key: row[key] for key in ("id", *IDENTITY_FIELDS)} for row in rows
                ]
                dataset = datasets[split]
                if (
                    len(rows) != dataset["n_recordings"]
                    or sum(row["segments"] for row in rows) != dataset["n_segments"]
                    or fingerprint({"recordings": identities})
                    != dataset["recordings_sha256"]
                ):
                    raise ValueError(
                        f"Recording coverage differs from dataset provenance for {split}"
                    )
                anchors[split] = {row["id"]: row for row in identities}

        validated = validate_heldout(path, model, config, datasets, anchors)
        if (
            validated["result_sha256"] != digest
            or validated["reference_word_counts_sha256"]
            != summary["reference_word_counts_sha256"]
        ):
            raise ValueError(
                f"Recording reference word counts or result hash differ for {name}"
            )
        result_hashes[name] = digest
        for split in TEST_SPLITS:
            frames.append(
                pd.DataFrame(report["splits"][split]["recordings"]).assign(
                    arm=arm, seed=seed, split=split
                )
            )

    return pd.concat(frames, ignore_index=True), {
        "config_fingerprint": fingerprint(config),
        "heldout_summary_sha256": sha256(summary_bytes).hexdigest(),
        "heldout_provenance_fingerprint": summary["provenance_sha256"],
        "reference_word_counts_fingerprint": summary["reference_word_counts_sha256"],
        "result_sha256": result_hashes,
        "datasets": datasets,
    }


def speaker_matrices(recordings: pd.DataFrame, run_keys: list[tuple[str, int]]) -> dict:
    """Align speaker rows and model columns, retaining exact per-seed error counts."""
    matrices = {}
    columns = pd.MultiIndex.from_tuples(run_keys, names=RUN_FIELDS)
    counts = recordings.groupby(["split", "speaker_id", *RUN_FIELDS])[
        COUNT_FIELDS
    ].sum()
    for split in TEST_SPLITS:
        group = counts.loc[split]
        words = group["reference_words"].unstack(RUN_FIELDS).reindex(columns=columns)
        errors = group["edit_distance"].unstack(RUN_FIELDS).reindex(columns=columns)
        if (
            words.empty
            or words.isna().any().any()
            or errors.isna().any().any()
            or not words.nunique(axis=1).eq(1).all()
            or not words.iloc[:, 0].gt(0).all()
        ):
            raise ValueError(
                f"Unaligned or nonpositive speaker reference counts for {split}"
            )
        matrices[split] = {
            "speaker_ids": words.index.to_numpy(),
            "reference_words": words.iloc[:, 0].to_numpy(dtype=np.int64),
            "errors_by_run": errors,
            "errors": {arm: errors[arm].mean(axis=1).to_numpy() for arm in ARMS},
        }
    if set(matrices[TEST_SPLITS[0]]["speaker_ids"]) & set(
        matrices[TEST_SPLITS[1]]["speaker_ids"]
    ):
        raise ValueError("Held-out splits share speaker IDs")
    return matrices


def paired_bootstrap(
    strata: list[tuple[np.ndarray, np.ndarray]],
    *,
    replications: int = BOOTSTRAP_REPLICATIONS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, np.ndarray]:
    """Return observed and resampled WER differences from (words, error deltas)."""
    if len(strata) == 0 or replications < 2:
        raise ValueError(
            "Bootstrap requires speaker strata and at least two replications"
        )
    rng = np.random.default_rng(seed)
    sampled_errors = np.zeros(replications)
    sampled_words = np.zeros(replications)
    total_error_delta, total_words = 0.0, 0
    for words, differences in strata:
        if (
            words.ndim != 1
            or words.shape != differences.shape
            or not words.size
            or not np.isfinite(words).all()
            or not np.isfinite(differences).all()
            or np.any(words <= 0)
        ):
            raise ValueError(
                "Bootstrap requires aligned finite counts and positive speaker word totals"
            )
        indices = rng.integers(0, words.size, size=(replications, words.size))
        sampled_errors += differences[indices].sum(axis=1)
        sampled_words += words[indices].sum(axis=1)
        total_error_delta += differences.sum()
        total_words += words.sum()
    return float(total_error_delta / total_words), sampled_errors / sampled_words


def _splits(scope: str) -> tuple[str, ...]:
    return TEST_SPLITS if scope == "combined" else (scope,)


def _interval(samples: np.ndarray, alpha: float) -> dict:
    lower, upper = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
    return {
        "confidence_level_pct": 100 * (1 - alpha),
        "ci_lower_pp": 100 * float(lower),
        "ci_upper_pp": 100 * float(upper),
        "excludes_zero": bool(lower > 0 or upper < 0),
    }


def comparison_tables(matrices: dict) -> dict:
    """Calculate paired intervals, speaker diagnostics, and combined LOSO results."""
    bootstrap, adjusted, speakers, leave_out, ranges = [], [], [], [], []
    for arm_a, arm_b in combinations(ARMS, 2):
        comparison = f"{arm_a} - {arm_b}"
        for scope in SCOPES:
            groups = [matrices[split] for split in _splits(scope)]
            strata = [
                (
                    group["reference_words"],
                    group["errors"][arm_a] - group["errors"][arm_b],
                )
                for group in groups
            ]
            observed, samples = paired_bootstrap(strata)
            identity = {"comparison": comparison, "split": scope}
            bootstrap.append(
                {
                    **identity,
                    "improvement_pp": 100 * observed,
                    "bootstrap_std_pp": 100 * float(samples.std(ddof=1)),
                    **_interval(samples, ALPHA),
                }
            )
            words = np.concatenate([group["reference_words"] for group in groups])
            rates = {
                arm: np.concatenate(
                    [
                        100 * group["errors"][arm] / group["reference_words"]
                        for group in groups
                    ]
                )
                for arm in {"E0", arm_a, arm_b}
            }
            delta = rates[arm_a] - rates[arm_b]
            unchanged = np.isclose(delta, 0, atol=1e-10)
            rho = (
                float(spearmanr(rates["E0"], delta).statistic)
                if np.ptp(rates["E0"]) > 0 and np.ptp(delta) > 0
                else None
            )
            speakers.append(
                {
                    **identity,
                    "improved": int(((delta > 0) & ~unchanged).sum()),
                    "unchanged": int(unchanged.sum()),
                    "worsened": int(((delta < 0) & ~unchanged).sum()),
                    "median_improvement_pp": float(np.median(delta)),
                    "mean_improvement_pp": float(delta.mean()),
                    "baseline_difficulty_spearman": rho,
                }
            )
            if scope == "combined" and (arm_a, arm_b) in PRIMARY_PAIRS:
                adjusted.append(
                    {**identity, **_interval(samples, ALPHA / len(PRIMARY_PAIRS))}
                )
                differences = np.concatenate([delta for _, delta in strata])
                values = 100 * (differences.sum() - differences) / (words.sum() - words)
                rows = [
                    {
                        "comparison": comparison,
                        "split": split,
                        "excluded_speaker": int(speaker),
                        "improvement_pp": float(value),
                    }
                    for (split, speaker), value in zip(
                        (
                            (s, speaker)
                            for s in TEST_SPLITS
                            for speaker in matrices[s]["speaker_ids"]
                        ),
                        values,
                        strict=True,
                    )
                ]
                leave_out.extend(rows)
                minimum = rows[int(values.argmin())]
                maximum = rows[int(values.argmax())]
                ranges.append(
                    {
                        **identity,
                        "min_pp": float(values.min()),
                        "max_pp": float(values.max()),
                        "mean_pp": float(values.mean()),
                        "min_excluded_speaker": minimum["excluded_speaker"],
                        "min_excluded_split": minimum["split"],
                        "max_excluded_speaker": maximum["excluded_speaker"],
                        "max_excluded_split": maximum["split"],
                    }
                )
    return {
        "bootstrap": bootstrap,
        "bonferroni": adjusted,
        "speaker_improvements": speakers,
        "leave_one_speaker_out": leave_out,
        "leave_one_speaker_out_ranges": ranges,
    }


def _corpus_counts(recordings: pd.DataFrame) -> pd.DataFrame:
    counts = recordings.assign(
        n_recordings=1,
        truncated_recordings=recordings["truncated_segments"].gt(0).astype(int),
    )
    fields = [*COUNT_FIELDS, "n_recordings", "truncated_recordings"]
    groups = [
        counts.groupby([*RUN_FIELDS, "split"])[fields].sum().reset_index(),
        counts.groupby(RUN_FIELDS)[fields].sum().reset_index().assign(split="combined"),
    ]
    corpus = pd.concat(groups, ignore_index=True)
    if (corpus["reference_words"] <= 0).any():
        raise ValueError("Corpus WER requires positive reference word counts")
    for field in EDITS:
        corpus[f"{field}_rate_pct"] = 100 * corpus[field] / corpus["reference_words"]
    corpus["wer_pct"] = 100 * corpus["edit_distance"] / corpus["reference_words"]
    return corpus


def corpus_tables(recordings: pd.DataFrame, run_keys: list[tuple[str, int]]) -> dict:
    """Summarize exact corpus counts and the common truncation exclusion."""
    corpus = _corpus_counts(recordings)
    rate_columns = [f"{edit}_rate_pct" for edit in EDITS]
    grouped = corpus.groupby(["arm", "split"])
    arm_rates = grouped[["wer_pct", *rate_columns]].mean()
    arm_rates["sample_std_wer_pct"] = grouped["wer_pct"].std(ddof=1)
    arm_rates["n_models"] = grouped.size()
    for field in ["wer_pct", *rate_columns]:
        baseline = (
            arm_rates[field].xs("E0").reindex(arm_rates.index.get_level_values("split"))
        )
        arm_rates[f"delta_{field.removesuffix('_pct')}_pp"] = (
            arm_rates[field] - baseline.to_numpy()
        )

    truncation = corpus[
        [
            *RUN_FIELDS,
            "split",
            "n_recordings",
            "segments",
            "truncated_recordings",
            "truncated_segments",
        ]
    ].copy()
    truncation["recording_truncation_rate_pct"] = (
        100 * truncation["truncated_recordings"] / truncation["n_recordings"]
    )
    truncation["segment_truncation_rate_pct"] = (
        100 * truncation["truncated_segments"] / truncation["segments"]
    )
    truncation_arms = truncation.groupby(["arm", "split"])[
        [
            "truncated_recordings",
            "truncated_segments",
            "recording_truncation_rate_pct",
            "segment_truncation_rate_pct",
        ]
    ].mean()
    truncation_arms = truncation_arms.add_prefix("mean_").reset_index()

    affected = recordings.loc[recordings["truncated_segments"] > 0]
    failure_matrix = affected.pivot(
        index=["split", "id"], columns=RUN_FIELDS, values="truncated_segments"
    ).reindex(columns=pd.MultiIndex.from_tuples(run_keys, names=RUN_FIELDS))
    failure_matrix = failure_matrix.fillna(0).astype(int)
    failure_matrix.columns = [
        f"{arm}/seed-{seed}" for arm, seed in failure_matrix.columns
    ]
    recording_keys = pd.MultiIndex.from_frame(recordings[["split", "id"]])
    filtered = _corpus_counts(
        recordings.loc[~recording_keys.isin(failure_matrix.index)]
    )
    sensitivity = corpus.merge(
        filtered,
        on=[*RUN_FIELDS, "split"],
        how="left",
        suffixes=("_original", "_filtered"),
        validate="one_to_one",
    )
    if sensitivity["reference_words_filtered"].isna().any():
        raise ValueError(
            "Truncation exclusion leaves a model without evaluation coverage"
        )
    sensitivity = sensitivity[
        [
            *RUN_FIELDS,
            "split",
            *(
                f"{field}_{variant}"
                for field in (
                    "n_recordings",
                    "reference_words",
                    "edit_distance",
                    *EDITS,
                    "wer_pct",
                )
                for variant in ("original", "filtered")
            ),
        ]
    ].copy()
    sensitivity["delta_pp"] = (
        sensitivity["wer_pct_filtered"] - sensitivity["wer_pct_original"]
    )
    sensitivity_arms = (
        sensitivity.groupby(["arm", "split"])[
            ["wer_pct_original", "wer_pct_filtered", "delta_pp"]
        ]
        .mean()
        .reset_index()
    )

    arm_rates = arm_rates.reset_index()
    return {
        "corpus_by_run": corpus.to_dict("records"),
        "corpus_by_arm": arm_rates.astype(object)
        .where(arm_rates.notna(), None)
        .to_dict("records"),
        "truncation_by_run": truncation.to_dict("records"),
        "truncation_by_arm": truncation_arms.to_dict("records"),
        "failure_matrix": failure_matrix.reset_index().to_dict("records"),
        "truncation_sensitivity_by_run": sensitivity.to_dict("records"),
        "truncation_sensitivity_by_arm": sensitivity_arms.to_dict("records"),
    }


def analyze_recordings(
    recordings: pd.DataFrame, run_keys: list[tuple[str, int]]
) -> dict:
    """Build analysis tables from validated recording-level results."""
    matrices = speaker_matrices(recordings, run_keys)
    speakers = []
    for split, matrix in matrices.items():
        for i, speaker in enumerate(matrix["speaker_ids"]):
            words = int(matrix["reference_words"][i])
            speakers.append(
                {
                    "split": split,
                    "speaker_id": int(speaker),
                    "reference_words": words,
                    **{
                        f"{arm}_wer_pct": 100 * float(matrix["errors"][arm][i]) / words
                        for arm in ARMS
                    },
                    **{
                        f"{arm}/seed-{seed}_errors": int(
                            matrix["errors_by_run"].iloc[i][arm, seed]
                        )
                        for arm, seed in run_keys
                    },
                }
            )
    return {
        "speaker_errors": speakers,
        **comparison_tables(matrices),
        **corpus_tables(recordings, run_keys),
    }


def run_analysis(config: dict, root: Path, output: Path) -> dict:
    """Publish a new, self-contained result bundle from a completed campaign."""
    if output.exists():
        raise FileExistsError(f"Analysis output already exists: {output}")
    recordings, provenance = load_recordings(root, config)
    run_keys = jobs(config)
    tables = analyze_recordings(recordings, run_keys)
    summary = {
        "schema_version": 1,
        "provenance": provenance,
        "method": {
            "bootstrap_replications": BOOTSTRAP_REPLICATIONS,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "resampling_unit": "speaker",
            "combined_strata": list(TEST_SPLITS),
            "training_seed_aggregation": "mean error counts before resampling",
            "bootstrap_scope": "conditional on fixed training subsets and trained models",
            "comparison_direction": "first minus second WER in percentage points",
            "nominal_alpha": ALPHA,
            "bonferroni": {
                "post_hoc": True,
                "comparisons": len(PRIMARY_PAIRS),
                "scope": "combined",
            },
            "leave_one_speaker_out": "sensitivity ranges; no confidence intervals",
            "truncation_exclusion": "exploratory common union; primary results retain all recordings",
            "truncation_flag": "segment reaches the generation cap without EOS; partial indicator of failures",
        },
        "coverage": {
            "n_models": len(run_keys),
            "n_recording_results": len(recordings),
            "splits": {
                split: {
                    "n_recordings": group["id"].nunique(),
                    "n_speakers": group["speaker_id"].nunique(),
                }
                for split, group in recordings.groupby("split")
            },
            "n_truncation_events": int(recordings["truncated_segments"].gt(0).sum()),
            "n_unique_truncated_recordings": len(tables["failure_matrix"]),
        },
        "tables": tables,
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        fields = (
            list(rows[0])
            if rows
            else ["split", "id", *(f"{a}/seed-{s}" for a, s in run_keys)]
        )
        with (output / f"{name}.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    write_json(output / "statistical_summary.json", summary)
    return summary


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    root = Path(config["output_root"])
    output = args.output_dir or root / "statistical_analysis"
    run_analysis(config, root, output)
    print(f"Statistical summary and CSV tables written to {output}")


if __name__ == "__main__":
    main()
