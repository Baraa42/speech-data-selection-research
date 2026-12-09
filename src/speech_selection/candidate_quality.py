"""Enrich the fixed candidate manifest with reproducible energy-based metrics."""

import json
from argparse import ArgumentParser
from hashlib import sha256
from math import isfinite
from pathlib import Path

from speech_selection.audio import SAMPLE_RATE
from speech_selection.candidates import (
    CACHE_DIR,
    iter_candidate_audio,
    parse_candidate_manifest,
    write_atomic,
)
from speech_selection.quality import (
    ACTIVITY_MULTIPLIER,
    CLIPPING_THRESHOLD,
    FRAME_LENGTH,
    HOP_LENGTH,
    NOISE_PERCENTILE,
    compute_recording_metrics,
)

METRICS = ("snr_db", "speech_activity", "clipping_ratio")
METRIC_CONFIG = {
    "sample_rate_hz": SAMPLE_RATE,
    "frame_length_samples": FRAME_LENGTH,
    "hop_length_samples": HOP_LENGTH,
    "noise_percentile": NOISE_PERCENTILE,
    "exclude_zero_power_frames_from_noise_floor": True,
    "activity_threshold_multiplier": ACTIVITY_MULTIPLIER,
    "activity_denominator": "all_complete_frames",
    "clipping_threshold": CLIPPING_THRESHOLD,
}


def prepare_candidate_quality(cache_dir: Path = CACHE_DIR) -> dict:
    """Write enriched JSON Lines and a provenance report; retain undefined values as null."""
    source = (cache_dir / "candidates.jsonl").read_bytes()
    rows = parse_candidate_manifest(source)
    expected_ids = {row["sample_id"] for row in rows}
    metrics_by_id: dict[str, dict[str, float | None]] = {}
    nonfinite: dict[str, list[str]] = {metric: [] for metric in METRICS}
    for sample_id, waveform, _ in iter_candidate_audio(rows, cache_dir):
        if sample_id not in expected_ids or sample_id in metrics_by_id:
            raise ValueError(f"Unexpected or repeated audio result for {sample_id}")
        values = {}
        for metric, value in compute_recording_metrics(waveform).items():
            if not isfinite(value):
                nonfinite[metric].append(sample_id)
                values[metric] = None
            elif metric != "snr_db" and not 0 <= value <= 1:
                raise ValueError(f"Out-of-range {metric} for {sample_id}: {value}")
            else:
                values[metric] = value
        metrics_by_id[sample_id] = values
    missing = expected_ids - metrics_by_id.keys()
    if missing:
        raise ValueError(
            f"Missing quality metrics for {len(missing)} candidates; first ID: {min(missing)}"
        )

    content = "".join(
        json.dumps(
            {**row, **metrics_by_id[row["sample_id"]]},
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
        for row in rows
    ).encode()
    report = {
        "source_manifest_sha256": sha256(source).hexdigest(),
        "quality_manifest_sha256": sha256(content).hexdigest(),
        "metric_config": METRIC_CONFIG,
        "recordings": len(rows),
        "speakers": len({row["speaker_id"] for row in rows}),
        "nonfinite_counts": {metric: len(ids) for metric, ids in nonfinite.items()},
        "nonfinite_sample_ids": {
            metric: sorted(ids) for metric, ids in nonfinite.items()
        },
    }
    write_atomic(cache_dir / "candidate_quality.jsonl", content)
    write_atomic(
        cache_dir / "candidate_quality_report.json",
        (json.dumps(report, indent=2, sort_keys=True) + "\n").encode(),
    )
    return report


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    args = parser.parse_args()
    report = prepare_candidate_quality(args.cache_dir)
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key != "nonfinite_sample_ids"
            },
            indent=2,
        )
    )
    print(f"Enriched manifest and metric report written to {args.cache_dir}")


if __name__ == "__main__":
    main()
