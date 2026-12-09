"""Build duration-matched E1, E2 and E3 training manifests from cached candidates."""

import json
from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from speech_selection.audio import SAMPLE_RATE
from speech_selection.candidates import (
    CACHE_DIR,
    parse_candidate_manifest,
    write_atomic,
)
from speech_selection.quality import compute_quality_scores

SEED = 42
TARGET_FRAMES = 7_200 * SAMPLE_RATE
TOLERANCE_FRAMES = 30 * SAMPLE_RATE


def _validate_sample_ids(df: pd.DataFrame) -> None:
    if (
        "sample_id" not in df
        or not df["sample_id"]
        .map(lambda value: isinstance(value, str) and bool(value.strip()))
        .all()
    ):
        raise ValueError("Expected nonempty string sample IDs")
    if not df["sample_id"].is_unique:
        raise ValueError("Expected unique sample IDs")


def prepare_eligible_pool(candidates: pd.DataFrame) -> pd.DataFrame:
    """Score the entire pool once and retain the same eligible rows for every arm."""
    _validate_sample_ids(candidates)
    duration = pd.to_numeric(candidates["duration_seconds"]).to_numpy(dtype=float)
    if not (np.isfinite(duration) & (duration >= 1) & (duration <= 30)).all():
        raise ValueError("Expected finite candidate durations between 1 and 30 seconds")
    frames = duration * SAMPLE_RATE
    rounded = np.rint(frames)
    if not np.allclose(frames, rounded, atol=1e-6, rtol=0):
        raise ValueError("Candidate durations must represent whole audio frames")

    scored = compute_quality_scores(candidates)
    return (
        scored.assign(frames=rounded.astype("int64"))
        .loc[np.isfinite(scored["quality_score"])]
        .copy()
    )


def select_within_budget(
    ordered: pd.DataFrame,
    target_frames: int = TARGET_FRAMES,
    tolerance_frames: int = TOLERANCE_FRAMES,
) -> pd.DataFrame:
    """Greedily take whole utterances in order, skipping those that do not fit."""
    if (
        isinstance(target_frames, (bool, np.bool_))
        or isinstance(tolerance_frames, (bool, np.bool_))
        or not isinstance(target_frames, (int, np.integer))
        or not isinstance(tolerance_frames, (int, np.integer))
        or not 0 <= tolerance_frames < target_frames
    ):
        raise ValueError(
            "Expected a positive integer budget with a smaller nonnegative tolerance"
        )
    _validate_sample_ids(ordered)
    frames = ordered["frames"]
    if (
        not pd.api.types.is_integer_dtype(frames)
        or frames.isna().any()
        or not frames.gt(0).all()
    ):
        raise ValueError("Expected positive integer frame counts")
    remaining = int(target_frames)
    positions = []
    for position, frame_count in enumerate(frames):
        if frame_count <= remaining:
            positions.append(position)
            remaining -= int(frame_count)
        if remaining == 0:
            break
    if remaining > tolerance_frames:
        raise ValueError(f"Unused budget of {remaining} frames exceeds tolerance")
    return ordered.iloc[positions].copy()


def _shuffle(pool: pd.DataFrame, seed: int) -> pd.DataFrame:
    return pool.sort_values("sample_id").sample(frac=1, random_state=seed)


def select_subsets(
    eligible: pd.DataFrame,
    *,
    seed: int = SEED,
    target_frames: int = TARGET_FRAMES,
    tolerance_frames: int = TOLERANCE_FRAMES,
) -> dict[str, pd.DataFrame]:
    """Build the three arms from the output of prepare_eligible_pool."""
    if not np.isfinite(eligible["quality_score"]).all():
        raise ValueError("Selection requires a common pool of finite quality scores")
    e1 = select_within_budget(_shuffle(eligible, seed), target_frames, tolerance_frames)
    ranked = eligible.sort_values(
        ["quality_score", "sample_id"], ascending=[False, True]
    )
    e2 = select_within_budget(ranked, target_frames, tolerance_frames)

    high = select_within_budget(e2, target_frames * 7 // 10, tolerance_frames)
    remaining_pool = eligible.loc[~eligible["sample_id"].isin(e2["sample_id"])]
    random = select_within_budget(
        _shuffle(remaining_pool, seed),
        target_frames - int(high["frames"].sum()),
        tolerance_frames,
    )
    e3 = pd.concat(
        [
            high.assign(selection_component="high_quality"),
            random.assign(selection_component="random"),
        ]
    )
    return {"E1": e1, "E2": e2, "E3": e3}


def _effective_count(durations: pd.Series) -> float:
    shares = durations / durations.sum()
    return float(np.exp(-(shares * np.log(shares)).sum()))


def summarize_subset(subset: pd.DataFrame) -> dict[str, int | float]:
    """Summarize duration concentration, acoustic metrics and transcript length."""
    if subset.empty:
        raise ValueError("Cannot summarize an empty subset")
    frames = int(subset["frames"].sum())
    speakers = subset.groupby("speaker_id")["frames"].sum()
    chapters = subset.groupby(["speaker_id", "chapter_id"])["frames"].sum()
    shares = speakers / frames
    return {
        "recordings": len(subset),
        "frames": frames,
        "duration_seconds": frames / SAMPLE_RATE,
        "hours": frames / SAMPLE_RATE / 3600,
        "unique_speakers": len(speakers),
        "effective_speakers": _effective_count(speakers),
        "unique_chapters": len(chapters),
        "effective_chapters": _effective_count(chapters),
        "top_speaker_share": float(shares.max()),
        "top_10_speaker_share": float(shares.nlargest(10).sum()),
        "mean_snr": float(subset["snr_db"].mean()),
        "mean_activity": float(subset["speech_activity"].mean()),
        "mean_clipping": float(subset["clipping_ratio"].mean()),
        "mean_quality": float(subset["quality_score"].mean()),
        "mean_duration": frames / SAMPLE_RATE / len(subset),
        "total_words": int(subset["transcript"].str.split().str.len().sum()),
    }


def summarize_overlaps(
    subsets: dict[str, pd.DataFrame],
) -> dict[str, dict[str, int | float]]:
    """Compare selected IDs and count shared audio once for each arm pair."""
    ids = {name: set(subset["sample_id"]) for name, subset in subsets.items()}
    overlaps = {}
    for first, second in combinations(subsets, 2):
        shared = ids[first] & ids[second]
        frames = int(
            subsets[first].loc[subsets[first]["sample_id"].isin(shared), "frames"].sum()
        )
        overlaps[f"{first}/{second}"] = {
            "jaccard": len(shared) / len(ids[first] | ids[second]),
            "shared_recordings": len(shared),
            "shared_frames": frames,
            "shared_seconds": frames / SAMPLE_RATE,
            "shared_minutes": frames / SAMPLE_RATE / 60,
        }
    return overlaps


def write_selection_manifests(cache_dir: Path = CACHE_DIR, *, seed: int = SEED) -> dict:
    """Regenerate the manifests and their audit report under the candidate cache."""
    source = (cache_dir / "candidate_quality.jsonl").read_bytes()
    rows = parse_candidate_manifest(source)
    raw_by_id = {row["sample_id"]: row for row in rows}
    eligible = prepare_eligible_pool(pd.DataFrame(rows))
    subsets = select_subsets(eligible, seed=seed)
    summary = {name: summarize_subset(subset) for name, subset in subsets.items()}
    components = {
        name: summarize_subset(component)
        for name, component in subsets["E3"].groupby("selection_component")
    }
    manifests = {}
    for name, subset in subsets.items():
        fields = ["sample_id", "frames", "snr_rank", "activity_rank", "quality_score"]
        if name == "E3":
            fields.append("selection_component")
        manifests[f"{name}.jsonl"] = "".join(
            json.dumps(
                {**raw_by_id[record["sample_id"]], **record},
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
            )
            + "\n"
            for record in subset[fields].to_dict("records")
        ).encode()
    report = {
        "source_manifest": "candidate_quality.jsonl",
        "source_manifest_sha256": sha256(source).hexdigest(),
        "audio_reference_root": "..",
        "manifest_sha256": {
            name: sha256(content).hexdigest() for name, content in manifests.items()
        },
        "parameters": {
            "sample_rate_hz": SAMPLE_RATE,
            "target_frames": TARGET_FRAMES,
            "tolerance_frames": TOLERANCE_FRAMES,
            "e1_seed": seed,
            "e3_seed": seed,
            "e3_high_quality_target_frames": TARGET_FRAMES * 7 // 10,
            "e3_random_target_frames": TARGET_FRAMES
            - components["high_quality"]["frames"],
        },
        "source_recordings": len(rows),
        "eligible_recordings": len(eligible),
        "excluded_nonfinite_score": len(rows) - len(eligible),
        "subsets": summary,
        "overlap": summarize_overlaps(subsets),
        "e3_components": components,
    }
    output_dir = cache_dir / "selection"
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in manifests.items():
        write_atomic(output_dir / name, content)
    write_atomic(
        output_dir / "selection_report.json",
        (json.dumps(report, indent=2, allow_nan=False, sort_keys=True) + "\n").encode(),
    )
    return report


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    write_selection_manifests(args.cache_dir, seed=args.seed)
    print(
        f"E1, E2, E3 and the selection report written to {args.cache_dir / 'selection'}"
    )


if __name__ == "__main__":
    main()
