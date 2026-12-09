"""Prepare the fixed LibriSpeech train-clean-100 candidate pool."""

import json
from argparse import ArgumentParser
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isclose
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile
from typing import TypedDict

import numpy as np
from huggingface_hub import snapshot_download
from numpy.typing import NDArray
from pyarrow.parquet import ParquetFile
from soundfile import LibsndfileError

from speech_selection.audio import SAMPLE_RATE, decode_audio

DATASET_ID = "openslr/librispeech_asr"
REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
SHARDS = tuple(f"clean/train.100/{index:04d}.parquet" for index in range(14))
CACHE_DIR = Path("data/librispeech/train-clean-100")
SEED = 42
TARGET_FRAMES = 72_000 * SAMPLE_RATE
TOLERANCE_FRAMES = 30 * SAMPLE_RATE


class AudioReference(TypedDict):
    shard: str
    row_group: int
    row_in_group: int


class CandidateRow(TypedDict):
    sample_id: str
    speaker_id: int
    chapter_id: int
    transcript: str
    duration_seconds: float
    audio_reference: AudioReference


class SourceRow(TypedDict):
    id: str
    speaker_id: int
    chapter_id: int
    text: str
    audio: dict[str, bytes | None]


@dataclass(frozen=True)
class Recording:
    sample_id: str
    speaker_id: int
    chapter_id: int
    transcript: str
    frames: int
    audio_reference: AudioReference


def cache_train_clean_100(cache_dir: Path, *, offline: bool = False) -> list[Path]:
    """Download only missing shards of the pinned split."""
    paths = [cache_dir / shard for shard in SHARDS]
    missing = [
        shard for shard, path in zip(SHARDS, paths, strict=True) if not path.is_file()
    ]
    if missing and offline:
        raise FileNotFoundError(
            f"Missing {len(missing)} train-clean-100 shards in {cache_dir}"
        )
    if missing:
        snapshot_download(
            DATASET_ID,
            repo_type="dataset",
            revision=REVISION,
            local_dir=cache_dir,
            allow_patterns=missing,
            max_workers=4,
        )
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError(f"Incomplete train-clean-100 cache in {cache_dir}")
    return paths


def read_source_rows(
    cache_dir: Path, paths: Sequence[Path]
) -> Iterator[tuple[SourceRow, AudioReference]]:
    """Yield encoded audio and its stable location without loading a whole shard."""
    for path in sorted(paths):
        shard = path.relative_to(cache_dir).as_posix()
        with ParquetFile(path) as parquet:
            for group in range(parquet.num_row_groups):
                row_index = 0
                for batch in parquet.iter_batches(
                    row_groups=[group],
                    batch_size=64,
                    columns=["id", "speaker_id", "chapter_id", "text", "audio"],
                ):
                    for row in batch.to_pylist():
                        yield (
                            row,
                            {
                                "shard": shard,
                                "row_group": group,
                                "row_in_group": row_index,
                            },
                        )
                        row_index += 1


def parse_candidate_manifest(content: bytes) -> list[CandidateRow]:
    """Parse candidate JSON Lines while preserving original metadata."""
    rows: list[CandidateRow] = []
    seen: set[str] = set()
    for number, line in enumerate(content.splitlines(), start=1):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError) as error:
            raise ValueError(f"Invalid candidate JSON on line {number}") from error
        if (
            not isinstance(row, dict)
            or not CandidateRow.__required_keys__ <= row.keys()
        ):
            raise ValueError(f"Missing candidate metadata on line {number}")
        sample_id = row["sample_id"]
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError(f"Invalid sample ID on line {number}")
        if sample_id in seen:
            raise ValueError(f"Duplicate candidate ID {sample_id}")
        seen.add(sample_id)
        rows.append(row)
    if not rows:
        raise ValueError("Candidate manifest is empty")
    return rows


def iter_candidate_audio(
    rows: Iterable[CandidateRow], cache_dir: Path
) -> Iterator[tuple[str, NDArray[np.float32], int]]:
    """Read each referenced shard and row group once, decoding selected audio only."""
    root = cache_dir.resolve()
    groups: dict[Path, dict[int, list[CandidateRow]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        ref = row["audio_reference"]
        if (
            not isinstance(ref, dict)
            or not AudioReference.__required_keys__ <= ref.keys()
        ):
            raise ValueError(f"Invalid audio reference for {row['sample_id']}")
        shard, group, index = ref["shard"], ref["row_group"], ref["row_in_group"]
        if (
            not isinstance(shard, str)
            or not shard
            or Path(shard).is_absolute()
            or type(group) is not int
            or group < 0
            or type(index) is not int
            or index < 0
        ):
            raise ValueError(f"Invalid audio reference for {row['sample_id']}")
        path = (root / shard).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Shard reference leaves the cache for {row['sample_id']}")
        groups[path][group].append(row)

    for path, group_rows in sorted(groups.items()):
        with ParquetFile(path) as parquet:
            for group, records in sorted(group_rows.items()):
                if group >= parquet.num_row_groups:
                    raise ValueError(f"Invalid row group {group} in {path}")
                table = parquet.read_row_group(group, columns=["id", "audio"])
                ids, audio = table["id"], table["audio"]
                for row in records:
                    sample_id = row["sample_id"]
                    index = row["audio_reference"]["row_in_group"]
                    if index >= table.num_rows or ids[index].as_py() != sample_id:
                        raise ValueError(
                            f"Audio reference does not match candidate {sample_id}"
                        )
                    encoded = audio[index].as_py()
                    if not encoded or not encoded.get("bytes"):
                        raise ValueError(f"Missing audio bytes for {sample_id}")
                    try:
                        waveform, rate = decode_audio(encoded["bytes"])
                    except LibsndfileError as error:
                        raise ValueError(f"Unreadable audio for {sample_id}") from error
                    if rate != SAMPLE_RATE or waveform.ndim != 1:
                        raise ValueError(
                            f"Expected mono {SAMPLE_RATE} Hz audio for {sample_id}"
                        )
                    duration = row["duration_seconds"]
                    if (
                        isinstance(duration, bool)
                        or not isinstance(duration, (int, float))
                        or not 1 <= duration <= 30
                        or not isclose(
                            duration, len(waveform) / rate, rel_tol=0, abs_tol=1e-9
                        )
                    ):
                        raise ValueError(f"Duration mismatch for {sample_id}")
                    yield sample_id, waveform, rate


def scan_eligibility(
    rows: Iterable[tuple[SourceRow, AudioReference]],
) -> tuple[list[Recording], dict[int, float], Counter[str]]:
    """Return eligible records, source seconds per speaker, and one exclusion per row."""
    eligible = []
    source_frames: Counter[tuple[int, int]] = Counter()
    exclusions: Counter[str] = Counter()
    seen: set[str] = set()
    for row, reference in rows:
        payload = row["audio"]["bytes"] if row["audio"] else None
        if not payload:
            exclusions["missing_audio"] += 1
            continue
        try:
            samples, rate = decode_audio(payload)
        except LibsndfileError:
            exclusions["unreadable_audio"] += 1
            continue

        speaker_id = row["speaker_id"]
        frames = len(samples)
        source_frames[speaker_id, rate] += frames
        sample_id = row["id"]
        if rate != SAMPLE_RATE:
            reason = "wrong_sampling_rate"
        elif samples.ndim != 1:
            reason = "non_mono"
        elif not SAMPLE_RATE <= frames <= 30 * SAMPLE_RATE:
            reason = "duration_out_of_range"
        elif not row["text"] or not row["text"].strip():
            reason = "empty_transcript"
        elif not np.isfinite(samples).all():
            reason = "nonfinite_waveform"
        elif (
            not samples.any()
        ):  # Finite waveforms have zero power exactly when all samples are zero.
            reason = "zero_power"
        elif not sample_id or not sample_id.strip():
            reason = "missing_id"
        elif sample_id in seen:
            reason = "duplicate_id"
        else:
            seen.add(sample_id)
            eligible.append(
                Recording(
                    sample_id,
                    speaker_id,
                    row["chapter_id"],
                    row["text"],
                    frames,
                    reference,
                )
            )
            continue
        exclusions[reason] += 1

    source_seconds: dict[int, float] = defaultdict(float)
    for (speaker_id, rate), frames in sorted(source_frames.items()):
        source_seconds[speaker_id] += frames / rate
    return eligible, dict(source_seconds), exclusions


def speaker_frame_totals(recordings: Iterable[Recording]) -> Counter[int]:
    totals: Counter[int] = Counter()
    for recording in recordings:
        totals[recording.speaker_id] += recording.frames
    return totals


def sample_candidates(
    eligible: Sequence[Recording],
    *,
    seed: int = SEED,
    target_frames: int = TARGET_FRAMES,
    tolerance_frames: int = TOLERANCE_FRAMES,
) -> list[Recording]:
    """Fit shuffled whole utterances into speaker budgets and then the global remainder."""
    if not 0 <= tolerance_frames < target_frames:
        raise ValueError(
            "Expected a positive target and a smaller nonnegative tolerance"
        )
    if len({recording.sample_id for recording in eligible}) != len(eligible):
        raise ValueError("Eligible recordings must have unique sample IDs")
    speaker_frames = speaker_frame_totals(eligible)
    total_frames = sum(speaker_frames.values())
    if total_frames < target_frames - tolerance_frames:
        raise ValueError(
            "Eligible audio is shorter than the minimum candidate duration"
        )

    groups: dict[int, list[Recording]] = defaultdict(list)
    for recording in sorted(eligible, key=lambda item: item.sample_id):
        groups[recording.speaker_id].append(recording)

    selected, leftover = [], []
    remaining = target_frames
    rng = Random(seed)
    for speaker_id, group in sorted(groups.items()):
        budget = target_frames * speaker_frames[speaker_id] // total_frames
        rng.shuffle(group)
        for recording in group:
            if recording.frames <= budget:
                selected.append(recording)
                budget -= recording.frames
                remaining -= recording.frames
            else:
                leftover.append(recording)

    rng.shuffle(leftover)
    for recording in leftover:
        if recording.frames <= remaining:
            selected.append(recording)
            remaining -= recording.frames

    if remaining > tolerance_frames:
        raise ValueError(
            "Whole-utterance sampling did not reach the candidate duration band"
        )
    return sorted(selected, key=lambda item: item.sample_id)


def write_atomic(path: Path, content: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as work:
        temp_path = Path(work.name)
        try:
            work.write(content)
            work.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def prepare_candidate_pool(cache_dir: Path, *, offline: bool = False) -> dict:
    """Create the manifest and audit report next to the cached dataset."""
    paths = cache_train_clean_100(cache_dir, offline=offline)
    eligible, source_seconds, exclusions = scan_eligibility(
        read_source_rows(cache_dir, paths)
    )
    selected = sample_candidates(
        eligible, target_frames=TARGET_FRAMES, tolerance_frames=TOLERANCE_FRAMES
    )
    manifest_rows = []
    for recording in selected:
        row = asdict(recording)
        row["duration_seconds"] = row.pop("frames") / SAMPLE_RATE
        manifest_rows.append(json.dumps(row, ensure_ascii=False, sort_keys=True))
    manifest = ("\n".join(manifest_rows) + "\n").encode("utf-8")

    eligible_frames = speaker_frame_totals(eligible)
    total_eligible_frames = sum(eligible_frames.values())
    selected_frames = speaker_frame_totals(selected)
    report = {
        "dataset": DATASET_ID,
        "revision": REVISION,
        "split": "train.100",
        "seed": SEED,
        "target_seconds": TARGET_FRAMES / SAMPLE_RATE,
        "tolerance_seconds": TOLERANCE_FRAMES / SAMPLE_RATE,
        "source_duration_seconds": sum(source_seconds.values()),
        "eligible_duration_seconds": total_eligible_frames / SAMPLE_RATE,
        "candidate_duration_seconds": sum(selected_frames.values()) / SAMPLE_RATE,
        "source_utterances": len(eligible) + exclusions.total(),
        "eligible_utterances": len(eligible),
        "candidate_utterances": len(selected),
        "candidate_speakers": len(selected_frames),
        "exclusion_counts": dict(exclusions),
        "source_rows_without_known_duration": exclusions["missing_audio"]
        + exclusions["unreadable_audio"],
        "manifest_sha256": sha256(manifest).hexdigest(),
        "speaker_durations": [
            {
                "speaker_id": speaker_id,
                "source_seconds": source_seconds[speaker_id],
                "eligible_seconds": eligible_frames[speaker_id] / SAMPLE_RATE,
                "allocated_seconds": (
                    TARGET_FRAMES * eligible_frames[speaker_id] // total_eligible_frames
                )
                / SAMPLE_RATE,
                "candidate_seconds": selected_frames[speaker_id] / SAMPLE_RATE,
            }
            for speaker_id in sorted(source_seconds)
        ],
    }
    write_atomic(cache_dir / "candidates.jsonl", manifest)
    write_atomic(
        cache_dir / "candidate_report.json",
        (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return report


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="Require complete local shards"
    )
    options = parser.parse_args()
    report = prepare_candidate_pool(CACHE_DIR, offline=options.offline)
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "speaker_durations"},
            indent=2,
        )
    )
    print(f"Manifest and full speaker report written to {CACHE_DIR}")


if __name__ == "__main__":
    main()
