import json
from collections import Counter
from hashlib import sha256
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pyarrow as pa
import pytest
import soundfile as sf
from pyarrow.parquet import write_table

from speech_selection import candidates
from speech_selection.audio import SAMPLE_RATE
from speech_selection.candidates import (
    Recording,
    sample_candidates,
    scan_eligibility,
    speaker_frame_totals,
)

REFERENCE = {"shard": "test.parquet", "row_group": 0, "row_in_group": 0}


def encoded(samples, rate=SAMPLE_RATE):
    buffer = BytesIO()
    sf.write(buffer, samples, rate, format="WAV", subtype="FLOAT")
    return buffer.getvalue()


def row(sample_id, payload, transcript="SOME WORDS", speaker=1):
    return {
        "id": sample_id,
        "audio": {"bytes": payload},
        "text": transcript,
        "speaker_id": speaker,
        "chapter_id": 3,
    }


def test_eligibility_boundaries_and_single_reason_per_exclusion():
    normal = encoded(np.full(SAMPLE_RATE, 0.5))
    valid_end = encoded(np.full(30 * SAMPLE_RATE, 0.5))
    rows = [
        row("start", normal),
        row("end", valid_end),
        row("start", normal),
        row("short", encoded(np.ones(SAMPLE_RATE - 1))),
        row("long", encoded(np.ones(30 * SAMPLE_RATE + 1))),
        row("rate", encoded(np.ones(8_000), 8_000)),
        row("stereo", encoded(np.ones((SAMPLE_RATE, 2)))),
        row("blank", normal, " \t"),
        row("silence", encoded(np.zeros(SAMPLE_RATE))),
        row("nonfinite", encoded(np.full(SAMPLE_RATE, np.nan))),
        row("bad", b"bad"),
        row("missing", None),
        row("", normal),
    ]
    eligible, source, excluded = scan_eligibility((item, REFERENCE) for item in rows)
    assert [(r.sample_id, r.frames) for r in eligible] == [
        ("start", SAMPLE_RATE),
        ("end", 30 * SAMPLE_RATE),
    ]
    assert source == {1: 69.0}
    assert excluded == {
        "duplicate_id": 1,
        "duration_out_of_range": 2,
        "wrong_sampling_rate": 1,
        "non_mono": 1,
        "empty_transcript": 1,
        "zero_power": 1,
        "nonfinite_waveform": 1,
        "unreadable_audio": 1,
        "missing_audio": 1,
        "missing_id": 1,
    }


def make_recordings(speaker, count, seconds):
    return [
        Recording(
            f"{speaker}-{index}", speaker, 1, "words", seconds * SAMPLE_RATE, REFERENCE
        )
        for index in range(count)
    ]


def test_proportional_budgets_and_reproducibility():
    eligible = (
        make_recordings(1, 60, 10)
        + make_recordings(2, 30, 10)
        + make_recordings(3, 10, 10)
    )
    options = {"target_frames": 300 * SAMPLE_RATE, "tolerance_frames": 0}
    selected = sample_candidates(eligible, **options)
    assert speaker_frame_totals(selected) == Counter(
        {1: 180 * SAMPLE_RATE, 2: 90 * SAMPLE_RATE, 3: 30 * SAMPLE_RATE}
    )
    assert selected == sample_candidates(eligible[::-1], **options)
    assert selected != sample_candidates(eligible, seed=43, **options)
    assert len({r.sample_id for r in selected}) == len(selected)


def test_global_reconciliation_and_duration_band():
    # Each 15 s quota fits one 10 s recording. The remaining 10 s is reclaimed globally.
    equal = make_recordings(1, 3, 10) + make_recordings(2, 3, 10)
    assert (
        len(
            sample_candidates(equal, target_frames=30 * SAMPLE_RATE, tolerance_frames=0)
        )
        == 3
    )

    large = make_recordings(1, 2800, 29) + make_recordings(2, 2800, 28)
    selected = sample_candidates(large)
    assert (
        71_970 * SAMPLE_RATE <= sum(r.frames for r in selected) <= 72_000 * SAMPLE_RATE
    )
    by_id = {recording.sample_id: recording for recording in large}
    assert all(by_id[recording.sample_id] == recording for recording in selected)


def test_infeasible_inputs_and_duplicate_protection():
    eligible = make_recordings(1, 2, 10)
    with pytest.raises(ValueError, match="unique"):
        sample_candidates([eligible[0], eligible[0]])
    with pytest.raises(ValueError, match="shorter"):
        sample_candidates(eligible)
    with pytest.raises(ValueError, match="duration band"):
        sample_candidates(eligible, target_frames=15 * SAMPLE_RATE, tolerance_frames=0)


def test_prepare_persists_resolvable_audio_and_reuses_cache(tmp_path, monkeypatch):
    shard = tmp_path / "test.parquet"
    payload = encoded(np.ones(SAMPLE_RATE))
    write_table(
        pa.Table.from_pylist(
            [
                row("a", payload),
                row("b", payload, speaker=2),
                row("c", payload, speaker=2),
            ]
        ),
        shard,
        row_group_size=2,
    )
    monkeypatch.setattr(candidates, "SHARDS", (shard.name,))
    monkeypatch.setattr(candidates, "TARGET_FRAMES", 2 * SAMPLE_RATE)
    monkeypatch.setattr(candidates, "TOLERANCE_FRAMES", 0)
    download = Mock(side_effect=AssertionError("cache hit must not contact Hub"))
    monkeypatch.setattr(candidates, "snapshot_download", download)

    report = candidates.prepare_candidate_pool(tmp_path)
    path = tmp_path / "candidates.jsonl"
    content = path.read_bytes()
    assert report["candidate_duration_seconds"] == 2
    assert report["eligible_duration_seconds"] == report["source_duration_seconds"] == 3
    assert report["manifest_sha256"] == sha256(content).hexdigest()
    assert json.loads((tmp_path / "candidate_report.json").read_text()) == report
    for item in map(json.loads, content.splitlines()):
        ref = item["audio_reference"]
        with candidates.ParquetFile(tmp_path / ref["shard"]) as parquet:
            source = parquet.read_row_group(ref["row_group"]).slice(
                ref["row_in_group"], 1
            )
            assert source["id"][0].as_py() == item["sample_id"]
            assert source["audio"][0].as_py()["bytes"] == payload
    assert candidates.prepare_candidate_pool(tmp_path, offline=True) == report
    assert path.read_bytes() == content
    download.assert_not_called()


def test_only_missing_shards_are_downloaded(tmp_path, monkeypatch):
    existing, missing = tmp_path / "first.parquet", tmp_path / "second.parquet"
    existing.touch()
    monkeypatch.setattr(candidates, "SHARDS", (existing.name, missing.name))
    download = Mock(side_effect=lambda *args, **kwargs: missing.touch())
    monkeypatch.setattr(candidates, "snapshot_download", download)
    with pytest.raises(FileNotFoundError, match="Missing 1"):
        candidates.cache_train_clean_100(tmp_path, offline=True)
    assert candidates.cache_train_clean_100(tmp_path) == [existing, missing]
    assert download.call_args.kwargs["allow_patterns"] == [missing.name]
