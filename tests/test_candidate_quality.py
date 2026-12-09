import json
from hashlib import sha256
from io import BytesIO
from unittest.mock import Mock, call

import numpy as np
import pyarrow as pa
import pytest
import soundfile as sf
from pyarrow.parquet import write_table

from speech_selection import candidate_quality, candidates


def audio(amplitude=0.25, rate=16_000):
    output = BytesIO()
    sf.write(output, np.full(rate, amplitude), rate, format="WAV", subtype="PCM_16")
    return {"bytes": output.getvalue()}


def candidate(sample_id, group, index):
    return {
        "sample_id": sample_id,
        "speaker_id": 1,
        "chapter_id": 30,
        "transcript": "READ A BOOK",
        "duration_seconds": 1.0,
        "audio_reference": {
            "shard": "speech.parquet",
            "row_group": group,
            "row_in_group": index,
        },
    }


@pytest.fixture
def corpus(tmp_path):
    payload = audio()
    write_table(
        pa.Table.from_pylist(
            [
                {"id": "a", "audio": payload},
                {"id": "skipped", "audio": {"bytes": b"not audio"}},
                {"id": "b", "audio": payload},
                {"id": "c", "audio": audio(rate=8_000)},
            ]
        ),
        tmp_path / "speech.parquet",
        row_group_size=2,
    )
    rows = [candidate("b", 1, 0), candidate("a", 0, 0)]
    source = tmp_path / "candidates.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return source, rows


def test_retrieval_opens_once_and_reads_each_group_once(corpus, monkeypatch):
    manifest, rows = corpus
    original = candidates.ParquetFile
    with original(manifest.parent / "speech.parquet") as parquet:
        handle = Mock(wraps=parquet, num_row_groups=parquet.num_row_groups)
        context = Mock()
        context.__enter__ = Mock(return_value=handle)
        context.__exit__ = Mock(return_value=False)
        open_parquet = Mock(return_value=context)
        monkeypatch.setattr(candidates, "ParquetFile", open_parquet)
        decoded = list(candidates.iter_candidate_audio(rows, manifest.parent))
    open_parquet.assert_called_once()
    assert handle.read_row_group.call_args_list == [
        call(0, columns=["id", "audio"]),
        call(1, columns=["id", "audio"]),
    ]
    assert [sample_id for sample_id, _, _ in decoded] == ["a", "b"]
    for _, waveform, rate in decoded:
        assert rate == 16_000
        np.testing.assert_array_equal(waveform, np.full(16_000, 0.25))


@pytest.mark.parametrize(
    ("sample_id", "group", "index", "overrides", "error"),
    [
        ("other", 0, 0, {}, "does not match"),
        ("a", 0, 2, {}, "does not match"),
        ("a", 0, -1, {}, "Invalid audio reference"),
        ("a", 9, 0, {}, "Invalid row group"),
        ("a", 0, 0, {"duration_seconds": 1.01}, "Duration mismatch"),
        ("c", 1, 1, {}, "Expected mono 16000"),
        ("skipped", 0, 1, {}, "Unreadable audio"),
        (
            "a",
            0,
            0,
            {
                "audio_reference": {
                    "shard": "../other",
                    "row_group": 0,
                    "row_in_group": 0,
                }
            },
            "leaves the cache",
        ),
    ],
)
def test_invalid_references(corpus, sample_id, group, index, overrides, error):
    manifest, _ = corpus
    with pytest.raises(ValueError, match=error):
        list(
            candidates.iter_candidate_audio(
                [{**candidate(sample_id, group, index), **overrides}], manifest.parent
            )
        )


def test_enrichment_preserves_order_metadata_and_undefined_values(corpus):
    manifest, rows = corpus
    source = manifest.read_bytes()
    report = candidate_quality.prepare_candidate_quality(manifest.parent)
    output = manifest.parent / "candidate_quality.jsonl"
    content = output.read_bytes()
    results = [json.loads(line) for line in content.splitlines()]
    assert results == [
        {**row, "snr_db": None, "clipping_ratio": 0.0, "speech_activity": 0.0}
        for row in rows
    ]
    assert report["source_manifest_sha256"] == sha256(source).hexdigest()
    assert report["quality_manifest_sha256"] == sha256(content).hexdigest()
    assert report["metric_config"]["exclude_zero_power_frames_from_noise_floor"] is True
    assert report["nonfinite_counts"] == {
        "snr_db": 2,
        "speech_activity": 0,
        "clipping_ratio": 0,
    }
    assert report["nonfinite_sample_ids"]["snr_db"] == ["a", "b"]
    assert candidate_quality.prepare_candidate_quality(manifest.parent) == report
    assert output.read_bytes() == content
    assert manifest.read_bytes() == source


def test_enrichment_rejects_duplicate_manifest_and_incomplete_retrieval(
    corpus, monkeypatch
):
    manifest, _ = corpus
    source = manifest.read_text()
    manifest.write_text(source + source)
    with pytest.raises(ValueError, match="Duplicate candidate ID"):
        candidate_quality.prepare_candidate_quality(manifest.parent)
    manifest.write_text(source)
    monkeypatch.setattr(candidate_quality, "iter_candidate_audio", lambda *_: iter(()))
    with pytest.raises(ValueError, match="Missing quality metrics"):
        candidate_quality.prepare_candidate_quality(manifest.parent)
    assert not (manifest.parent / "candidate_quality.jsonl").exists()


def test_enrichment_rejects_invalid_ratio(corpus, monkeypatch):
    manifest, _ = corpus
    monkeypatch.setattr(
        candidate_quality,
        "compute_recording_metrics",
        lambda _: {"snr_db": -1.0, "clipping_ratio": 0.0, "speech_activity": 1.01},
    )
    with pytest.raises(ValueError, match="Out-of-range speech_activity"):
        candidate_quality.prepare_candidate_quality(manifest.parent)
