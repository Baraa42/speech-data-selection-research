import json
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from speech_selection import selection
from speech_selection.audio import SAMPLE_RATE


def records(count=8, duration=10):
    return [
        {
            "sample_id": f"utt-{i:03d}",
            "speaker_id": i // 2,
            "chapter_id": i // 3,
            "audio_reference": {
                "shard": "speech.parquet",
                "row_group": 0,
                "row_in_group": i,
            },
            "transcript": "two words",
            "duration_seconds": duration,
            "snr_db": 10.0,
            "speech_activity": 0.5,
            "clipping_ratio": 0.0,
            "extra_label": f"tag-{i}",
        }
        for i in range(count)
    ]


def test_reproducibility_common_pool_tie_breaks_and_no_mutation():
    source = pd.DataFrame(records())
    source.loc[0, "snr_db"] = np.nan
    source.loc[1, "clipping_ratio"] = np.nan
    original = source.copy(deep=True)
    pool = selection.prepare_eligible_pool(source)
    budget = 30 * SAMPLE_RATE
    options = {"target_frames": budget, "tolerance_frames": SAMPLE_RATE}
    arms = selection.select_subsets(pool, **options)
    reordered = selection.select_subsets(
        selection.prepare_eligible_pool(source.iloc[::-1]), **options
    )
    different_seed = selection.select_subsets(pool, seed=3, **options)
    expected_ids = set(source["sample_id"][2:])
    assert set(pool["sample_id"]) == expected_ids
    assert pool["quality_score"].eq(0.5).all()
    for name, arm in arms.items():
        assert arm["sample_id"].is_unique
        assert set(arm["sample_id"]) <= expected_ids
        assert int(arm["frames"].sum()) == budget
        pd.testing.assert_frame_equal(arm, reordered[name])
    assert arms["E2"]["sample_id"].tolist() == ["utt-002", "utt-003", "utt-004"]
    pd.testing.assert_frame_equal(arms["E2"], different_seed["E2"])
    assert (
        arms["E1"]["sample_id"].tolist()
        == (
            pool.sort_values("sample_id")
            .sample(frac=1, random_state=42)["sample_id"]
            .tolist()[:3]
        )
    )
    assert (
        arms["E1"]["sample_id"].tolist() != different_seed["E1"]["sample_id"].tolist()
    )
    pd.testing.assert_frame_equal(source, original)


def test_mixed_compensates_for_high_quality_shortfall_and_excludes_all_e2():
    pool = selection.prepare_eligible_pool(pd.DataFrame(records(duration=9)))
    arms = selection.select_subsets(
        pool, target_frames=30 * SAMPLE_RATE, tolerance_frames=3 * SAMPLE_RATE
    )
    mixed = arms["E3"]
    high = mixed.loc[mixed["selection_component"] == "high_quality"]
    random = mixed.loc[mixed["selection_component"] == "random"]
    assert high["sample_id"].tolist() == ["utt-000", "utt-001"]
    assert high["frames"].sum() == 18 * SAMPLE_RATE  # The nominal budget is 21 s.
    assert random["frames"].sum() == 9 * SAMPLE_RATE  # 12 s remain, versus 9 s nominal.
    assert not set(random["sample_id"]) & set(arms["E2"]["sample_id"])
    overlap = selection.summarize_overlaps(arms)["E2/E3"]
    assert overlap["shared_frames"] == high["frames"].sum()
    assert overlap["jaccard"] == 0.5


def test_mixed_fills_extra_random_utterance_when_high_quality_falls_short():
    rows = records(duration=6)
    for i, row in enumerate(rows):
        if i >= 5:
            row["duration_seconds"] = 5
    pool = selection.prepare_eligible_pool(pd.DataFrame(rows))
    arms = selection.select_subsets(
        pool, target_frames=30 * SAMPLE_RATE, tolerance_frames=3 * SAMPLE_RATE
    )
    frames = arms["E3"].groupby("selection_component")["frames"].sum().to_dict()
    assert frames == {"high_quality": 18 * SAMPLE_RATE, "random": 10 * SAMPLE_RATE}


def test_greedy_budget_skips_oversize_and_handles_duplicate_dataframe_index():
    ordered = pd.DataFrame(
        {"sample_id": ["a", "b", "c"], "frames": [7, 11, 3]}, index=[1, 1, 1]
    )
    selected = selection.select_within_budget(
        ordered, target_frames=10, tolerance_frames=0
    )
    assert selected["sample_id"].tolist() == ["a", "c"]
    with pytest.raises(ValueError, match="Unused budget"):
        selection.select_within_budget(ordered, target_frames=9, tolerance_frames=1)


@pytest.mark.parametrize("frames", [0, -1, 1.5, None])
def test_invalid_frame_counts(frames):
    ordered = pd.DataFrame({"sample_id": ["a"], "frames": [frames]})
    with pytest.raises(ValueError, match="positive integer frame counts"):
        selection.select_within_budget(ordered, target_frames=10, tolerance_frames=1)


@pytest.mark.parametrize(("target", "tolerance"), [(0, 0), (1, 1), (10, -1), (10.0, 0)])
def test_invalid_budgets(target, tolerance):
    ordered = pd.DataFrame({"sample_id": ["a"], "frames": [1]})
    with pytest.raises(ValueError, match="integer budget"):
        selection.select_within_budget(
            ordered, target_frames=target, tolerance_frames=tolerance
        )


@pytest.mark.parametrize("duration", [0, np.inf, 30.01, 1.00001])
def test_invalid_candidate_durations(duration):
    with pytest.raises(ValueError, match="duration"):
        selection.prepare_eligible_pool(pd.DataFrame(records(duration=duration)))


def test_duplicate_ids_rejected_even_if_one_row_is_ineligible():
    rows = records(2)
    rows[1].update(sample_id=rows[0]["sample_id"], snr_db=np.nan)
    with pytest.raises(ValueError, match="unique sample IDs"):
        selection.prepare_eligible_pool(pd.DataFrame(rows))
    with pytest.raises(ValueError, match="unique sample IDs"):
        selection.select_within_budget(
            pd.DataFrame({"sample_id": ["a", "a"], "frames": [1, 2]}),
            target_frames=10,
            tolerance_frames=1,
        )


def test_summary_uses_duration_shares_and_speaker_chapter_pairs():
    rows = records(2)
    rows[1].update(
        speaker_id=1,
        chapter_id=rows[0]["chapter_id"],
        duration_seconds=30,
        transcript="three  more words",
    )
    pool = selection.prepare_eligible_pool(pd.DataFrame(rows))
    summary = selection.summarize_subset(pool)
    expected_count = np.exp(-0.25 * np.log(0.25) - 0.75 * np.log(0.75))
    assert summary["unique_speakers"] == summary["unique_chapters"] == 2
    assert summary["effective_speakers"] == pytest.approx(expected_count)
    assert summary["effective_chapters"] == pytest.approx(expected_count)
    assert summary["top_speaker_share"] == 0.75
    assert summary["top_10_speaker_share"] == 1
    assert summary["total_words"] == 5


def test_manifests_and_provenance(tmp_path):
    rows = list(reversed(records(500, duration=30)))
    rows[0]["snr_db"] = None
    raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
    source = tmp_path / "candidate_quality.jsonl"
    source.write_bytes(raw)

    report = selection.write_selection_manifests(tmp_path)
    output = tmp_path / "selection"
    assert report == json.loads((output / "selection_report.json").read_bytes())
    assert report["source_manifest_sha256"] == sha256(raw).hexdigest()
    assert report["excluded_nonfinite_score"] == 1
    assert report["parameters"]["e1_seed"] == report["parameters"]["e3_seed"] == 42
    assert report["subsets"]["E1"]["total_words"] == 480
    assert report["e3_components"]["high_quality"]["frames"] == 5040 * SAMPLE_RATE

    by_id = {row["sample_id"]: row for row in rows}
    for arm in ("E1", "E2", "E3"):
        filename = f"{arm}.jsonl"
        payload = (output / filename).read_bytes()
        assert sha256(payload).hexdigest() == report["manifest_sha256"][filename]
        selected = [json.loads(line) for line in payload.splitlines()]
        assert len(selected) == 240
        for row in selected:
            original = by_id[row["sample_id"]]
            assert {key: row[key] for key in original} == original
            assert (
                row["snr_rank"] == row["activity_rank"] == row["quality_score"] == 0.5
            )
            assert row["frames"] == 30 * SAMPLE_RATE
            assert ("selection_component" in row) == (arm == "E3")
    snapshot = {p.name: p.read_bytes() for p in output.iterdir()}
    assert selection.write_selection_manifests(tmp_path) == report
    assert {p.name: p.read_bytes() for p in output.iterdir()} == snapshot
    assert source.read_bytes() == raw
