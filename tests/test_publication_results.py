import json
import re
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev

import pytest

BUNDLE = Path(__file__).resolve().parents[1] / "results" / "publication"
SCOPES = ("test-clean", "test-other", "combined")


def _json(name):
    return json.loads((BUNDLE / f"{name}.json").read_bytes())


def test_publication_checksums_cover_only_compact_aggregate_files():
    manifest = {
        name: digest
        for digest, name in (
            line.split(maxsplit=1)
            for line in (BUNDLE / "SHA256SUMS").read_text().splitlines()
        )
    }
    assert set(manifest) == {p.name for p in BUNDLE.iterdir()} - {"SHA256SUMS"}
    private_data = re.compile(
        r"/(?:Users|home)/|/(?:private/)?var/folders/"
        r'|"(?:prediction|speaker_id|reference|recording_results)"\s*:'
        r"|\b(?:gh[pousr]_|hf_|sk-)[A-Za-z0-9_-]{20,}\b"
    )
    for name, digest in manifest.items():
        path = BUNDLE / name
        assert path.suffix in {".csv", ".json"}
        payload = path.read_bytes()
        assert sha256(payload).hexdigest() == digest
        assert not private_data.search(payload.decode())


def test_publication_wer_intervals_and_provenance_reconcile():
    report = _json("heldout_summary")
    stats = _json("statistical_summary")
    provenance = _json("provenance")
    assert report["complete"] and report["verified_runs"] == len(report["runs"])
    assert (
        stats["provenance"]["heldout_summary_sha256"]
        == provenance["original_input_sha256"]["heldout_summary"]
    )
    assert _json("dataset_selection")["selection"]["manifest_sha256"] == {
        f"{arm}.jsonl": digest
        for arm, digest in provenance["selection_manifest_sha256"].items()
    }
    for arm, scopes in report["arms"].items():
        for scope in SCOPES:
            runs = [run["metrics"] for run in report["runs"] if run["arm"] == arm]
            seeds = []
            for metrics in runs:
                row = metrics[scope]
                errors = sum(
                    row[key] for key in ("substitutions", "deletions", "insertions")
                )
                assert errors == row["total_errors"]
                assert row["wer"] == pytest.approx(errors / row["total_words"])
                if scope == "combined":
                    for field in ("total_errors", "total_words"):
                        assert row[field] == sum(
                            metrics[split][field] for split in SCOPES[:2]
                        )
                seeds.append(row["wer"])
            assert scopes[scope]["mean_wer"] == pytest.approx(mean(seeds))
            assert scopes[scope]["sample_std_wer"] == pytest.approx(stdev(seeds))
    nominal = {
        row["comparison"]: row
        for row in stats["tables"]["bootstrap"]
        if row["split"] == "combined"
    }
    for row in stats["tables"]["bonferroni"]:
        primary = nominal[row["comparison"]]
        assert (
            row["ci_lower_pp"]
            <= primary["ci_lower_pp"]
            <= primary["ci_upper_pp"]
            <= row["ci_upper_pp"]
        )
        assert row["confidence_level_pct"] == pytest.approx(100 * (1 - 0.05 / 3))
