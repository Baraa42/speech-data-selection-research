from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from speech_selection import report_figures as report
from speech_selection.campaign import jobs, write_json
from speech_selection.statistical_analysis import analyze_recordings
from speech_selection.training_data import fingerprint


def _metrics(errors, words=100):
    return {"total_errors": errors, "total_words": words, "wer": errors / words}


@pytest.fixture
def figure_sources():
    seeds = [42, 43, 44]
    run_keys = [
        ("E0", 42),
        *((arm, seed) for arm in report.TRAIN_ARMS for seed in seeds),
    ]
    records = [
        {
            "arm": arm,
            "seed": seed,
            "split": split,
            "speaker_id": 10 * j + i,
            "id": f"{j}-{i}",
            "reference_words": 30 + 10 * i,
            "segments": 1,
            "edit_distance": errors,
            "substitutions": errors - 1,
            "deletions": 0,
            "insertions": 1,
            "truncated_segments": int(arm == "E0" and j and i),
        }
        for k, (arm, seed) in enumerate(run_keys)
        for j, split in enumerate(report.TEST_SPLITS)
        for i in range(2)
        for errors in (11 - k + i + j,)
    ]
    dev = {scope: _metrics(9 + j) for j, scope in enumerate(report.DEV_SCOPES)}
    test = {scope: _metrics(9 + j) for j, scope in enumerate(report.SCOPES)}

    def sweep_run(i, name, lr, clip, steps):
        return {
            "name": name,
            "lr": lr,
            "clip": clip,
            "clipped_pct": 20 + i,
            "last_loss": 0.3 + i * 0.02,
            "metrics": {step: {"combined": _metrics(10 + i)} for step in steps},
            "protocol": {},
        }

    steps = [50, 100, 150, 200]
    return {
        "selection": {
            "subsets": {
                arm: {
                    "duration_seconds": 7200,
                    "recordings": 100 + i,
                    "total_words": 500,
                    "mean_snr": 30 + i,
                    "mean_quality": 0.6,
                    "unique_speakers": 35 + i,
                    "effective_speakers": 30 + i,
                }
                for i, arm in enumerate(report.TRAIN_ARMS)
            },
            "overlap": {
                "E2/E3": {
                    "shared_recordings": 70,
                    "shared_minutes": 84.1,
                    "jaccard": 0.5,
                }
            },
        },
        "dev_baseline": dev,
        "test_baseline": test,
        "dev_runs": {
            (arm, seed): {
                "development_trajectory": {
                    str(step): {
                        scope: _metrics(10 + seed - 42 + i)
                        for scope in report.DEV_SCOPES
                    }
                    for step in steps
                }
            }
            for i, (arm, seed) in enumerate(run_keys[1:])
        },
        "test_runs": {
            (arm, seed): {
                "arm": arm,
                "seed": seed,
                "metrics": {
                    scope: _metrics(9 + seed - 42 + j)
                    for j, scope in enumerate(report.SCOPES)
                },
            }
            for arm, seed in run_keys
        },
        "tables": analyze_recordings(pd.DataFrame(records), run_keys),
        "coverage": {"n_unique_truncated_recordings": 1},
        "bootstrap_method": {"bootstrap_replications": 10_000},
        "seeds": seeds,
        "steps": steps,
        "sweep": [
            sweep_run(i, f"H{i + 1}", lr, clip, (100, 200))
            for i, (lr, clip) in enumerate(
                ((1e-6, 1), (3e-6, 1), (5e-7, 1), (1e-6, 5), (1e-6, 10))
            )
        ],
        "pilot": sweep_run(0, "E1 pilot", 1e-5, 1, (50,)),
    }


def test_report_writes_high_resolution_png_vector_pdf_and_tables(
    tmp_path, figure_sources
):
    output = tmp_path / "figures"
    report.generate_report(figure_sources, output)
    assert {path.name for path in output.iterdir()} == {
        "tables.md",
        *(f"{name}.{suffix}" for name in report.FIGURES for suffix in ("png", "pdf")),
    }
    for name in report.FIGURES:
        with Image.open(output / f"{name}.png") as image:
            assert image.width >= 2400
            assert image.info["dpi"] == pytest.approx((360, 360), abs=0.1)
        pdf = (output / f"{name}.pdf").read_bytes()
        assert pdf.startswith(b"%PDF-")
        assert b"/Subtype /Image" not in pdf
    markdown = (output / "tables.md").read_text()
    assert markdown.count("## ") == 10
    assert "| E1 / 44 | 11.0000 | 12.0000 | 13.0000 |" in markdown
    assert "| E2/E3 | 70 | 84.1000 | 0.500000 |" in markdown
    assert "excludes the same 1 recordings" in markdown
    with pytest.raises(FileExistsError):
        report.generate_report(figure_sources, output)
    assert (output / "tables.md").read_text() == markdown


def test_plots_use_exact_saved_point_and_interval_endpoints(figure_sources):
    forest = report.paired_forest(figure_sources).axes[0]
    combined = [
        row
        for row in figure_sources["tables"]["bootstrap"]
        if row["split"] == "combined"
    ]
    adjusted = figure_sources["tables"]["bonferroni"]
    assert len(forest.collections) == len(combined) + len(adjusted)
    for row in [*combined, *adjusted]:
        assert any(
            np.array_equal(
                item.get_segments()[0][:, 0], [row["ci_lower_pp"], row["ci_upper_pp"]]
            )
            for item in forest.collections
        )
    heldout = report.heldout_wer(figure_sources)
    # Error bar collections alternate with the seed scatter collections.
    for scope_index, ax in enumerate(heldout.axes):
        points = ax.collections[1].get_offsets()
        np.testing.assert_array_equal(
            points[:, 1], [9 + scope_index, 10 + scope_index, 11 + scope_index]
        )
    assert np.ptp([np.diff(ax.get_ylim())[0] for ax in heldout.axes]) == pytest.approx(
        0
    )
    with pytest.raises(ValueError, match="exact error"):
        report._wer({"total_errors": 5, "total_words": 100, "wer": 0.06})


def test_load_sources_rejects_mixed_provenance(tmp_path, figure_sources, monkeypatch):
    cfg = {
        "output_root": str(tmp_path / "campaign"),
        "cache_dir": str(tmp_path / "data"),
        "manifest_sha256": {arm: arm for arm in report.TRAIN_ARMS},
        "primary_checkpoint": 200,
        "eval_every": 50,
        "selection_seed": 42,
        "training_arms": list(report.TRAIN_ARMS),
        "training_seeds": figure_sources["seeds"],
    }
    root = Path(cfg["output_root"])
    root.mkdir()
    seed = cfg["selection_seed"]
    expected = jobs(cfg)
    write_json(
        root / "campaign_provenance.json", {"config_fingerprint": fingerprint(cfg)}
    )
    selection = Path(cfg["cache_dir"]) / "selection" / "selection_report.json"
    selection.parent.mkdir(parents=True)
    write_json(
        selection,
        {"manifest_sha256": {f"{arm}.jsonl": arm for arm in report.TRAIN_ARMS}},
    )
    common = {
        "complete": True,
        "expected_runs": len(expected),
        "primary_checkpoint": 200,
    }
    write_json(
        root / "development_summary.json",
        {
            **common,
            "baseline": figure_sources["dev_baseline"],
            "runs": [
                {**run, "arm": arm, "seed": seed}
                for (arm, seed), run in figure_sources["dev_runs"].items()
            ],
        },
    )
    heldout = root / "heldout_summary.json"
    write_json(
        heldout,
        {
            **common,
            "verified_runs": len(expected),
            "baseline": figure_sources["test_baseline"],
            "runs": list(figure_sources["test_runs"].values()),
        },
    )
    stats = root / "statistical_analysis" / "statistical_summary.json"
    stats.parent.mkdir()
    statistical = {
        "provenance": {
            "heldout_summary_sha256": sha256(heldout.read_bytes()).hexdigest(),
            "config_fingerprint": fingerprint(cfg),
        },
        "tables": figure_sources["tables"],
        "coverage": figure_sources["coverage"],
        "method": figure_sources["bootstrap_method"],
    }
    write_json(stats, statistical)
    pilot_root = tmp_path / "pilot"
    pilot = pilot_root / "E0" / f"seed-{seed}" / "development.json"
    pilot.parent.mkdir(parents=True)
    write_json(pilot, {})
    monkeypatch.setattr(
        report, "development_metrics", lambda _: figure_sources["dev_baseline"]
    )
    sweep = {
        run["name"]: run for run in (figure_sources["pilot"], *figure_sources["sweep"])
    }
    monkeypatch.setattr(report, "_sweep_run", lambda _, name, *args: sweep[name])
    assert report.load_sources(cfg, tmp_path, pilot_root)["steps"] == [
        50,
        100,
        150,
        200,
    ]
    heldout.write_bytes(heldout.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="mismatched statistical provenance"):
        report.load_sources(cfg, tmp_path, pilot_root)
