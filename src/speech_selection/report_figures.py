"""Render publication figures and Markdown tables from saved campaign summaries."""

import json
from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from speech_selection.campaign import (
    DEFAULT_CONFIG,
    checkpoints,
    jobs,
    load_config,
    read_json,
)
from speech_selection.campaign_analysis import development_metrics, training_metrics
from speech_selection.statistical_analysis import (
    ARMS,
    PRIMARY_PAIRS,
    SCOPES,
    TEST_SPLITS,
)
from speech_selection.training_data import fingerprint

TRAIN_ARMS = ARMS[1:]
DEV_SCOPES = ("dev-clean", "dev-other", "combined")
COLORS = dict(zip(ARMS, ("#555555", "#0072B2", "#B74400", "#007C62"), strict=True))
ARM_NAMES = ("Pretrained", "Random", "Top quality", "Mixed")
PAIRS = tuple(f"{a} - {b}" for a, b in combinations(ARMS, 2))
DATA_PAIRS = tuple(f"{a} - {b}" for a, b in PRIMARY_PAIRS)
PILOT_ROOT = Path("runs/finetune-mps-benchmark")
SWEEP_ROOT = Path("runs/hyperparameter-sweep")
OUTPUT_DIR = Path("docs/figures/final")
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.edgecolor": "#666666",
    "axes.formatter.useoffset": False,
    "grid.color": "#DFE4E8",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
}


def _keyed(rows, fields, expected):
    indexed = {tuple(row[key] for key in fields): row for row in rows}
    if len(indexed) != len(rows) or set(indexed) != set(expected):
        raise ValueError(
            f"Incomplete or duplicate report entries for {', '.join(fields)}"
        )
    return indexed


def _wer(row):
    errors, words = row["total_errors"], row["total_words"]
    if (
        words <= 0
        or errors < 0
        or not isclose(row["wer"], errors / words, abs_tol=1e-12)
    ):
        raise ValueError("Saved WER disagrees with exact error and reference counts")
    return 100 * errors / words


def _sweep_run(path, name, config, baseline):
    saved = read_json(path / "config.json")
    training = saved["training"]
    totals = read_json(path / "complete.json")["totals"]
    steps = range(
        saved["eval_every"], training["optimizer_steps"] + 1, saved["eval_every"]
    )
    if (
        saved["arm"] != "E1"
        or saved["seed"] != config["selection_seed"]
        or saved["development"] != config["development"]
        or saved["model_revision"] != config["model_revision"]
        or saved["decoding"] != config["decoding"]
        or saved["training_data"]["manifest_sha256"]["E1"]
        != config["manifest_sha256"]["E1"]
        or totals["step"] != training["optimizer_steps"]
        or not steps
        or steps[-1] != totals["step"]
    ):
        raise ValueError(f"Incompatible hyperparameter run {name}")
    log = training_metrics(path / "training.jsonl", totals)
    losses = [item["loss"] for item in log["trajectory"] if item["updated"]]
    if len(losses) < 20 or not all(isfinite(loss) for loss in losses):
        raise ValueError(f"Missing finite training loss for {name}")
    metrics = {
        step: development_metrics(read_json(path / f"dev_{step:04d}.json"))
        for step in steps
    }
    for result in metrics.values():
        for scope in DEV_SCOPES:
            if result[scope]["total_words"] != baseline[scope]["total_words"]:
                raise ValueError(
                    f"Development reference coverage differs for {name} {scope}"
                )
    return {
        "name": name,
        "lr": training["learning_rate"],
        "clip": training["max_grad_norm"],
        "protocol": {
            "training": {
                k: v
                for k, v in training.items()
                if k not in {"learning_rate", "max_grad_norm"}
            },
            **{
                k: saved[k]
                for k in ("hardware", "precision", "augmentation", "training_data")
            },
        },
        "clipped_pct": 100 * log["clipping_frequency"],
        "last_loss": mean(losses[-20:]),
        "metrics": metrics,
    }


def load_sources(config: dict, sweep_root: Path, pilot_root: Path) -> dict:
    """Load exact saved aggregates and check they belong to the same campaign."""
    root = Path(config["output_root"])
    campaign = read_json(root / "campaign_provenance.json")
    if campaign["config_fingerprint"] != fingerprint(config):
        raise ValueError("Frozen configuration differs from campaign provenance")
    selection = read_json(
        Path(config["cache_dir"]) / "selection" / "selection_report.json"
    )
    if selection["manifest_sha256"] != {
        f"{arm}.jsonl": config["manifest_sha256"][arm] for arm in TRAIN_ARMS
    }:
        raise ValueError("Selection report differs from the frozen manifests")
    development = read_json(root / "development_summary.json")
    heldout_bytes = (root / "heldout_summary.json").read_bytes()
    heldout = json.loads(heldout_bytes)
    statistical = read_json(root / "statistical_analysis" / "statistical_summary.json")
    expected = jobs(config)
    if (
        not all(
            summary["complete"] is True
            and summary["expected_runs"] == len(expected)
            and summary["primary_checkpoint"] == config["primary_checkpoint"]
            for summary in (development, heldout)
        )
        or heldout["verified_runs"] != len(expected)
        or statistical["provenance"]["heldout_summary_sha256"]
        != sha256(heldout_bytes).hexdigest()
        or statistical["provenance"]["config_fingerprint"] != fingerprint(config)
    ):
        raise ValueError(
            "Incomplete campaign summaries or mismatched statistical provenance"
        )
    dev_runs = _keyed(development["runs"], ("arm", "seed"), expected[1:])
    test_runs = _keyed(heldout["runs"], ("arm", "seed"), expected)
    steps = checkpoints(config)
    if any(
        set(run["development_trajectory"]) != {str(step) for step in steps}
        for run in dev_runs.values()
    ):
        raise ValueError("Development checkpoint coverage is incomplete")
    seed = config["selection_seed"]
    pilot_wer = development_metrics(
        read_json(pilot_root / "E0" / f"seed-{seed}" / "development.json")
    )
    if any(
        _wer(pilot_wer[scope]) != _wer(development["baseline"][scope])
        or pilot_wer[scope]["total_words"]
        != development["baseline"][scope]["total_words"]
        for scope in DEV_SCOPES
    ):
        raise ValueError("Sweep and campaign pretrained development baselines differ")
    sweep = [
        _sweep_run(sweep_root / name / "E1" / f"seed-{seed}", name, config, pilot_wer)
        for name in ("H1", "H2", "H3", "H4", "H5")
    ]
    pilot = _sweep_run(
        pilot_root / "E1" / f"seed-{seed}", "E1 pilot", config, pilot_wer
    )
    if any(
        tuple(run["metrics"]) != (100, 200) or run["protocol"] != sweep[0]["protocol"]
        for run in sweep
    ):
        raise ValueError("Incomplete H1–H5 sweep checkpoints or inconsistent controls")
    return {
        "selection": selection,
        "dev_baseline": development["baseline"],
        "test_baseline": heldout["baseline"],
        "dev_runs": dev_runs,
        "test_runs": test_runs,
        "tables": statistical["tables"],
        "coverage": statistical["coverage"],
        "bootstrap_method": statistical["method"],
        "seeds": config["training_seeds"],
        "steps": steps,
        "sweep": sweep,
        "pilot": pilot,
    }


def _fig(rows, cols, size):
    fig = Figure(figsize=size, layout="constrained")
    return fig, fig.subplots(rows, cols, squeeze=False).ravel()


def _axis(ax, title, *, grid="y"):
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis=grid)


def _mean_sd(values):
    return mean(values), stdev(values) if len(values) > 1 else None


def _equal_y_span(axes):
    """Keep the same WER change per unit distance around each split's level."""
    limits = [ax.get_ylim() for ax in axes]
    span = max(high - low for low, high in limits)
    for ax, (low, high) in zip(axes, limits, strict=True):
        middle = (low + high) / 2
        ax.set_ylim(middle - span / 2, middle + span / 2)


def _interval(ax, lower, upper, y, color, *, dashed=False):
    ax.hlines(y, lower, upper, color=color, lw=1.6, linestyle="--" if dashed else "-")
    ax.plot([lower, upper], [y, y], "|", color=color, markersize=6)


def _comparison_labels(pairs):
    return [pair.replace(" - ", " − ") for pair in pairs]


def training_subsets(data):
    fig, axes = _fig(1, 4, (9.3, 2.8))
    subsets = data["selection"]["subsets"]
    for ax, title, key in zip(
        axes,
        (
            "Mean SNR (dB)",
            "Mean quality score",
            "Unique speakers",
            "Effective speakers",
        ),
        ("mean_snr", "mean_quality", "unique_speakers", "effective_speakers"),
        strict=True,
    ):
        _axis(ax, title)
        values = [subsets[arm][key] for arm in TRAIN_ARMS]
        ax.bar(
            TRAIN_ARMS, values, color=[COLORS[arm] for arm in TRAIN_ARMS], width=0.63
        )
        ax.set_ylim(min(0, *values), max(values) * 1.22)
        for i, value in enumerate(values):
            digits = (
                0 if key == "unique_speakers" else (3 if key == "mean_quality" else 1)
            )
            ax.annotate(
                f"{value:.{digits}f}",
                (i, value),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    return fig


def hyperparameter_exploration(data):
    fig, (loss, lr, clip) = _fig(1, 3, (10.4, 3.2))
    sweep = data["sweep"]
    reference = next(run for run in sweep if run["name"] == "H1")
    baseline = _wer(data["dev_baseline"]["combined"])
    for ax, title in zip(
        (loss, lr, clip),
        (
            "A  Loss and validation WER",
            "B  Learning rate sensitivity",
            "C  Clipping sensitivity",
        ),
        strict=True,
    ):
        _axis(ax, title)
        ax.axhline(baseline, linestyle=":", color=COLORS["E0"], label="E0", zorder=1)
    offsets = {
        "H1": (-5, -12),
        "H2": (5, -1),
        "H3": (-6, 6),
        "H4": (-5, 6),
        "H5": (6, 4),
    }
    for run in sweep:
        x = run["last_loss"]
        y = _wer(run["metrics"][200]["combined"])
        loss.plot(x, y, "o", ms=5, color=COLORS["E1"])
        loss.annotate(
            run["name"],
            (x, y),
            xytext=offsets[run["name"]],
            textcoords="offset points",
            fontsize=8,
        )
    loss.margins(x=0.14, y=0.17)
    loss.set(
        xlabel="Mean training loss, last 20 updates",
        ylabel="Combined development WER (%)",
    )
    loss.legend(loc="upper right", title="Step 200", title_fontsize=8)
    for ax, field, fixed, label in (
        (lr, "lr", "clip", f"Learning rate (clip = {reference['clip']:g})"),
        (clip, "clip", "lr", f"Gradient norm cap (LR = {reference['lr']:.0e})"),
    ):
        runs = sorted(
            (run for run in sweep if run[fixed] == reference[fixed]),
            key=lambda run: run[field],
        )
        x = [run[field] for run in runs]
        for step, marker, style in ((100, "s", "--"), (200, "o", "-")):
            ax.plot(
                x,
                [_wer(run["metrics"][step]["combined"]) for run in runs],
                marker=marker,
                ls=style,
                ms=4,
                color=COLORS["E1"],
                label=f"Step {step}",
            )
        if field == "lr":
            ax.set_xscale("log")
            ax.set_xticks(x, [f"{value:.0e}" for value in x], minor=False)
            ax.minorticks_off()
        else:
            ax.set_xticks(x)
        ax.set_xlabel(label)
        ax.legend(loc="best")
    for ax in (lr, clip):
        ax.set_ylim(loss.get_ylim())
    return fig


def _dev_values(data, arm, scope):
    baseline = _wer(data["dev_baseline"][scope])
    return [
        [
            baseline,
            *[
                _wer(
                    data["dev_runs"][arm, seed]["development_trajectory"][str(step)][
                        scope
                    ]
                )
                for step in data["steps"]
            ],
        ]
        for seed in data["seeds"]
    ]


def development_trajectories(data):
    fig, axes = _fig(1, 3, (10.2, 3.25))
    steps = [0, *data["steps"]]
    for ax, scope in zip(axes, DEV_SCOPES, strict=True):
        _axis(ax, scope.capitalize())
        baseline = _wer(data["dev_baseline"][scope])
        ax.axhline(baseline, ls=":", color=COLORS["E0"])
        for arm in TRAIN_ARMS:
            values = _dev_values(data, arm, scope)
            for trace in values:
                ax.plot(steps, trace, color=COLORS[arm], alpha=0.34, lw=0.85)
            ax.plot(
                steps,
                np.mean(values, axis=0),
                "-o",
                ms=3,
                lw=1.8,
                color=COLORS[arm],
                label=arm,
            )
        ax.set(xticks=steps, xlabel="Optimizer step", ylabel="Corpus WER (%)")
    _equal_y_span(axes)
    fig.legend(
        handles=[
            *[
                Line2D([], [], color=COLORS[arm], marker="o", ms=3, label=f"{arm} mean")
                for arm in TRAIN_ARMS
            ],
            Line2D(
                [], [], color="#737373", alpha=0.55, lw=0.85, label="Individual seed"
            ),
            Line2D([], [], color=COLORS["E0"], ls=":", label="E0 / shared step 0"),
        ],
        loc="outside lower center",
        ncols=5,
    )
    return fig


def _test_values(data, arm, scope):
    if arm == "E0":
        return [_wer(data["test_baseline"][scope])]
    return [
        _wer(data["test_runs"][arm, seed]["metrics"][scope]) for seed in data["seeds"]
    ]


def heldout_wer(data):
    fig, axes = _fig(1, 3, (9.6, 3.3))
    for ax, scope in zip(axes, SCOPES, strict=True):
        _axis(ax, scope.capitalize())
        for i, arm in enumerate(ARMS):
            values = _test_values(data, arm, scope)
            avg, sd = _mean_sd(values)
            ax.errorbar(
                i, avg, yerr=sd, color=COLORS[arm], fmt="D", ms=5, capsize=4, zorder=3
            )
            if arm != "E0":
                offsets = np.linspace(-0.2, 0.2, len(values))
                ax.scatter(
                    i + offsets,
                    values,
                    s=22,
                    facecolors="white",
                    edgecolors=COLORS[arm],
                    zorder=4,
                )
        ax.set(
            xticks=range(len(ARMS)),
            xticklabels=ARMS,
            xlim=(-0.45, 3.45),
            ylabel="Corpus WER (%)",
        )
    _equal_y_span(axes)
    seed_labels = ", ".join(map(str, data["seeds"]))
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="D",
                color="#333333",
                ls="",
                label="E0 / seed mean ± sample SD",
            ),
            Line2D(
                [],
                [],
                marker="o",
                mfc="white",
                color="#333333",
                ls="",
                label=f"Individual seed ({seed_labels}, left to right)",
            ),
        ],
        loc="outside lower center",
        ncols=2,
    )
    return fig


def paired_forest(data):
    fig, (ax,) = _fig(1, 1, (7.2, 3.8))
    _axis(ax, "Combined held-out corpus", grid="x")
    tables = data["tables"]
    nominal = _keyed(
        tables["bootstrap"],
        ("comparison", "split"),
        [(pair, scope) for pair in PAIRS for scope in SCOPES],
    )
    adjusted = _keyed(
        tables["bonferroni"],
        ("comparison", "split"),
        [(pair, "combined") for pair in DATA_PAIRS],
    )
    for y, pair in enumerate(PAIRS):
        key = (pair, "combined")
        row = nominal[key]
        if key in adjusted:
            adj = adjusted[key]
            _interval(
                ax,
                adj["ci_lower_pp"],
                adj["ci_upper_pp"],
                y + 0.19,
                "#7B4B85",
                dashed=True,
            )
        _interval(ax, row["ci_lower_pp"], row["ci_upper_pp"], y, "#30363C")
        ax.plot(row["improvement_pp"], y, "o", ms=5, color=COLORS[pair[-2:]])
    ax.axvline(0, color=COLORS["E0"], lw=0.9, linestyle=":")
    ax.set(
        yticks=range(len(PAIRS)),
        yticklabels=_comparison_labels(PAIRS),
        ylim=(5.55, -0.5),
        xlabel="WER improvement for second arm (percentage points)",
    )
    level = next(iter(adjusted.values()))["confidence_level_pct"]
    fig.legend(
        handles=[
            Line2D([], [], color="#30363C", label="Nominal 95% speaker-bootstrap CI"),
            Line2D(
                [],
                [],
                color="#7B4B85",
                ls="--",
                label=f"Post-hoc Bonferroni {level:.3f}% CI",
            ),
        ],
        loc="outside lower center",
        ncols=2,
    )
    return fig


def error_decomposition(data):
    fig, axes = _fig(1, 3, (9.8, 3.1))
    rates = _keyed(
        data["tables"]["corpus_by_arm"],
        ("arm", "split"),
        [(arm, scope) for arm in ARMS for scope in SCOPES],
    )
    width = 0.24
    x = np.arange(3)
    for ax, scope in zip(axes, SCOPES, strict=True):
        _axis(ax, scope.capitalize())
        for i, arm in enumerate(TRAIN_ARMS):
            row = rates[arm, scope]
            ax.bar(
                x + (i - 1) * width,
                [
                    row[f"delta_{field}_rate_pp"]
                    for field in ("substitutions", "deletions", "insertions")
                ],
                width=width,
                label=arm,
                color=COLORS[arm],
            )
        ax.axhline(0, lw=0.8, color=COLORS["E0"])
        ax.set(xticks=x, xticklabels=("Subst.", "Deletion", "Insertion"))
    limits = min(ax.get_ylim()[0] for ax in axes), max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(limits)
    axes[0].set_ylabel("Error rate change vs E0 (percentage points)")
    axes[-1].legend()
    return fig


def speaker_difficulty(data):
    fig, axes = _fig(1, 2, (7.8, 3.4))
    tables = data["tables"]
    rows = tables["speaker_errors"]
    stats = {
        (row["comparison"], row["split"]): row for row in tables["speaker_improvements"]
    }
    for ax, split in zip(axes, TEST_SPLITS, strict=True):
        group = [row for row in rows if row["split"] == split]
        x = [row["E0_wer_pct"] for row in group]
        y = [row["E1_wer_pct"] - row["E3_wer_pct"] for row in group]
        rho = stats["E1 - E3", split]["baseline_difficulty_spearman"]
        title = f"{split.capitalize()}  ·  n = {len(group)}" + (
            f"  ·  ρ = {rho:+.3f}" if rho is not None else ""
        )
        _axis(ax, title)
        ax.axhline(0, color=COLORS["E0"], ls=":", lw=0.8)
        ax.scatter(
            x,
            y,
            color=COLORS["E3"],
            alpha=0.78,
            s=22,
            edgecolors="white",
            linewidths=0.4,
        )
        ax.set(xlabel="Pretrained speaker WER (%)")
    axes[0].set_ylabel("E3 improvement over E1 (percentage points)")
    y_limits = (
        min(ax.get_ylim()[0] for ax in axes),
        max(ax.get_ylim()[1] for ax in axes),
    )
    x_max = max(ax.get_xlim()[1] for ax in axes)
    for ax in axes:
        ax.set(ylim=y_limits, xlim=(0, x_max))
    return fig


def speaker_outcomes(data):
    fig, axes = _fig(1, 2, (8.2, 3.4))
    rows = _keyed(
        data["tables"]["speaker_improvements"],
        ("comparison", "split"),
        [(pair, scope) for pair in PAIRS for scope in SCOPES],
    )
    y = np.arange(len(PAIRS))
    for ax, split in zip(axes, TEST_SPLITS, strict=True):
        _axis(ax, split.capitalize(), grid="x")
        start = np.zeros(len(PAIRS), dtype=int)
        for key, color, label in (
            ("improved", "#52794F", "Improved"),
            ("unchanged", "#D7DADF", "Unchanged"),
            ("worsened", "#8F527C", "Worsened"),
        ):
            values = [rows[pair, split][key] for pair in PAIRS]
            ax.barh(y, values, left=start, color=color, height=0.65, label=label)
            for i, count in enumerate(values):
                if count >= 3:
                    ax.text(
                        start[i] + count / 2,
                        i,
                        str(count),
                        ha="center",
                        va="center",
                        color="#1F2328" if key == "unchanged" else "white",
                        fontsize=8,
                    )
            start += values
        ax.set(
            yticks=y,
            yticklabels=_comparison_labels(PAIRS),
            ylim=(len(PAIRS) - 0.5, -0.5),
            xlabel="Speakers (count)",
        )
    max_count = max(ax.get_xlim()[1] for ax in axes)
    for ax in axes:
        ax.set_xlim(0, max_count)
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncols=3,
        title="Outcome for second arm",
    )
    return fig


def leave_one_speaker_out(data):
    fig, (ax,) = _fig(1, 1, (7.2, 2.8))
    _axis(ax, "Combined held-out corpus", grid="x")
    tables = data["tables"]
    ranges = _keyed(
        tables["leave_one_speaker_out_ranges"],
        ("comparison", "split"),
        [(pair, "combined") for pair in DATA_PAIRS],
    )
    observed = {
        row["comparison"]: row["improvement_pp"]
        for row in tables["bootstrap"]
        if row["split"] == "combined"
    }
    for y, pair in enumerate(DATA_PAIRS):
        row = ranges[pair, "combined"]
        color = COLORS[pair[-2:]]
        _interval(ax, row["min_pp"], row["max_pp"], y, color)
        ax.plot(observed[pair], y, "o", ms=5, color=color)
    ax.axvline(0, color=COLORS["E0"], ls=":", lw=0.9)
    ax.set(
        yticks=range(len(DATA_PAIRS)),
        yticklabels=_comparison_labels(DATA_PAIRS),
        ylim=(2.5, -0.5),
        xlabel="WER improvement for second arm (percentage points)",
    )
    fig.legend(
        handles=[
            Line2D([], [], color="#444444", marker="o", ls="", label="Full corpus"),
            Line2D(
                [],
                [],
                color="#444444",
                marker="|",
                label="Min–max after dropping one speaker",
            ),
        ],
        loc="outside lower center",
        ncols=2,
    )
    return fig


def truncation_sensitivity(data):
    fig, (ax,) = _fig(1, 1, (7.2, 3.1))
    excluded = data["coverage"]["n_unique_truncated_recordings"]
    _axis(ax, f"Combined held-out corpus  ·  {excluded} recordings excluded", grid="x")
    rows = _keyed(
        data["tables"]["truncation_sensitivity_by_arm"],
        ("arm", "split"),
        [(arm, scope) for arm in ARMS for scope in SCOPES],
    )
    for y, arm in enumerate(ARMS):
        row = rows[arm, "combined"]
        original, filtered = row["wer_pct_original"], row["wer_pct_filtered"]
        color = COLORS[arm]
        ax.plot([filtered, original], [y, y], color=color, lw=1.5)
        ax.plot(original, y, "o", ms=5, color=color)
        ax.plot(filtered, y, "s", ms=5, color=color, mfc="white")
    ax.set(
        yticks=range(len(ARMS)),
        yticklabels=ARMS,
        ylim=(3.5, -0.5),
        xlabel="Corpus WER (%)",
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                color="#333333",
                ls="",
                label="All recordings (primary)",
            ),
            Line2D(
                [],
                [],
                marker="s",
                mfc="white",
                color="#333333",
                ls="",
                label="Common truncation union removed",
            ),
        ],
        loc="outside lower center",
        ncols=2,
    )
    return fig


FIGURES = {
    "01_training_subsets": training_subsets,
    "02_hyperparameter_exploration": hyperparameter_exploration,
    "03_development_wer_trajectories": development_trajectories,
    "04_heldout_wer": heldout_wer,
    "05_paired_wer_forest": paired_forest,
    "06_error_decomposition": error_decomposition,
    "s01_speaker_difficulty": speaker_difficulty,
    "s02_speaker_outcomes": speaker_outcomes,
    "s03_leave_one_speaker_out": leave_one_speaker_out,
    "s04_truncation_sensitivity": truncation_sensitivity,
}


def _markdown_table(title, header, rows):
    return "\n".join(
        [
            f"## {title}",
            "",
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(["---", *["---:"] * (len(header) - 1)]) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        ]
    )


def _mean_cell(values):
    avg, sd = _mean_sd(values)
    return f"{avg:.4f}" if sd is None else f"{avg:.4f} ± {sd:.4f}"


def _ci_cell(row):
    return f"[{row['ci_lower_pp']:+.5f}, {row['ci_upper_pp']:+.5f}]"


def markdown_tables(data):
    """Format saved values at display precision, with counts kept as integers."""
    selection = data["selection"]
    tables = data["tables"]
    outputs = [
        "# Publication tables",
        (
            "WER is shown as a percentage. Differences are percentage points (pp). "
            "The ± values are sample standard deviations across training seeds. "
            "Combined WER pools the exact error and reference-word counts before division."
        ),
    ]
    outputs.append(
        _markdown_table(
            "Training subsets",
            (
                "Arm",
                "Duration (min)",
                "Recordings",
                "Transcript words",
                "Mean SNR (dB)",
                "Mean quality",
                "Unique speakers",
                "Effective speakers",
            ),
            [
                (
                    f"{arm} {name}",
                    f"{row['duration_seconds'] / 60:.4f}",
                    row["recordings"],
                    row["total_words"],
                    f"{row['mean_snr']:.4f}",
                    f"{row['mean_quality']:.6f}",
                    row["unique_speakers"],
                    f"{row['effective_speakers']:.4f}",
                )
                for arm, name in zip(TRAIN_ARMS, ARM_NAMES[1:], strict=True)
                for row in (selection["subsets"][arm],)
            ],
        )
    )
    outputs.append(
        _markdown_table(
            "Training subset overlap",
            ("Pair", "Shared recordings", "Shared minutes", "Jaccard"),
            [
                (
                    pair,
                    row["shared_recordings"],
                    f"{row['shared_minutes']:.4f}",
                    f"{row['jaccard']:.6f}",
                )
                for pair, row in sorted(selection["overlap"].items())
            ],
        )
    )
    outputs.append(
        "Effective speaker count is the exponential of entropy over speaker duration shares. "
        "E3 intentionally reuses the quality-selected portion of E2."
    )
    outputs.append(
        _markdown_table(
            "Development hyperparameter exploration",
            (
                "Run",
                "Learning rate",
                "Gradient norm cap",
                "Last-20 mean loss",
                "Clipped updates (%)",
                "Step 50 WER (%)",
                "Step 100 WER (%)",
                "Step 200 WER (%)",
            ),
            [
                (
                    run["name"],
                    f"{run['lr']:.0e}",
                    f"{run['clip']:g}",
                    f"{run['last_loss']:.6f}",
                    f"{run['clipped_pct']:.2f}",
                    *(
                        f"{_wer(run['metrics'][step]['combined']):.5f}"
                        if step in run["metrics"]
                        else "—"
                        for step in (50, 100, 200)
                    ),
                )
                for run in (data["pilot"], *data["sweep"])
            ],
        )
    )
    outputs.append(
        f"Pretrained combined development WER at step 0 is {_wer(data['dev_baseline']['combined']):.5f}%. "
        "The 50-step pilot had a separate training budget and is omitted from the sensitivity plots. "
        "The sweep used E1 and one training seed."
    )
    outputs.append(
        _markdown_table(
            "Combined development WER trajectory (%)",
            ("Arm", *map(str, (0, *data["steps"]))),
            [
                (
                    arm,
                    f"{_wer(data['dev_baseline']['combined']):.4f}",
                    *map(
                        _mean_cell,
                        list(zip(*_dev_values(data, arm, "combined"), strict=True))[1:],
                    ),
                )
                for arm in TRAIN_ARMS
            ],
        )
    )
    outputs.append("All arms share the single pretrained WER at step 0.")
    outputs.append(
        _markdown_table(
            "Final held-out WER (%)",
            ("Arm / seed", "Test-clean", "Test-other", "Combined"),
            [
                (
                    arm if arm == "E0" else f"{arm} mean",
                    *(_mean_cell(_test_values(data, arm, scope)) for scope in SCOPES),
                )
                if run is None
                else (
                    f"{arm} / {run['seed']}",
                    *(f"{_wer(run['metrics'][scope]):.4f}" for scope in SCOPES),
                )
                for arm in ARMS
                for run in (
                    None,
                    *(
                        data["test_runs"][arm, seed]
                        for seed in data["seeds"]
                        if arm != "E0"
                    ),
                )
            ],
        )
    )
    outputs.append(
        "Reference words by scope in column order are "
        + ", ".join(
            f"{data['test_baseline'][scope]['total_words']:,}" for scope in SCOPES
        )
        + ". In the WER figures, split panels use equal vertical spans with different origins."
    )
    nominal = _keyed(
        tables["bootstrap"],
        ("comparison", "split"),
        [(pair, scope) for pair in PAIRS for scope in SCOPES],
    )
    adjusted = _keyed(
        tables["bonferroni"],
        ("comparison", "split"),
        [(pair, "combined") for pair in DATA_PAIRS],
    )
    outputs.append(
        _markdown_table(
            "Combined paired WER comparisons (pp)",
            (
                "Comparison",
                "Improvement for second arm",
                "Nominal 95% CI",
                "Post-hoc Bonferroni CI",
            ),
            [
                (
                    label,
                    f"{nominal[pair, 'combined']['improvement_pp']:+.5f}",
                    _ci_cell(nominal[pair, "combined"]),
                    _ci_cell(adjusted[pair, "combined"]) if pair in DATA_PAIRS else "—",
                )
                for pair, label in zip(PAIRS, _comparison_labels(PAIRS), strict=True)
            ],
        )
    )
    method = data["bootstrap_method"]
    level = next(iter(adjusted.values()))["confidence_level_pct"]
    outputs.append(
        f"The paired speaker bootstrap used {method['bootstrap_replications']:,} replications. "
        f"The post-hoc Bonferroni intervals use {level:.3f}% confidence per comparison. "
        "The intervals are conditional on fixed subsets and trained models, with training seed error counts averaged before resampling."
    )
    rates = _keyed(
        tables["corpus_by_arm"],
        ("arm", "split"),
        [(arm, split) for arm in ARMS for split in SCOPES],
    )
    outputs.append(
        _markdown_table(
            "Error rate changes versus pretrained Whisper (pp)",
            ("Split / arm", "Substitution", "Deletion", "Insertion", "WER"),
            [
                (
                    f"{scope} / {arm}",
                    *(
                        f"{rates[arm, scope][f'delta_{edit}_rate_pp']:+.5f}"
                        for edit in ("substitutions", "deletions", "insertions")
                    ),
                    f"{rates[arm, scope]['delta_wer_pp']:+.5f}",
                )
                for scope in SCOPES
                for arm in TRAIN_ARMS
            ],
        )
    )
    outputs.append(
        _markdown_table(
            "Speaker outcomes by evaluation split",
            (
                "Comparison / split",
                "Improved",
                "Unchanged",
                "Worsened",
                "Baseline difficulty Spearman ρ",
            ),
            [
                (
                    f"{row['comparison'].replace(' - ', ' − ')} / {row['split']}",
                    row["improved"],
                    row["unchanged"],
                    row["worsened"],
                    f"{row['baseline_difficulty_spearman']:+.4f}"
                    if row["baseline_difficulty_spearman"] is not None
                    else "—",
                )
                for row in tables["speaker_improvements"]
                if row["split"] != "combined"
            ],
        )
    )
    outputs.append(
        _markdown_table(
            "Combined leave-one-speaker-out ranges (pp)",
            ("Comparison", "Minimum", "Maximum"),
            [
                (
                    row["comparison"].replace(" - ", " − "),
                    f"{row['min_pp']:+.5f}",
                    f"{row['max_pp']:+.5f}",
                )
                for row in tables["leave_one_speaker_out_ranges"]
            ],
        )
    )
    outputs.append(
        "The ranges describe sensitivity to omitting one speaker. They carry no confidence level."
    )
    outputs.append(
        _markdown_table(
            "Combined truncation exclusion sensitivity",
            ("Arm", "Original WER (%)", "Filtered WER (%)", "Change (pp)"),
            [
                (
                    row["arm"],
                    f"{row['wer_pct_original']:.5f}",
                    f"{row['wer_pct_filtered']:.5f}",
                    f"{row['delta_pp']:+.5f}",
                )
                for row in tables["truncation_sensitivity_by_arm"]
                if row["split"] == "combined"
            ],
        )
    )
    outputs.append(
        f"This exploratory check excludes the same {data['coverage']['n_unique_truncated_recordings']} "
        "recordings from every model. The primary results use the full corpus."
    )
    return "\n\n".join(outputs) + "\n"


def generate_report(data, output: Path):
    """Write all figure pairs and the table file into a new output directory."""
    if output.exists():
        raise FileExistsError(f"Figure output already exists: {output}")
    tables = markdown_tables(data)
    output.mkdir(parents=True, exist_ok=False)
    with mpl.rc_context(STYLE):
        for name, plot in FIGURES.items():
            fig = plot(data)
            fig.savefig(output / f"{name}.png", dpi=360, facecolor="white")
            fig.savefig(
                output / f"{name}.pdf",
                facecolor="white",
                metadata={"CreationDate": None, "ModDate": None},
            )
            fig.clear()
    (output / "tables.md").write_text(tables, encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--sweep-root", type=Path, default=SWEEP_ROOT)
    parser.add_argument("--pilot-root", type=Path, default=PILOT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    generate_report(
        load_sources(load_config(args.config), args.sweep_root, args.pilot_root),
        args.output_dir,
    )
    print(
        f"Saved {len(FIGURES)} PNG/PDF figure pairs and Markdown tables to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
