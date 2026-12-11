"""Run the frozen development campaign sequentially and resume safely."""

import fcntl
import json
import subprocess
import sys
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch
import transformers

from speech_selection.candidates import write_atomic
from speech_selection.evaluation import GreedyDecoding, prepare_evaluation_cache
from speech_selection.experiment import (
    DEV_SPLITS,
    MODEL_ID,
    MODEL_REVISION,
    TRAIN_ARMS,
    _device,
)
from speech_selection.runtime import hardware_signature
from speech_selection.training import TrainingConfig
from speech_selection.training_data import fingerprint

DEFAULT_CONFIG = Path("configs/controlled_campaign.json")


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def write_json(path: Path, data: dict) -> None:
    write_atomic(
        path,
        (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(),
    )


def load_config(path: Path) -> dict:
    config = read_json(path)
    supported = {
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "fine_tuning": "full_encoder_decoder",
        "optimizer": "AdamW",
        "schedule": "linear_warmup_decay",
        "decoding_method": "greedy",
        "augmentation": False,
        "training_arms": list(TRAIN_ARMS),
        "training_seeds": [42, 43, 44],
        "selection_seed": 42,
        "device": "mps",
        "precision": "fp32",
    }
    for name, expected in supported.items():
        if config.get(name) != expected:
            raise ValueError(f"Unsupported controlled campaign {name}")
    training = TrainingConfig(**config["training"])
    GreedyDecoding(**config["decoding"])
    if (
        type(config["eval_every"]) is not int
        or config["eval_every"] < 1
        or training.optimizer_steps != config["primary_checkpoint"]
    ):
        raise ValueError("Invalid evaluation interval or final primary step")
    return config


def jobs(config: dict) -> list[tuple[str, int]]:
    return [("E0", config["selection_seed"])] + [
        (arm, seed)
        for arm in config["training_arms"]
        for seed in config["training_seeds"]
    ]


def checkpoints(config: dict) -> list[int]:
    final = config["primary_checkpoint"]
    return [*range(config["eval_every"], final, config["eval_every"]), final]


def run_path(root: Path, arm: str, seed: int) -> Path:
    return root / arm / f"seed-{seed}"


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def collect_provenance(config: dict) -> dict:
    device = _device(config["device"])
    cache_dir = Path(config["cache_dir"])
    selection = cache_dir / "selection"
    manifests = {
        arm: sha256((selection / f"{arm}.jsonl").read_bytes()).hexdigest()
        for arm in config["training_arms"]
    }
    selection_report = read_json(selection / "selection_report.json")
    if (
        manifests != config["manifest_sha256"]
        or {f"{arm}.jsonl": digest for arm, digest in manifests.items()}
        != selection_report["manifest_sha256"]
        or any(
            selection_report["parameters"][key] != config["selection_seed"]
            for key in ("e1_seed", "e3_seed")
        )
    ):
        raise ValueError(
            "Selection manifests do not match the frozen campaign or selection report"
        )
    development = {
        split: prepare_evaluation_cache(
            split, cache_dir / "evaluation_features", offline=True
        ).fingerprint
        for split in DEV_SPLITS
    }
    if development != config["development"]:
        raise ValueError(
            "Prepared development fingerprints differ from the frozen campaign"
        )
    # Record code actually present even if this checkout has local changes.
    source_hashes = {
        path.as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in sorted(Path("src/speech_selection").glob("*.py"))
    }
    return {
        "config_fingerprint": fingerprint(config),
        "git_commit": _git("rev-parse", "HEAD"),
        "source_tree_sha256": fingerprint(source_hashes),
        "uv_lock_sha256": sha256(Path("uv.lock").read_bytes()).hexdigest(),
        "versions": {
            "python": sys.version.split()[0],
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
        },
        "hardware": hardware_signature(device),
        "manifest_sha256": manifests,
        "development": development,
    }


def _validate_run_config(
    path: Path, config: dict, provenance: dict, arm: str, seed: int
) -> dict:
    saved = read_json(path / "config.json")
    keys = (
        "device",
        "precision",
        "selection_seed",
        "model",
        "model_revision",
        "eval_every",
        "decoding",
        "training",
        "augmentation",
        "development",
    )
    expected = {
        **{name: config[name] for name in keys},
        "arm": arm,
        "seed": seed,
        "versions": {
            name: provenance["versions"][name] for name in ("torch", "transformers")
        },
    }
    if arm != "E0":
        expected["hardware"] = provenance["hardware"]
        if (
            saved.get("training_data", {}).get("manifest_sha256")
            != provenance["manifest_sha256"]
        ):
            raise ValueError("Saved training manifest hashes differ")
    differing = [name for name, value in expected.items() if saved.get(name) != value]
    if differing:
        raise ValueError(f"Saved run differs in {', '.join(differing)}")
    return saved


def validate_completion(
    path: Path, config: dict, provenance: dict, arm: str, seed: int
) -> None:
    """Validate a completed run and its scheduled development artifacts before skipping it."""
    saved = _validate_run_config(path, config, provenance, arm, seed)
    complete = read_json(path / "complete.json")
    if complete.get("fingerprint") != fingerprint(saved):
        raise ValueError(
            "Completion fingerprint differs from the saved run configuration"
        )
    files = ["development.json"]
    if arm != "E0":
        final = config["primary_checkpoint"]
        if (
            complete.get("totals", {}).get("step") != final
            or complete.get("final_checkpoint") != f"model_{final:04d}.pt"
        ):
            raise ValueError("Completed run has an invalid final checkpoint")
        files = ["latest.pt", "training.jsonl"] + [
            name
            for step in checkpoints(config)
            for name in (f"model_{step:04d}.pt", f"dev_{step:04d}.json")
        ]
    for name in files:
        artifact = path / name
        if not artifact.is_file() or not artifact.stat().st_size:
            raise ValueError(f"Missing or empty completed artifact {artifact}")
        if name.endswith(".json") and set(read_json(artifact)) != set(DEV_SPLITS):
            raise ValueError(f"Incomplete development splits in {artifact}")
    if arm != "E0":
        totals = complete["totals"]
        log = (path / "training.jsonl").read_bytes().splitlines()
        if (
            len(log) < final
            or len(log) != totals.get("attempt")
            or json.loads(log[-1])["step"] != final
        ):
            raise ValueError("Completion counters differ from the training log")


def validate_resume(
    path: Path, config: dict, provenance: dict, arm: str, seed: int
) -> None:
    if arm == "E0":
        raise ValueError(
            "Incomplete E0 has no checkpoint to resume. Preserve its directory before restarting."
        )
    saved = _validate_run_config(path, config, provenance, arm, seed)
    latest = path / "latest.pt"
    if not latest.is_file():
        raise ValueError(
            f"No resumable checkpoint at {latest}; existing results were preserved"
        )
    state = torch.load(latest, map_location="cpu", mmap=True, weights_only=True)
    required = {
        "model",
        "optimizer",
        "scheduler",
        "scaler",
        "data_order",
        "rng",
        "totals",
    }
    if state.get("fingerprint") != fingerprint(saved) or not required <= state.keys():
        raise ValueError("Latest checkpoint does not match the saved run")
    totals = state["totals"]
    step, attempt = totals["step"], totals["attempt"]
    cursor = state["data_order"]
    if (
        type(step) is not int
        or step not in (0, *checkpoints(config))
        or type(attempt) is not int
        or attempt < step
        or any(
            type(cursor[key]) is not int or cursor[key] < 0
            for key in ("epoch", "offset")
        )
    ):
        raise ValueError("Checkpoint training counters are invalid")
    if attempt:
        log = (path / "training.jsonl").read_bytes().splitlines()
        if len(log) < attempt or json.loads(log[attempt - 1])["step"] != step:
            raise ValueError("Checkpoint and training log differ")


def experiment_command(config: dict, arm: str, seed: int, *, resume: bool) -> list[str]:
    options = {
        "arm": arm,
        "seed": seed,
        "model_revision": config["model_revision"],
        "selection_seed": config["selection_seed"],
        "device": config["device"],
        "precision": config["precision"],
        "cache_dir": config["cache_dir"],
        "output_root": config["output_root"],
        "eval_every": config["eval_every"],
        "eval_batch_size": config["decoding"]["batch_size"],
        "max_new_tokens": config["decoding"]["max_new_tokens"],
        **config["training"],
    }
    cmd = [sys.executable, "-m", "speech_selection.experiment", "--offline"]
    for name, value in options.items():
        cmd.extend((f"--{name.replace('_', '-')}", str(value)))
    if resume:
        cmd.append("--resume")
    return cmd


def run_campaign(config: dict) -> None:
    root = Path(config["output_root"])
    all_jobs = jobs(config)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        provenance = collect_provenance(config)
        provenance_path = root / "campaign_provenance.json"
        if provenance_path.exists():
            if read_json(provenance_path) != provenance:
                raise ValueError(
                    "Campaign provenance changed. Restore the checkout and environment or use a new output root."
                )
        else:
            if any(run_path(root, arm, seed).exists() for arm, seed in all_jobs):
                raise ValueError(
                    "Existing runs have no campaign provenance; use a new output root"
                )
            write_json(provenance_path, provenance)
        progress_path = root / "campaign_progress.json"
        previous = (
            read_json(progress_path)["elapsed_seconds"] if progress_path.exists() else 0
        )
        start = perf_counter()
        completed: list[str] = []

        def report(
            status: str, active: str | None = None, error: str | None = None
        ) -> None:
            elapsed = previous + perf_counter() - start
            write_json(
                progress_path,
                {
                    "status": status,
                    "active": active,
                    "error": error,
                    "completed": completed,
                    "total": len(all_jobs),
                    "elapsed_seconds": elapsed,
                },
            )
            print(
                f"{status}: {len(completed)}/{len(all_jobs)} complete, {elapsed:.1f}s elapsed"
                + (f" ({active})" if active else ""),
                flush=True,
            )

        for arm, seed in all_jobs:
            label = f"{arm} seed {seed}"
            path = run_path(root, arm, seed)
            try:
                if (path / "complete.json").exists():
                    validate_completion(path, config, provenance, arm, seed)
                    completed.append(label)
                    report("skipped validated run", label)
                    continue
                resume = path.exists()
                if resume:
                    validate_resume(path, config, provenance, arm, seed)
                report("resuming" if resume else "running", label)
                subprocess.run(
                    experiment_command(config, arm, seed, resume=resume), check=True
                )
                validate_completion(path, config, provenance, arm, seed)
                completed.append(label)
                report("run complete", label)
            except (Exception, KeyboardInterrupt) as error:
                report("failed", label, str(error))
                raise RuntimeError(f"Campaign stopped at {label}: {error}") from error
        report("complete")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    run_campaign(load_config(args.config))


if __name__ == "__main__":
    main()
