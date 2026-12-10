"""Run one fixed-manifest Whisper experiment and store its provenance."""

import fcntl
import json
import re
from argparse import ArgumentParser, Namespace
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch
import transformers
from transformers import WhisperForConditionalGeneration, WhisperTokenizer

from speech_selection.candidates import CACHE_DIR, write_atomic
from speech_selection.evaluation import (
    GreedyDecoding,
    evaluate_model,
    prepare_evaluation_cache,
)
from speech_selection.runtime import hardware_signature, synchronize
from speech_selection.training import (
    Trainer,
    TrainingConfig,
    resolve_precision,
    save_torch_atomic,
    seed_training,
)
from speech_selection.training_data import fingerprint, prepare_training_cache

MODEL_ID = "openai/whisper-tiny.en"
MODEL_REVISION = "87c7102498dcde7456f24cfd30239ca606ed9063"
TRAIN_ARMS = ("E1", "E2", "E3")
DEV_SPLITS = ("dev-clean", "dev-other")
TEST_SPLITS = ("test-clean", "test-other")


def parse_args(argv: list[str] | None = None) -> Namespace:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=("E0", *TRAIN_ARMS))
    parser.add_argument(
        "--seed", type=int, default=42, help="Training seed (campaign: 42, 43, 44)"
    )
    parser.add_argument("--selection-seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--precision", choices=("auto", "fp32", "bf16", "fp16"), default="auto"
    )
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--output-root", type=Path, default=Path("runs/finetune"))
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--optimizer-steps", type=int, default=200)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require cached evaluation data and model",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument(
        "--test-only",
        action="store_true",
        help="Evaluate a completed run on held-out data",
    )
    args = parser.parse_args(argv)
    try:
        if not 0 <= args.seed < 2**32 or not 0 <= args.selection_seed < 2**32:
            raise ValueError("Seeds must be in [0, 2**32)")
        if not re.fullmatch(r"[a-f0-9]{40}", args.model_revision):
            raise ValueError("Pin the model revision to a full commit SHA")
        if args.eval_every < 1:
            raise ValueError("Evaluation interval must be positive")
        if args.device != "auto" and not re.fullmatch(
            r"(cpu|mps|cuda(:[0-9]+)?)", args.device
        ):
            raise ValueError("Device must be auto, cpu, mps, cuda, or cuda:N")
        if args.device in {"cpu", "mps"} and args.precision not in {"auto", "fp32"}:
            raise ValueError("CPU and MPS runs use FP32")
        if args.resume and args.arm == "E0":
            raise ValueError("E0 has no training checkpoint to resume")
        args.training = TrainingConfig(
            **{
                name: getattr(args, name)
                for name in TrainingConfig.__dataclass_fields__
            }
        )
        args.decoding = GreedyDecoding(args.eval_batch_size, args.max_new_tokens)
    except ValueError as error:
        parser.error(str(error))
    return args


def _device(name: str) -> torch.device:
    if name == "auto":
        name = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available() or (
            device.index is not None and device.index >= torch.cuda.device_count()
        ):
            raise ValueError(f"{device} is unavailable")
        return torch.device(
            "cuda",
            device.index if device.index is not None else torch.cuda.current_device(),
        )
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable")
    return device


def _json_bytes(payload: dict) -> bytes:
    return (
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def _bind_campaign_decoding(args: Namespace) -> None:
    """Keep preparation and decoding compatible across all arms in one campaign."""
    spec = {
        "model_revision": args.model_revision,
        "decoding": asdict(args.decoding),
        "num_beams": 1,
        "do_sample": False,
        "return_timestamps": False,
        "normalization": "whisper_english",
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    path = args.output_root / "decoding.json"
    with (args.output_root / ".decoding.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if json.loads(path.read_bytes()) != spec:
                raise ValueError(
                    "Model revision or decoding differs from this campaign"
                )
        else:
            write_atomic(path, _json_bytes(spec))


def _bind_training_campaign(root: Path, config: dict) -> None:
    """Freeze common settings before the first optimizer update in any arm."""
    fields = (
        "model_revision",
        "training",
        "precision",
        "hardware",
        "selection_seed",
        "development",
        "eval_every",
        "decoding",
        "augmentation",
        "versions",
    )
    spec = {name: config[name] for name in fields}
    manifests = config["training_data"]["manifest_sha256"]
    if set(manifests) != set(TRAIN_ARMS):
        raise ValueError("Campaign requires the hashes of all three training manifests")
    spec["manifest_sha256"] = manifests
    path = root / "training_campaign.json"
    with (root / ".training-campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            previous = json.loads(path.read_bytes())
            differences = sorted(
                key
                for key in spec.keys() | previous.keys()
                if spec.get(key) != previous.get(key)
            )
            if differences:
                raise ValueError(
                    f"Training campaign differs in {', '.join(differences)}. "
                    "Use the same settings or a separate --output-root for exploration."
                )
        else:
            if any(any((root / arm).glob("seed-*/config.json")) for arm in TRAIN_ARMS):
                raise ValueError(
                    "Existing training runs lack a campaign contract. Use a new --output-root."
                )
            write_atomic(path, _json_bytes(spec))


def _load_model(revision: str, device: torch.device, offline: bool):
    options = {"revision": revision, "local_files_only": offline}
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID, **options).to(
        device
    )
    model.requires_grad_(True)
    model.config.use_cache = False
    tokenizer = WhisperTokenizer.from_pretrained(MODEL_ID, **options)
    return model, tokenizer


def _training_data(args: Namespace, model, tokenizer):
    selection_dir = args.cache_dir / "selection"
    report = json.loads((selection_dir / "selection_report.json").read_bytes())
    if any(
        report["parameters"][f"{arm}_seed"] != args.selection_seed
        for arm in ("e1", "e3")
    ):
        raise ValueError("Requested selection seed differs from the fixed manifests")
    manifests = {arm: selection_dir / f"{arm}.jsonl" for arm in TRAIN_ARMS}
    datasets, provenance = prepare_training_cache(
        manifests,
        args.cache_dir,
        args.cache_dir / "training_features",
        tokenizer,
        tokenizer_revision=f"{MODEL_ID}@{args.model_revision}",
        decoder_start_token_id=model.config.decoder_start_token_id,
        max_target_positions=model.config.max_target_positions,
    )
    for arm, digest in provenance["manifest_sha256"].items():
        if digest != report["manifest_sha256"][f"{arm}.jsonl"]:
            raise ValueError(f"{arm} manifest hash differs from the selection report")
    return datasets[args.arm], provenance


def _evaluate_splits(model, tokenizer, caches, device, decoding):
    return {
        split: evaluate_model(model, tokenizer, cache, device=device, decoding=decoding)
        for split, cache in caches.items()
    }


def _retain_checkpointed_logs(log_path: Path, attempt: int) -> None:
    if not log_path.exists():
        if attempt:
            raise ValueError("Training log is missing for the checkpoint")
        return
    retained = []
    for line in log_path.read_bytes().splitlines(keepends=True):
        if len(retained) == attempt:
            break
        if json.loads(line)["attempt"] != len(retained) + 1:
            raise ValueError("Training log and checkpoint attempt counters differ")
        retained.append(line)
    if len(retained) != attempt:
        raise ValueError("Training log is shorter than the checkpoint")
    write_atomic(log_path, b"".join(retained))


def _test_only(args: Namespace, run_dir: Path, device: torch.device) -> None:
    complete = json.loads((run_dir / "complete.json").read_bytes())
    config = json.loads((run_dir / "config.json").read_bytes())
    if complete["fingerprint"] != fingerprint(config):
        raise ValueError("Completed run and configuration fingerprints differ")
    heldout_path = run_dir / "heldout.json"
    if heldout_path.exists():
        raise FileExistsError(f"Held-out results already exist at {heldout_path}")
    model, tokenizer = _load_model(config["model_revision"], device, args.offline)
    if config["arm"] != "E0":
        checkpoint = torch.load(
            run_dir / complete["final_checkpoint"],
            weights_only=True,
            map_location="cpu",
        )
        if (
            checkpoint["fingerprint"] != complete["fingerprint"]
            or checkpoint["step"] != config["training"]["optimizer_steps"]
        ):
            raise ValueError("Final model checkpoint does not match the completed run")
        model.load_state_dict(checkpoint["model"])
    caches = {
        split: prepare_evaluation_cache(
            split, args.cache_dir / "evaluation_features", offline=args.offline
        )
        for split in TEST_SPLITS
    }
    decoding = GreedyDecoding(**config["decoding"])
    evaluations = _evaluate_splits(model, tokenizer, caches, device, decoding)
    write_atomic(
        heldout_path,
        _json_bytes(
            {
                "fingerprint": complete["fingerprint"],
                "device": str(device),
                "decoding": config["decoding"],
                "datasets": {
                    split: cache.fingerprint for split, cache in caches.items()
                },
                "splits": evaluations,
            }
        ),
    )


def _run_development(args: Namespace, run_dir: Path, device: torch.device) -> None:
    complete_path = run_dir / "complete.json"
    if complete_path.exists():
        raise FileExistsError(f"Experiment already completed at {run_dir}")
    seed_training(args.seed)
    model, tokenizer = _load_model(args.model_revision, device, args.offline)
    caches = {
        split: prepare_evaluation_cache(
            split, args.cache_dir / "evaluation_features", offline=args.offline
        )
        for split in DEV_SPLITS
    }
    precision = (
        "fp32" if args.arm == "E0" else resolve_precision(device, args.precision)
    )
    config = {
        "arm": args.arm,
        "seed": args.seed,
        "selection_seed": args.selection_seed,
        "model": MODEL_ID,
        "model_revision": args.model_revision,
        "device": str(device),
        "precision": precision,
        "eval_every": args.eval_every,
        "decoding": asdict(args.decoding),
        "training": asdict(args.training),
        "augmentation": False,
        "development": {split: cache.fingerprint for split, cache in caches.items()},
        "versions": {
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
        },
    }
    if args.arm != "E0":
        dataset, provenance = _training_data(args, model, tokenizer)
        config["training_data"] = provenance
        config["hardware"] = hardware_signature(device)
        _bind_training_campaign(args.output_root, config)
    identity = fingerprint(config)
    config_path = run_dir / "config.json"
    if args.resume:
        if json.loads(config_path.read_bytes()) != config:
            raise ValueError(
                "Resume requires identical configuration, versions and dataset fingerprints"
            )
    else:
        write_atomic(config_path, _json_bytes(config))

    if args.arm == "E0":
        write_atomic(
            run_dir / "development.json",
            _json_bytes(
                _evaluate_splits(model, tokenizer, caches, device, args.decoding)
            ),
        )
        write_atomic(complete_path, _json_bytes({"fingerprint": identity}))
        return

    trainer = Trainer(
        model,
        dataset,
        args.training,
        seed=args.seed,
        device=device,
        precision=precision,
    )
    latest = run_dir / "latest.pt"
    log_path = run_dir / "training.jsonl"
    if args.resume:
        trainer.restore(latest, fingerprint=identity)
        _retain_checkpointed_logs(log_path, trainer.totals["attempt"])
    else:
        trainer.save(latest, fingerprint=identity)
    synchronize(device)
    started = perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with log_path.open("a", encoding="utf-8") as log:
        for record in trainer.train():
            record["session_wall_seconds"] = perf_counter() - started
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            if not record["updated"]:
                continue
            step = record["step"]
            if step % args.eval_every == 0 or step == args.training.optimizer_steps:
                metrics = _evaluate_splits(
                    model, tokenizer, caches, device, args.decoding
                )
                write_atomic(run_dir / f"dev_{step:04d}.json", _json_bytes(metrics))
                save_torch_atomic(
                    run_dir / f"model_{step:04d}.pt",
                    {
                        "model": model.state_dict(),
                        "fingerprint": identity,
                        "step": step,
                    },
                )
                trainer.save(latest, fingerprint=identity)
                print(
                    f"Step {step}: "
                    + ", ".join(
                        f"{split} WER {value['wer']:.2%}, "
                        f"truncation {value['recording_truncation_rate']:.2%}"
                        for split, value in metrics.items()
                    )
                )
    write_atomic(
        complete_path,
        _json_bytes(
            {
                "fingerprint": identity,
                "final_checkpoint": f"model_{args.training.optimizer_steps:04d}.pt",
                "totals": trainer.totals,
            }
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = _device(args.device)
    run_dir = args.output_root / args.arm / f"seed-{args.seed}"
    if args.resume or args.test_only:
        if not run_dir.is_dir():
            raise FileNotFoundError(f"No experiment directory at {run_dir}")
    else:
        if run_dir.exists():
            raise FileExistsError(f"Experiment directory already exists at {run_dir}")
        if args.arm != "E0":
            resolve_precision(device, args.precision)
        _bind_campaign_decoding(args)
        run_dir.mkdir(parents=True)
    with (run_dir / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"An experiment is already using {run_dir}") from error
        if args.test_only:
            _test_only(args, run_dir, device)
        else:
            _run_development(args, run_dir, device)
    print(f"Results saved in {run_dir}")


if __name__ == "__main__":
    main()
