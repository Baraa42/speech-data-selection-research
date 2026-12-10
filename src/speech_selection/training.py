"""Explicit, resumable token-weighted Whisper fine-tuning."""

import random
import resource
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import get_linear_schedule_with_warmup

from speech_selection.training_data import make_training_loader


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    micro_batch_size: int = 8
    gradient_accumulation: int = 2
    optimizer_steps: int = 200
    warmup_steps: int = 20
    max_grad_norm: float = 1.0

    def __post_init__(self) -> None:
        for name in (
            "micro_batch_size",
            "gradient_accumulation",
            "optimizer_steps",
            "warmup_steps",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "warmup_steps" else 1):
                raise ValueError(f"Invalid {name}")
        if self.warmup_steps >= self.optimizer_steps:
            raise ValueError("Warmup must be shorter than the optimizer step budget")
        for name in ("learning_rate", "weight_decay", "max_grad_norm"):
            value = getattr(self, name)
            if (
                not isfinite(value)
                or value < 0
                or (name != "weight_decay" and value == 0)
            ):
                raise ValueError(f"Invalid {name}")


def seed_training(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_precision(device: torch.device, precision: str = "auto") -> str:
    if precision not in {"auto", "fp32", "bf16", "fp16"}:
        raise ValueError(f"Unknown precision {precision}")
    if device.type not in {"cpu", "mps", "cuda"}:
        raise ValueError(f"Unsupported training device {device}")
    if device.type != "cuda":
        if precision not in {"auto", "fp32"}:
            raise ValueError("CPU and MPS runs use FP32")
        return "fp32"
    if not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    with torch.cuda.device(device):
        bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    if precision == "auto":
        return "bf16" if bf16 else "fp16"
    if precision == "bf16" and not bf16:
        raise ValueError(f"Native BF16 is unavailable on {device}")
    return precision


class TrainingBatches:
    """Track an epoch and batch offset. Order depends only on seed and epoch."""

    def __init__(self, dataset: Dataset, batch_size: int, seed: int) -> None:
        if not len(dataset):
            raise ValueError("Training dataset is empty")
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.state = {"epoch": 0, "offset": 0}
        self.iterator = None

    def next(self) -> dict[str, torch.Tensor]:
        if self.iterator is None:
            loader = make_training_loader(
                self.dataset, self.batch_size, self.seed + self.state["epoch"]
            )
            if not 0 <= self.state["offset"] < len(loader):
                raise ValueError("Checkpoint batch offset is outside the epoch")
            self.iterator = iter(loader)
            for _ in range(self.state["offset"]):
                next(self.iterator)
            self.epoch_batches = len(loader)
        batch = next(self.iterator)
        self.state["offset"] += 1
        if self.state["offset"] == self.epoch_batches:
            self.state = {"epoch": self.state["epoch"] + 1, "offset": 0}
            self.iterator = None
        return batch


def train_step(
    model: torch.nn.Module,
    micro_batches: list[dict[str, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    scheduler,
    *,
    device: torch.device,
    max_grad_norm: float,
    precision: str = "fp32",
    scaler: torch.amp.GradScaler | None = None,
) -> dict:
    """Accumulate token-weighted gradients and attempt one optimizer update."""
    token_counts = [int((batch["labels"] != -100).sum()) for batch in micro_batches]
    if not token_counts or min(token_counts) == 0:
        raise ValueError("Every micro-batch must contain valid training targets")
    total_tokens = sum(token_counts)
    optimizer.zero_grad(set_to_none=True)
    accumulated_loss = 0.0
    for batch, tokens in zip(micro_batches, token_counts, strict=True):
        inputs = {name: tensor.to(device) for name, tensor in batch.items()}
        autocast = (
            torch.autocast(
                "cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16
            )
            if precision != "fp32"
            else nullcontext()
        )
        with autocast:
            weighted_loss = model(**inputs).loss * (tokens / total_tokens)
        if scaler is None:
            weighted_loss.backward()
        else:
            scaler.scale(weighted_loss).backward()
        accumulated_loss += float(weighted_loss.detach())

    if scaler is not None:
        scaler.unscale_(optimizer)
    norm = float(
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_grad_norm, error_if_nonfinite=scaler is None
        )
    )
    lr = optimizer.param_groups[0]["lr"]
    if scaler is None:
        optimizer.step()
        updated = True
    elif not isfinite(norm):
        # A nonfinite aggregate norm can also occur with individually finite
        # gradients. Skip before writing any weights in either case.
        scaler.update(new_scale=scaler.get_scale() * scaler.get_backoff_factor())
        updated = False
    else:
        before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        updated = scaler.get_scale() >= before
    if updated:
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return {
        "updated": updated,
        "loss": accumulated_loss if isfinite(accumulated_loss) else None,
        "learning_rate": lr,
        "grad_norm_before_clipping": norm if isfinite(norm) else None,
        "clipped": isfinite(norm) and norm > max_grad_norm,
        "target_tokens": total_tokens,
        "sample_presentations": sum(
            batch["labels"].shape[0] for batch in micro_batches
        ),
    }


def _rng_state(device: torch.device) -> dict:
    algorithm, keys, position, has_gaussian, cached_gaussian = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gaussian, cached_gaussian),
        "torch": torch.get_rng_state(),
    }
    if device.type == "cuda":
        state["accelerator"] = torch.cuda.get_rng_state(device)
    elif device.type == "mps":
        state["accelerator"] = torch.mps.get_rng_state()
    return state


def _restore_rng(state: dict, device: torch.device) -> None:
    random.setstate(state["python"])
    algorithm, keys, position, has_gaussian, cached_gaussian = state["numpy"]
    np.random.set_state(
        (
            algorithm,
            np.asarray(keys, dtype=np.uint32),
            position,
            has_gaussian,
            cached_gaussian,
        )
    )
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["accelerator"], device)
    elif device.type == "mps":
        torch.mps.set_rng_state(state["accelerator"])


def save_torch_atomic(path: Path, payload: dict) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp_path = Path(stream.name)
        try:
            torch.save(payload, stream)
            stream.flush()
            stream.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


class Trainer:
    """Own optimizer state and reproduce data order at optimizer boundaries."""

    def __init__(
        self,
        model: torch.nn.Module,
        dataset: Dataset,
        config: TrainingConfig,
        *,
        seed: int,
        device: torch.device,
        precision: str = "auto",
    ) -> None:
        self.model = model
        self.device = device
        self.config = config
        self.precision = resolve_precision(device, precision)
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer, config.warmup_steps, config.optimizer_steps
        )
        self.scaler = torch.amp.GradScaler("cuda") if self.precision == "fp16" else None
        self.batches = TrainingBatches(dataset, config.micro_batch_size, seed)
        self.totals = {
            "step": 0,
            "attempt": 0,
            "clipped_updates": 0,
            "samples": 0,
            "tokens": 0,
            "training_seconds": 0.0,
        }

    def train(self):
        """Yield incremental metrics until the configured successful update budget."""
        self.model.train()
        consecutive_skips = 0
        while self.totals["step"] < self.config.optimizer_steps:
            started = perf_counter()
            batches = [
                self.batches.next() for _ in range(self.config.gradient_accumulation)
            ]
            metrics = train_step(
                self.model,
                batches,
                self.optimizer,
                self.scheduler,
                device=self.device,
                max_grad_norm=self.config.max_grad_norm,
                precision=self.precision,
                scaler=self.scaler,
            )
            updated = metrics["updated"]
            self.totals["step"] += int(updated)
            self.totals["attempt"] += 1
            self.totals["clipped_updates"] += int(updated and metrics["clipped"])
            self.totals["samples"] += metrics["sample_presentations"]
            self.totals["tokens"] += metrics["target_tokens"]
            self.totals["training_seconds"] += perf_counter() - started
            consecutive_skips = 0 if updated else consecutive_skips + 1

            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            memory = {
                "process_peak_rss_bytes": rss
                if sys.platform == "darwin"
                else rss * 1024
            }
            if self.device.type == "cuda":
                memory["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(
                    self.device
                )
            elif self.device.type == "mps":
                memory["mps_current_allocated_bytes"] = (
                    torch.mps.current_allocated_memory()
                )
            yield {
                **metrics,
                **self.totals,
                **memory,
                "clipping_frequency": self.totals["clipped_updates"]
                / max(1, self.totals["step"]),
            }
            if consecutive_skips >= 100:
                raise RuntimeError("Too many consecutive FP16 gradient overflows")

    def save(self, path: Path, *, fingerprint: str) -> None:
        save_torch_atomic(
            path,
            {
                "fingerprint": fingerprint,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "scaler": self.scaler.state_dict() if self.scaler is not None else None,
                "data_order": self.batches.state,
                "totals": self.totals,
                "rng": _rng_state(self.device),
            },
        )

    def restore(self, path: Path, *, fingerprint: str) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["fingerprint"] != fingerprint:
            raise ValueError("Checkpoint configuration or dataset fingerprints differ")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if self.scaler is not None:
            self.scaler.load_state_dict(state["scaler"])
        self.batches.state = state["data_order"]
        self.batches.iterator = None
        self.totals = state["totals"]
        _restore_rng(state["rng"], self.device)
