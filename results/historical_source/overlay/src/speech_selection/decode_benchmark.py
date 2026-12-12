"""Compare Whisper greedy decoders on a reproducible dev-clean/dev-other sample."""

import json
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch
import transformers
from huggingface_hub import snapshot_download
from pyarrow.parquet import ParquetFile

from speech_selection.audio import decode_audio
from speech_selection.candidates import CACHE_DIR, DATASET_ID, REVISION, write_atomic
from speech_selection.evaluation import (
    GreedyDecoding,
    _generate_greedy,
    iter_evaluation_features,
    join_segment_predictions,
)
from speech_selection.experiment import MODEL_ID, MODEL_REVISION, _device, _load_model
from speech_selection.metrics import aggregate_word_errors, word_error_counts
from speech_selection.runtime import accelerator_memory, hardware_signature, synchronize
from speech_selection.training_data import fingerprint

DEV_SHARDS = {
    "dev-clean": "clean/validation/0000.parquet",
    "dev-other": "other/validation/0000.parquet",
}


def speaker_round_robin(rows: list[dict], count: int, seed: int) -> list[dict]:
    """Sample seeded utterances across speakers before taking another from any speaker."""
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda item: item["id"]):
        groups[row["speaker_id"]].append(row)
    speakers = sorted(groups)
    rng = Random(seed)
    rng.shuffle(speakers)
    for speaker in speakers:
        rng.shuffle(groups[speaker])
    if len(rows) < count:
        raise ValueError("Development split is too small for the benchmark")
    ordered = (
        groups[speaker][index]
        for index in range(max(map(len, groups.values())))
        for speaker in speakers
        if index < len(groups[speaker])
    )
    return [next(ordered) for _ in range(count)]


def load_benchmark_sample(
    cache_dir: Path,
    count: int,
    seed: int,
    *,
    offline: bool = False,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Cache only the two pinned development shards and decode selected recordings."""
    if count < 100:
        raise ValueError(
            "The decoder parity benchmark requires at least 100 recordings"
        )
    root = cache_dir / "decoder_benchmark" / "source" / REVISION
    missing = [name for name in DEV_SHARDS.values() if not (root / name).is_file()]
    if offline and missing:
        raise FileNotFoundError(f"Missing development benchmark shards in {root}")
    if missing:
        snapshot_download(
            DATASET_ID,
            repo_type="dataset",
            revision=REVISION,
            local_dir=root,
            allow_patterns=missing,
            max_workers=2,
        )

    recordings, features, masks = [], [], []
    for split, shard in DEV_SHARDS.items():
        with ParquetFile(root / shard) as parquet:
            rows = []
            for group in range(parquet.num_row_groups):
                metadata = parquet.read_row_group(
                    group, columns=["id", "speaker_id", "text"]
                )
                rows.extend(
                    {**row, "group": group, "index": index}
                    for index, row in enumerate(metadata.to_pylist())
                )
            selected = speaker_round_robin(
                rows, count // 2 + int(split == "dev-other" and count % 2), seed
            )
            groups = defaultdict(list)
            for row in selected:
                groups[row["group"]].append(row)
            for group, entries in sorted(groups.items()):
                payloads = parquet.read_row_group(group, columns=["audio"])["audio"]
                for row in entries:
                    audio = payloads[row["index"]].as_py()["bytes"]
                    waveform, rate = decode_audio(audio)
                    chunks = list(iter_evaluation_features(waveform, rate))
                    recordings.append(
                        {
                            "id": row["id"],
                            "reference": row["text"],
                            "speaker_id": row["speaker_id"],
                            "split": split,
                            "duration_seconds": len(waveform) / rate,
                            "segments": len(chunks),
                        }
                    )
                    for mel, mask in chunks:
                        features.append(mel)
                        masks.append(mask)
    if len({row["id"] for row in recordings}) != count:
        raise ValueError("Duplicate or missing benchmark recording IDs")
    return recordings, np.stack(features), np.stack(masks)


def _standard_greedy(
    model, features, masks, decoding: GreedyDecoding
) -> tuple[torch.Tensor, torch.Tensor]:
    output = model.generate(
        input_features=features,
        attention_mask=masks,
        max_new_tokens=decoding.max_new_tokens,
        do_sample=False,
        num_beams=1,
        return_timestamps=False,
        use_cache=True,
        return_segments=True,
    )
    # The public short-form sequences remove EOS and repad. Segment results
    # also expose the original greedy token sequences, including the prompt.
    raw = torch.stack([segments[0]["result"] for segments in output["segments"]]).cpu()
    config = model.generation_config
    prefix = [config.decoder_start_token_id, config.no_timestamps_token_id]
    if any(row[: len(prefix)] != prefix for row in raw.tolist()):
        raise ValueError("Standard Whisper used a different decoder prefix")
    return output["sequences"].cpu(), raw[:, len(prefix) :]


def _content_tokens(sequence: list[int], eos: int, pad: int) -> list[int]:
    """Compare generated content independent of terminal EOS and batch padding."""
    if eos in sequence:
        sequence = sequence[: sequence.index(eos)]
    while sequence and sequence[-1] == pad:
        sequence = sequence[:-1]
    return sequence


def compare_predictions(
    tokenizer, recordings, custom_ids, standard_ids, *, eos: int, pad: int
) -> dict:
    """Compare raw and content token sequences, normalized text and corpus WER."""
    if len(custom_ids) != len(standard_ids) or len(custom_ids) != sum(
        row["segments"] for row in recordings
    ):
        raise ValueError("Benchmark decoder output coverage differs")
    custom = [_content_tokens(ids, eos, pad) for ids in custom_ids]
    standard = [_content_tokens(ids, eos, pad) for ids in standard_ids]
    decoded = [
        tokenizer.batch_decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        for ids in (custom, standard)
    ]
    records = []
    offset = 0
    for row in recordings:
        end = offset + row["segments"]
        first, second = [
            tokenizer.normalize(join_segment_predictions(predictions[offset:end]))
            for predictions in decoded
        ]
        records.append(
            {
                **row,
                "custom_normalized": first,
                "standard_normalized": second,
                "raw_token_match": custom_ids[offset:end] == standard_ids[offset:end],
                "content_token_match": custom[offset:end] == standard[offset:end],
                "normalized_prediction_match": first == second,
            }
        )
        offset = end
    scores = {}
    for scope in ("all", *DEV_SHARDS):
        rows = [row for row in records if scope == "all" or row["split"] == scope]
        if not rows:
            continue
        scores[scope] = {}
        for decoder in ("custom", "standard"):
            errors, words, wer = aggregate_word_errors(
                word_error_counts(
                    tokenizer.normalize(row["reference"]),
                    row[f"{decoder}_normalized"],
                    normalize=_identity,
                )
                for row in rows
            )
            scores[scope][decoder] = {
                "word_errors": errors,
                "reference_words": words,
                "wer": wer,
            }

    raw_mismatches, content_mismatches = [], []
    for index, (a, b, raw_a, raw_b) in enumerate(
        zip(custom, standard, custom_ids, standard_ids, strict=True)
    ):
        if raw_a != raw_b:
            raw_mismatches.append(index)
        if a != b:
            content_mismatches.append(
                {
                    "segment_index": index,
                    "custom_tokens": a,
                    "standard_tokens": b,
                    "custom_raw_tokens": raw_a,
                    "standard_raw_tokens": raw_b,
                }
            )
    return {
        "scores": scores,
        "recordings": records,
        "raw_mismatched_segments": len(raw_mismatches),
        "content_mismatched_segments": len(content_mismatches),
        "eos_or_padding_only_segments": len(raw_mismatches) - len(content_mismatches),
        "normalized_mismatched_recordings": sum(
            not row["normalized_prediction_match"] for row in records
        ),
        "content_mismatches": content_mismatches,
    }


def _identity(text: str) -> str:
    return text


@torch.inference_mode()
def benchmark_decoders(
    model: torch.nn.Module,
    tokenizer: transformers.PreTrainedTokenizer,
    recordings: list[dict],
    features: np.ndarray,
    masks: np.ndarray,
    *,
    device: torch.device | None = None,
    decoding: GreedyDecoding | None = None,
    repeats: int = 1,
    warmup_batches: int = 1,
) -> dict:
    """Warm up each backend, then time alternating full-sample passes."""
    device = _device("auto") if device is None else device
    decoding = GreedyDecoding() if decoding is None else decoding
    was_training = model.training
    model.eval()
    try:
        names = ("custom", "standard")

        def generate(name, start, end):
            mel = torch.from_numpy(features[start:end]).to(device)
            mask = torch.from_numpy(masks[start:end]).to(device, dtype=torch.long)
            if name == "standard":
                rendered, raw = _standard_greedy(model, mel, mask, decoding)
                return rendered.tolist(), raw.tolist()
            raw = _generate_greedy(model, mel, mask, decoding)[0].tolist()
            return raw, raw

        outputs, timings = {}, {name: [] for name in names}
        size = decoding.batch_size
        for name in names:
            for start in range(0, min(len(features), warmup_batches * size), size):
                generate(name, start, start + size)
            synchronize(device)
        for repeat in range(repeats):
            for name in names[:: 1 if repeat % 2 == 0 else -1]:
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                synchronize(device)
                started = perf_counter()
                sequences, raw_sequences = [], []
                for start in range(0, len(features), size):
                    rendered, raw = generate(name, start, start + size)
                    sequences.extend(rendered)
                    raw_sequences.extend(raw)
                synchronize(device)
                elapsed = perf_counter() - started
                timings[name].append(
                    {
                        "seconds": elapsed,
                        "recordings_per_second": len(recordings) / elapsed,
                        **accelerator_memory(device),
                    }
                )
                if name in outputs and outputs[name] != (sequences, raw_sequences):
                    raise RuntimeError(
                        f"{name} generation changed between identical benchmark passes"
                    )
                outputs[name] = (sequences, raw_sequences)

        config = model.generation_config
        result = compare_predictions(
            tokenizer,
            recordings,
            outputs["custom"][0],
            outputs["standard"][0],
            eos=config.eos_token_id,
            pad=config.pad_token_id,
        )
        underlying_mismatches = [
            {
                "segment_index": index,
                "custom_tokens": custom,
                "standard_tokens": standard,
            }
            for index, (custom, standard) in enumerate(
                zip(outputs["custom"][1], outputs["standard"][1], strict=True)
            )
            if custom != standard
        ]
        result["underlying_token_mismatched_segments"] = len(underlying_mismatches)
        result["underlying_token_mismatches"] = underlying_mismatches
        # Replay mismatches singly to distinguish batch-shape effects from decoder differences.
        for mismatch in result["content_mismatches"][:20]:
            index = mismatch["segment_index"]
            single = [
                _content_tokens(
                    generate(name, index, index + 1)[0][0],
                    config.eos_token_id,
                    config.pad_token_id,
                )
                for name in names
            ]
            mismatch["single_custom_tokens"], mismatch["single_standard_tokens"] = (
                single
            )
            mismatch["single_content_match"] = single[0] == single[1]
        return {**result, "timings": timings}
    finally:
        model.train(was_training)


def main(argv: list[str] | None = None) -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument(
        "--report", type=Path, default=Path("runs/decoder-benchmark/report.json")
    )
    parser.add_argument("--recordings", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--warmup-batches", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    if args.recordings < 100 or args.repeats < 1 or args.warmup_batches < 0:
        parser.error(
            "Expected at least 100 recordings, positive repeats and nonnegative warmup batches"
        )
    if args.cpu_threads is not None:
        if args.cpu_threads < 1:
            parser.error("CPU threads must be positive")
        torch.set_num_threads(args.cpu_threads)
    decoding = GreedyDecoding(args.batch_size, args.max_new_tokens)
    device = _device(args.device)
    model, tokenizer = _load_model(MODEL_REVISION, device, args.offline)
    recordings, features, masks = load_benchmark_sample(
        args.cache_dir, args.recordings, args.seed, offline=args.offline
    )
    result = benchmark_decoders(
        model,
        tokenizer,
        recordings,
        features,
        masks,
        device=device,
        decoding=decoding,
        repeats=args.repeats,
        warmup_batches=args.warmup_batches,
    )
    report = {
        **result,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dataset_revision": REVISION,
        "seed": args.seed,
        "sample_sha256": fingerprint({"recordings": recordings}),
        "n_recordings": len(recordings),
        "n_segments": len(features),
        "speaker_counts": {
            split: len(
                {row["speaker_id"] for row in recordings if row["split"] == split}
            )
            for split in DEV_SHARDS
        },
        "batch_size": decoding.batch_size,
        "max_new_tokens": decoding.max_new_tokens,
        "warmup_batches": args.warmup_batches,
        "repeats": args.repeats,
        "hardware": hardware_signature(device),
        "device": str(device),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "cpu_threads": torch.get_num_threads(),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(
        args.report, (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    )
    print(f"Compared {len(recordings)} recordings. Report written to {args.report}")
    if (
        result["underlying_token_mismatched_segments"]
        or result["content_mismatched_segments"]
        or result["normalized_mismatched_recordings"]
    ):
        raise SystemExit(
            "Greedy decoder outputs differ; review the report's discrepancy traces"
        )


if __name__ == "__main__":
    main()
