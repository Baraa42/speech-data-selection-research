# Whisper Tiny.en fine-tuning design

This protocol compares fixed data-selection strategies under a common fine-tuning budget. The training settings below are initial values for GPU benchmarking. Freeze the shared configuration before the comparative runs. See the [experimental design](experimental_design.md) for the candidate pool and selection rules.

## Model and training approach

Use `openai/whisper-tiny.en` with 37,760,256 parameters. Fully fine-tune the encoder and decoder in an explicit PyTorch training loop using Hugging Face Transformers. For each run, reload identical pretrained weights and initialize a fresh optimizer and scheduler. Record the model and tokenizer revision.

## Training data and preprocessing

- Decode the original audio with `decode_audio()` and reuse `whisper_log_mel()`. Inputs are mono at 16 kHz. Zero-pad to 30 seconds to produce one `(80, 3000)` log-Mel tensor per utterance. Apply no additional waveform amplitude normalization or training augmentation.
- Lowercase a copy of each transcript for tokenization. Preserve punctuation and leave the original manifest text intact.
- Use the pretrained Whisper tokenizer with the English-only checkpoint's no-timestamps convention. If tokenization prepends the decoder start token, remove exactly that leading token from the targets when the model creates shifted decoder inputs from `labels`. The shifted input starts with the decoder start token once. Retain the remaining prefix and end-of-transcript token as targets.
- Cache unpadded target token IDs. At collation, pad labels to the longest target in the micro-batch and set only padding positions to `-100` using the tokenizer attention mask. A micro-batch has audio shape `(B, 80, 3000)` and labels shape `(B, L_max)`. This follows the start-token and label-padding conventions in the [Hugging Face Whisper fine-tuning guide](https://huggingface.co/blog/fine-tune-whisper#define-a-data-collator).
- Precompute log-Mel features and tokenized labels in the training environment. Reuse them across arms and seeds with cache keys that identify the audio and transcript, preprocessing settings, and tokenizer revision.

## Initial optimization settings

| Setting | Initial value |
|---|---|
| Optimizer | AdamW |
| Learning rate | `1e-5` |
| Weight decay | `0.01` |
| Micro-batch size | 8 |
| Gradient accumulation | 2 micro-batches |
| Effective batch size | 16 |
| Optimizer updates | 200 |
| Learning-rate schedule | Linear warmup for 20 optimizer updates, then linear decay |
| Gradient clipping | Global norm of 1.0 |
| Precision | BF16 where supported, otherwise FP16 with gradient scaling or FP32 |

Use token-level cross-entropy over labels other than `-100`. If micro-batch $i$ has summed loss $S_i$ and $N_i$ valid target tokens, one accumulation window optimizes $(\sum_i S_i)/(\sum_i N_i)$. Equivalently, weight each micro-batch mean by its fraction of the window's valid tokens. Averaging the micro-batch means equally would give short and long targets different weights per token. For FP16, unscale gradients before clipping. Clip once per accumulated update and advance the schedule with successful optimizer updates.

Optionally test learning rates `5e-6`, `1e-5`, `3e-5`, and `5e-5` on E1 while holding the other settings fixed. Use development sets for model assessment and hyperparameter selection. Freeze the final common configuration before comparing E1, E2, and E3.

## Experimental protocol

| Arm | Data and runs |
|---|---|
| E0 | Pretrained baseline evaluated directly |
| E1 | Existing fixed two-hour random manifest, training seeds 42, 43, and 44 |
| E2 | Existing fixed two-hour top-quality manifest, training seeds 42, 43, and 44 |
| E3 | Existing fixed two-hour mixed manifest, training seeds 42, 43, and 44 |

This yields nine fine-tuning runs plus E0. Keep the selection seed at 42 for E1 and E3. E2 is deterministic. Pin the manifests by hash and hold optimizer updates and effective batch sizes equal across the fine-tuning arms. At the initial budget, 200 full updates of 16 examples nominally give 3,200 example presentations per run. Log actual presentations, including repeats, processed non-padding target tokens, wall-clock time, GPU time, and cost. The three seeds measure training variability conditional on the fixed selected datasets. Selection-seed variability is outside this campaign.

## Evaluation and checkpoint selection

- Use LibriSpeech dev-clean and dev-other for validation and hyperparameter selection. Reserve test-clean and test-other for final held-out evaluation. Test data must never influence hyperparameters, decoding settings, or checkpoint selection.
- Use the same Whisper English text normalization and frozen decoding settings across all arms. Reuse the repository's transcription and evaluation functionality where appropriate. Compute corpus WER separately for each split from total substitutions $S$, deletions $D$, and insertions $I$ divided by the total normalized reference words $N$. Also report $S/N$, $D/N$, and $I/N$.
- Report each training seed, the mean and standard deviation across seeds, and relative WER improvement against E0 on the same split, $100(\mathrm{WER}_{E0}-\mathrm{WER}_{\mathrm{arm}})/\mathrm{WER}_{E0}$.
- Save and evaluate development checkpoints at optimizer steps 50, 100, 150, and 200 under the initial budget. The primary comparison uses the final 200-step checkpoint, subject to the finalized common budget. Report best-validation-checkpoint performance as secondary and define its development metric, split aggregation, and tie-break before training.

The batched greedy decoder uses no timestamps and an initial cap of 128 new tokens per segment. Report recordings that hit the cap without EOS. Any evaluation recording longer than 30 seconds is split into contiguous 30-second segments, and its segment predictions are joined and scored against the original full reference. This rule applies equally to E0 and the fine-tuned arms.

## GPU plan and portable data

Use local Apple Silicon and MPS for development and smoke tests. Benchmark and train first on Kaggle GPUs, with a RunPod RTX 4090 as fallback and a proposed GPU spending limit of $20. Benchmark examples and target tokens per second, peak GPU memory, and estimated total cost, including scheduled validation and checkpointing.

For training data transfer, export only the union of E1, E2, and E3, deduplicated by sample ID. Copy original FLAC bytes without re-encoding. Include each arm's portable manifest with relative audio paths and provenance hashes for the source and exported artifacts. Keep development and test data separate. Precompute and cache features and tokenized labels on the training host.

## Infrastructure

| File | Responsibility |
|---|---|
| `export.py` (planned) | Write deduplicated original audio, portable manifests, and provenance hashes |
| `training_data.py` | Load manifests, prepare and cache features and labels, and collate batches |
| `training.py` | Run the explicit PyTorch loop with accumulation, logging, and checkpoints |
| `evaluation.py` | Reuse existing decoding, normalization, and corpus aggregation, extending error breakdowns as needed |
| `experiment.py` | Run an arm and training seed from a resolved configuration |
| Per-run `config.json` | Store the resolved CLI settings and dataset fingerprints |

Use a separate output directory per run. Store the resolved configuration, dataset hashes, seeds, training logs, validation metrics, and checkpoints. The CLI currently writes JSON and incremental JSONL. It saves a full latest checkpoint at each development checkpoint and model-only weights for each scheduled step. Resuming restores the data-order cursor and RNG state and replays work after the saved boundary. A completed run can be scored on the held-out splits in a separate invocation using its recorded decoding settings.

## Limitations

Each training subset is small, and the composite score combines heuristic acoustic proxies. E2 and E3 intentionally share about 84 minutes of recordings, so their results reflect related training datasets. Three training seeds provide a limited estimate of variability. An E1-only learning-rate sweep may favor E1 even when the resulting configuration is shared. Matching selected audio duration, updates, and example counts controls the data and update budgets, while variable target lengths and hardware behavior can still change token throughput, memory use, runtime, and cost.
