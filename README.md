# Speech data selection for ASR

Does quality-aware selection of speech recordings improve automatic speech recognition (ASR) under a fixed fine-tuning budget? If the choice of recordings matters, a small training subset could make better use of limited GPU time.

The proposed study uses LibriSpeech and pretrained Whisper Tiny.en. It compares a pretrained baseline with fine-tuning on random, highest-quality, and mixed subsets drawn from a shared candidate pool. Word error rate (WER) on clean and challenging speech is the primary measure. See the [experimental design](docs/experimental_design.md) for hypotheses and selection controls and the [fine-tuning design](docs/finetuning_design.md) for the training, validation, and GPU protocol.

## Setup

Use uv with Python 3.12. The project pins the Python minor version and records its development dependencies in `uv.lock`.

```sh
uv sync --locked
uv run python --version
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest
```

The default test suite uses synthetic audio and test doubles for dataset loading and model inference. Run `uv run pytest -m integration` to compare the NumPy features with the official Transformers Whisper feature extractor. That check uses synthetic waveforms and requires no dataset or checkpoint download.

## Repository layout

| Path | Purpose |
|---|---|
| `src/speech_selection/` | Audio decoding, Whisper features and transcription, metrics, and evaluation |
| `configs/` | YAML experiment configurations |
| `scripts/` | Experiment entry points |
| `notebooks/` | Interactive exploration |
| `tests/` | Offline unit tests and opt-in feature-extractor agreement tests |
| `docs/` | Experimental design and research notes |
| `data/` | Local dataset storage |
| `results/` | Lightweight metrics, reports, and figures |

## Whisper preprocessing and evaluation

`audio.py` decodes encoded recordings with SoundFile and implements the notebook's NumPy feature pipeline. A mono 16 kHz waveform is right-padded or truncated to 480,000 samples. Reflect padding centers the 25 ms periodic Hann windows, and a 10 ms hop gives 3,001 frames before the last is dropped. The real FFT gives 201 power bins per frame. The 80 Slaney-spaced triangular filters use a scale of `2 / (right - left)` to give each continuous triangle unit area, so wider filters do not gain weight solely from their bandwidth. The projection produces 80 × 3,000 Mel power values. Whisper floors power at `1e-10` before taking `log10`, clips the log values to within eight units of the peak, and applies `(x + 4) / 4`.

`asr.py` uses the official feature extractor and `generate`, as in the notebook's baseline experiment. It defaults to CPU, beam width 5, a 200-token generation cap, no sampling, and no timestamps. Beam width 1 gives greedy decoding. Transcription accepts mono 16 kHz audio up to 30 seconds. The educational notebook retains the intermediate steps and outputs.

`metrics.py` uses unit-cost Levenshtein distance over Whisper-normalized words. Corpus WER is total edits divided by total reference words. Corpus real-time factor (RTF) is total inference time divided by total audio duration. Inference timing includes feature extraction, generation, and token decoding. Audio byte decoding, asset loading, and scoring are outside that interval.

The evaluator defaults to a streaming dev-clean subset of 20 recordings with shuffle seed 42 and buffer size 100. Reuse the same selected recordings across decoding runs. For future replication, record the dataset revision and selected IDs alongside the decoding configuration and hardware.

```python
from speech_selection.asr import WhisperASR
from speech_selection.evaluation import (
    compare_paired,
    evaluate,
    load_librispeech_validation_subset,
    summarize_results,
)

samples = load_librispeech_validation_subset()
asr = WhisperASR.from_pretrained(device="cpu")
greedy = evaluate(samples, asr, num_beams=1)
beam = evaluate(samples, asr, num_beams=5)
print(summarize_results(beam))
print(compare_paired(greedy, beam))
```

Running this example may fetch the dataset and model assets.

## Preliminary validation results

The notebook evaluated pretrained Whisper Tiny.en on 20 LibriSpeech dev-clean recordings from two speakers, with 317 normalized reference words.

| Beam width | Word errors | WER | Inference time | RTF |
|---:|---:|---:|---:|---:|
| 1 | 17 | 5.36% | 2.90 s | 0.0291 |
| 2 | 13 | 4.10% | 4.60 s | 0.0462 |
| 5 | 11 | 3.47% | 5.91 s | 0.0594 |

Compared with beam width 1, beam width 5 reduced word errors on three recordings. Seventeen were unchanged and zero worsened. Timing depends on hardware and software. These preliminary results compare decoding settings on a small validation subset. The data-selection and fine-tuning experiments are still pending.

## Preliminary audio quality experiments

The notebook used 20 consecutive LibriSpeech train-clean-100 recordings, all from speaker 374. It injected white and pink noise at −5, 0, 5, 10, 20, 30, and 40 dB, then estimated SNR from 25 ms rectangular frames with a 10 ms hop. Bias is the mean estimate minus the injected SNR. Spearman correlation measures within-experiment ranking against the injected levels.

| Noise type | Percentile | Bias (dB) | MAE (dB) | Spearman |
|---|---:|---:|---:|---:|
| White | 5 | 0.1157 | 0.6264 | 0.9898 |
| White | 10 | −0.3442 | 0.7036 | 0.9898 |
| Pink | 5 | 3.0969 | 3.4585 | 0.9898 |
| Pink | 10 | 1.8526 | 2.8426 | 0.9895 |

P10 is the provisional default. It reduced pink-noise error with a small increase in white-noise MAE.

With both pure-noise waveforms normalized to unit power, the notebook recorded:

| Metric | White | Pink |
|---|---:|---:|
| Mean frame power | 0.9988 | 1.0000 |
| Frame power standard deviation | 0.0668 | 0.5412 |
| P10 frame power | 0.9115 | 0.5551 |

For stationary zero-mean Gaussian noise, the covariance of two squared samples is twice the square of their autocovariance. Summing these terms within a frame increases frame-power variance when samples are temporally correlated. In the pink-noise experiment the wider distribution had a lower P10. Underestimating noise power then increases the estimated speech power and biases SNR upward.

These are preliminary, single-speaker results for two synthetic noise types. Injected SNR measures the added noise relative to the original recording, which can contain background noise of its own. Ranking across noise types and on natural recordings remains unvalidated. Speech activity is an energy proxy sensitive to background noise, and the clipping metric counts near-saturation samples. SNR rank dominated the earlier composite on this sample.

## Preliminary external ASR benchmark

The historical benchmark compared ElevenLabs Scribe v3 and pretrained Whisper Tiny.en on the same 20 LibriSpeech dev-clean recordings from two speakers. Scribe received the original FLAC bytes with English selected and audio-event tagging and diarization disabled. Both systems used Whisper English normalization and corpus WER.

| Metric | Whisper Tiny.en, beam 5 | Scribe v3 |
|---|---:|---:|
| Recordings | 20 | 20 |
| Reference words | 317 | 317 |
| Word errors | 11 | 1 |
| Corpus WER | 3.47% | 0.32% |
| Total inference time | 5.91 s | 15.93 s |
| Corpus RTF | 0.0594 | 0.1601 |

The models differ in architecture, capacity, and deployment. The small sample limits how broadly the WER comparison applies. Scribe timing includes remote API and network overhead, so these timings cannot isolate model computational efficiency. Word log probabilities are available for inspection and lack confidence calibration. Scribe serves as an external reference benchmark, outside the fine-tuning experiments.

To run the optional benchmark, install the SDK with `uv sync --locked --extra scribe`, set `ELEVENLABS_API_KEY` in your environment, and explicitly enable the notebook's Scribe cells. Live calls may incur charges.

## Prepare the 20-hour candidate pool

Run these commands from the repository root.

```sh
uv sync --locked
uv run --locked python -m speech_selection.candidates
```

The first run caches the pinned [LibriSpeech train-clean-100 shards](https://huggingface.co/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/clean/train.100) under `data/librispeech/train-clean-100/` (about 6.4 GB). Subsequent runs reuse the shards. If the Xet transfer stalls, retry with `HF_HUB_DISABLE_XET=1` to use HTTPS. Add `--offline` to require a complete local cache and rebuild without contacting the Hub.

The pipeline checks the native audio and transcript, then draws a seed-42 speaker-stratified sample using eligible audio duration to set speaker budgets. A global pass fills unused budget with complete utterances. The final pool must be between 71,970 and 72,000 seconds.

- `candidates.jsonl` stores the candidate IDs, chapter and speaker IDs, transcripts, durations, and Parquet references. Resolve each reference relative to the manifest directory using its shard path, zero-based row group, and zero-based row within that group.
- `candidate_report.json` stores source, eligible, and candidate totals, exclusion counts, and the before-and-after speaker durations.

See [the experimental design](docs/experimental_design.md#candidate-pool-preparation) for the allocation and eligibility rules.

## Measure candidate audio quality

With the candidate manifest and shards already cached, run the offline enrichment command from the repository root.

```sh
uv run --locked python -m speech_selection.candidate_quality
```

The command writes `candidate_quality.jsonl` and `candidate_quality_report.json` beside `candidates.jsonl` in the ignored data directory. It preserves the original manifest and row order. The report records both manifest hashes, the metric configuration, and counts and IDs for any nonfinite measurements. The enriched file represents those measurements as JSON `null`.

SNR and speech activity now estimate the noise floor from the 10th percentile of **strictly positive** frame powers. Activity still divides the number of frames above four times that floor by the total number of complete frames, including silence. Both metrics are energy-based proxies. The earlier synthetic-noise table reports historical results from the original estimator, which included zero-power frames in the percentile.

On the fixed pool of 5,852 recordings from 251 speakers, the revision reduced undefined SNR estimates from 34 to zero. Of the previously finite estimates, 123 changed by more than `1e-8` dB. Original-versus-revised Spearman correlations were 0.994764 for SNR and 0.981063 for activity. Revised SNR and activity had a Spearman correlation of 0.520999. The clipping proxy was nonzero for 63 recordings.

### Finalized composite quality score

Call `compute_quality_scores()` on the full enriched candidate pool. It returns a copy with `snr_rank`, `activity_rank`, and `quality_score`. Both metrics use average ranks on the same recordings with finite SNR, activity, and clipping. Ranks are mapped with `(rank - 1) / (n - 1)`. A singleton receives 0.5 for both ranks, and incomplete rows keep missing ranks and scores. The raw enriched manifest stays separate.

The score is `0.7 * snr_rank + 0.3 * activity_rank - 5.0 * clipping_ratio`. In the notebook's exploratory two-hour comparison, 70/30 covered 78 speakers and 132 chapters. The ten largest speaker contributions accounted for 29.5% of its audio, versus 36.5% with SNR alone. Its utterance-ID Jaccard overlap was 0.571 with SNR alone, 0.845 with 80/20, and 0.781 with 50/50. The 70/30 score retained a Spearman correlation of 0.960 with SNR while increasing the correlation with activity to 0.732, compared with 0.521 for SNR alone. These diagnostics informed the weighting before any fine-tuning evaluation.

## Build duration-matched training subsets

After enriching candidate quality, run from the repository root.

```sh
uv run --locked python -m speech_selection.selection --seed 42
```

The command computes ranks across the full candidate pool and uses one finite-score eligibility set for all arms. It selects whole utterances in integer audio frames and accepts 7,170–7,200 seconds per subset.

- **E1** uses the notebook's pandas permutation of sample-ID-sorted candidates.
- **E2** uses descending composite quality, breaking ties by ascending sample ID. It is seed-independent.
- **E3** budgets 84 minutes for the highest-ranked recordings within E2, then fills the actual remaining budget from a seeded permutation of candidates outside all of E2. The roughly 70% audio overlap with E2 is intentional.

The ignored `data/librispeech/train-clean-100/selection/` directory contains `E1.jsonl`, `E2.jsonl`, `E3.jsonl`, and `selection_report.json`. Audio references remain relative to the parent candidate cache directory. The report includes hashes, durations, speaker and chapter diversity, acoustic means, word counts, pairwise overlaps, and E3 component allocations. The raw candidate quality manifest stays intact.

## Whisper fine-tuning runs

The [fine-tuning design](docs/finetuning_design.md) describes the fixed-manifest experiment. The CLI uses the hashed E1/E2/E3 manifests and writes a separate directory for each arm and training seed. Fine-tuning runs share a deduplicated training feature cache. The first evaluation builds both complete development feature caches. A shared output root enforces the same model revision and decoding settings across arms. It also enforces common training settings, resolved precision, hardware, training manifest hashes, and development fingerprints across E1–E3. Pass `--offline` once the required model and evaluation caches are available.

For an initial local smoke run in a separate output root, use:

```sh
uv run --locked python -m speech_selection.experiment \
  --arm E1 --seed 42 --device mps --optimizer-steps 2 --warmup-steps 0 \
  --eval-every 2 --output-root runs/finetune-smoke
```

Even a short run evaluates the complete development splits at its final checkpoint. Use `--device cpu` on hosts without MPS. After benchmarking and freezing the shared configuration, start a controlled run on a CUDA host with:

```sh
uv run --locked python -m speech_selection.experiment --arm E1 --seed 42 --device cuda
```

Run E0 with `--arm E0` for the pretrained development baseline. Repeat the frozen training configuration for E1/E2/E3 at seeds 42, 43 and 44. Resume an interrupted run by repeating the same command with `--resume`. It restores the latest completed checkpoint and replays updates after that checkpoint. After model selection is frozen, run `--test-only` for a completed arm and seed. This reads its final checkpoint and saved greedy decoding settings and writes a separate held-out report.

Training logs go to `training.jsonl`. Development JSON files retain recording-level predictions, edit counts and token-cap flags. Periodic `model_*.pt` files contain model weights, while `latest.pt` contains resumable training state. Output directories and caches are Git-ignored.

### Development-only decoder benchmark

Run sustained decoder parity and throughput checks on local Apple Silicon with:

```sh
uv run --locked python -m speech_selection.decode_benchmark \
  --device mps --recordings 100 --seed 42 --batch-size 8 \
  --warmup-batches 2 --repeats 5 --report runs/decoder-benchmark/mps-dev-100.json
```

The first run caches only the pinned dev-clean and dev-other benchmark shards. Add `--offline` to reuse those shards and already-cached model files. The report compares exact underlying token sequences, normalized predictions, and corpus WER. Timings use accelerator synchronization, and MPS memory fields are current snapshots. Use a separate `--output-root` for a training throughput probe or hyperparameter sweep so its settings do not bind the controlled campaign.

### Frozen controlled campaign

The [exploration report](docs/hyperparameter_analysis.md) records the local MPS sweep. The [frozen configuration](configs/controlled_campaign.json) uses H4's optimizer settings and evaluates every 50 updates. Run the development-only campaign from the repository root.

```sh
uv run --locked python -m speech_selection.campaign
```

Repeat the command to resume. The launcher uses prepared caches, recomputes E0, and validates existing results before skipping them. Run `uv run --locked python -m speech_selection.campaign_analysis` to produce the development summary and completeness report with step 200 as the primary checkpoint.

### Final held-out campaign

After the controlled development campaign has completed and model selection is frozen, launch held-out evaluation from the repository root.

```sh
uv run --locked python -m speech_selection.heldout_campaign
```

The launcher validates all ten development completions and the nine final step-200 checkpoints before preparing the two shared held-out feature caches. It uses the frozen MPS FP32 and greedy decoding settings. Repeat the command to restart. It validates existing held-out results against the cached recording index and remembers their hashes. A changed or missing verified result stops the campaign for review. Use `--offline` when both held-out caches and the pinned model are already available.

Each run retains its own `heldout.json` with recording-level predictions, speakers and edit counts. The campaign writes `heldout_provenance.json`, `heldout_progress.json`, and `heldout_summary.json` under `runs/controlled-campaign/`. The summary pools word counts across splits, reports relative WER improvement against E0, and gives training-arm differences by matching training seed in percentage points.

### Held-out statistical analysis

Run `uv run --locked python -m speech_selection.statistical_analysis` after the ten held-out evaluations are complete. This uses the saved recording-level predictions to generate `statistical_summary.json` and publication CSVs under `runs/controlled-campaign/statistical_analysis/`. The method pairs speakers across models, averages error counts over training seeds before resampling, and stratifies the combined bootstrap by test split. See the [statistical analysis design and reproduced results](docs/statistical_analysis.md).
