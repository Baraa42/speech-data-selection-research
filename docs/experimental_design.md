# Experimental design

## Research hypotheses

Under equal fine-tuning budgets, selecting higher-quality audio may reduce WER relative to random selection. A mixture of high-quality and other eligible examples may retain useful acoustic diversity and improve WER on challenging speech relative to selecting only the top-ranked recordings. The pretrained baseline measures how much each fine-tuning strategy changes WER.

## Selection strategies

The design uses one fixed 20-hour LibriSpeech training candidate pool for all arms. The fine-tuning budget of approximately 2 hours of selected audio per run remains provisional. All arms begin with pretrained Whisper Tiny.en (approximately 39 million parameters).

| Arm | Strategy |
|---|---|
| E0 | Evaluate the pretrained model directly. |
| E1 | Sample randomly from the eligible candidate pool. |
| E2 | Select the highest-ranked eligible recordings. |
| E3 | Target 70% of selected audio duration from high-quality recordings and 30% from the remaining eligible recordings. Confirm the allocation rule after exploration. |

Candidate quality signals are estimated signal-to-noise ratio, clipping ratio, and speech activity ratio. Pretrained ASR disagreement may be investigated separately as a difficulty signal.

## Candidate pool preparation

The source is the `clean/train.100` split of `openslr/librispeech_asr` at revision `71cacbfb7e2354c4226d01e70d77d5fca3d04ba1`. Decode the original audio bytes without resampling. Eligible utterances are mono at 16 kHz, 1–30 seconds inclusive, and have a nonblank transcript and a finite waveform with positive power. Keep the first eligible occurrence of each sample ID in shard order. Each excluded row contributes to its first failed criterion. Source durations count decoded audio at its native rate, and the report separately counts rows whose duration could not be measured.

Let $E_s$ be eligible audio frames for speaker $s$, $E$ the total eligible frames, and $T$ the 72,000-second target in frames. Allocate speaker $s$ $\lfloor T E_s/E \rfloor$ frames. Traverse a seed-42 shuffle of each speaker's ID-sorted utterances and accept each complete utterance that fits the remaining speaker budget. Shuffle the skipped utterances with the same seeded generator and fill the remaining global budget without exceeding $T$. With at least 20 hours of eligible audio, any positive remainder after the global pass is shorter than the longest eligible utterance, because every skipped utterance exceeded the budget remaining when it was considered. The accepted total must fall within 71,970–72,000 seconds.

The JSONL manifest records IDs, original transcripts, measured durations, and references to exact rows in cached Parquet shards. The audit report records per-speaker source, eligible, allocated, and candidate durations alongside aggregate durations and exclusion counts. Cache files and outputs live beneath the ignored `data/` directory.

## Candidate quality measurements

Use 400-sample rectangular frames at a 160-sample hop. Compute the noise floor from the 10th percentile of strictly positive frame powers so exact digital silence cannot set the floor to zero when positive-power frames exist. The SNR proxy subtracts that floor from mean squared amplitude over the full waveform and uses the resulting speech-to-noise power ratio when both powers are positive. Constant waveforms have undefined SNR. Speech activity counts frames strictly above four times the estimated floor and divides by all complete frames, including zero-power frames. All-zero waveforms have zero activity.

SNR and speech activity are energy-based proxies whose accuracy depends on the recording and background noise. Neither supplies ground-truth acoustic measurements. The clipping proxy counts samples at or above 0.99 in absolute amplitude. Enrichment records metric settings and the source manifest hash, and retains undefined metrics as null.

### Composite scoring

Use $Q = 0.7 r_{\mathrm{SNR}} + 0.3 r_{\mathrm{activity}} - 5.0 c$, where $c$ is the raw clipping ratio. Rank both proxies across the full common pool of recordings with finite SNR, activity and clipping. Average tied ranks and map them to the unit interval with $(r-1)/(n-1)$. A singleton receives midpoint ranks. Incomplete recordings keep missing ranks and scores. Compute these ranks before any downstream selection so the reference pool is shared.

The notebook compared exploratory sets of approximately two hours built from the same 5,852 recordings. Relative to SNR alone, 70/30 lowered the top-ten speakers' share of audio from 36.5% to 29.5%, with 78 speakers and 132 chapters versus 79 speakers and 129 chapters. Its largest single speaker accounted for 3.65% of audio versus 4.15% with SNR alone. The 70/30 utterance-ID Jaccard overlaps with SNR-only, 80/20, and 50/50 were 0.571, 0.845, and 0.781. Compared with 50/50, 70/30 retained a stronger rank correlation with SNR (0.960 versus 0.867). This trade-off between SNR emphasis, activity and speaker duration concentration motivated the weights. These are exploratory composition diagnostics, before fine-tuning and WER evaluation.

## Experimental controls

Use identical starting weights, optimizer update counts, effective batch sizes, learning rates, evaluation sets, and decoding settings across fine-tuning arms. Match selected audio duration within a small predeclared tolerance and log the realized duration and example count. Target three seeds per fine-tuning strategy and record selection and training seeds. Keep evaluation audio separate from the candidate pool.

## Evaluation

Report corpus WER separately for clean and challenging held-out speech using a common transcript normalization and scoring procedure. WER is the sum of substitutions, deletions, and insertions divided by the number of reference words. Report per-run scores and summarize variability across seeds. If feasible, evaluate robustness by adding controlled acoustic noise to a shared set of held-out recordings and compare WER at fixed noise levels.

## Computational constraints

Develop locally on Apple Silicon. Benchmark GPU training on Kaggle first, with a RunPod RTX 4090 as fallback and a proposed GPU spending limit of $20. Measure runtime and GPU consumption for each run. The subset duration, update budget, and training seed count remain provisional until benchmarking.

## Open decisions and limitations

- Define downstream selection tie-breaking and the boundary for the high-quality pool.
- Choose evaluation splits, text normalization, decoding settings, and any noise sources and levels.
- Inspect whether the scores can distinguish recordings in a relatively curated corpus. Acoustic metrics may also correlate with speakers, utterance length, or recording conditions, so compare subset composition when interpreting WER.
- Treat three seeds as a limited estimate of variability. Conclusions may be specific to this corpus, model size, and fine-tuning budget.
