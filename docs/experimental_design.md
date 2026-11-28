# Experimental design

## Research hypotheses

Under equal fine-tuning budgets, selecting higher-quality audio may reduce WER relative to random selection. A mixture of high-quality and other eligible examples may retain useful acoustic diversity and improve WER on challenging speech relative to selecting only the top-ranked recordings. The pretrained baseline measures how much each fine-tuning strategy changes WER.

## Selection strategies

The provisional design uses a shared LibriSpeech training pool of approximately 20 hours and approximately 2 hours of selected audio per fine-tuning run. All arms begin with pretrained Whisper Tiny.en (approximately 39 million parameters).

| Arm | Strategy |
|---|---|
| E0 | Evaluate the pretrained model directly. |
| E1 | Sample randomly from the eligible candidate pool. |
| E2 | Select the highest-ranked eligible recordings. |
| E3 | Target 70% of selected audio duration from high-quality recordings and 30% from the remaining eligible recordings. Confirm the allocation rule after exploration. |

Candidate quality signals are estimated signal-to-noise ratio, clipping ratio, and speech activity ratio. Pretrained ASR disagreement may be investigated separately as a difficulty signal.

## Experimental controls

Use identical starting weights, optimizer update counts, effective batch sizes, learning rates, evaluation sets, and decoding settings across fine-tuning arms. Match selected audio duration within a small predeclared tolerance and log the realized duration and example count. Target three seeds per fine-tuning strategy and record selection and training seeds. Keep evaluation audio separate from the candidate pool.

## Evaluation

Report corpus WER separately for clean and challenging held-out speech using a common transcript normalization and scoring procedure. WER is the sum of substitutions, deletions, and insertions divided by the number of reference words. Report per-run scores and summarize variability across seeds. If feasible, evaluate robustness by adding controlled acoustic noise to a shared set of held-out recordings and compare WER at fixed noise levels.

## Computational constraints

Develop locally on Apple Silicon. Benchmark GPU training on Kaggle first, with a RunPod RTX 4090 as fallback and a proposed GPU spending limit of $20. Measure runtime and GPU consumption for each run. The candidate pool, subset duration, update budget, and seed count are provisional until dataset exploration and benchmarking.

## Open decisions and limitations

- Specify the LibriSpeech splits, pool construction, eligibility checks, speaker coverage, and duration tolerance.
- Define quality estimators, score normalization and aggregation, tie-breaking, and the boundary for the high-quality pool.
- Choose evaluation splits, text normalization, decoding settings, and any noise sources and levels.
- Inspect whether the scores can distinguish recordings in a relatively curated corpus. Acoustic metrics may also correlate with speakers, utterance length, or recording conditions, so compare subset composition when interpreting WER.
- Treat three seeds as a limited estimate of variability. Conclusions may be specific to this corpus, model size, and fine-tuning budget.
