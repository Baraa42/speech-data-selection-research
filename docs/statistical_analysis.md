# Held-out statistical analysis

Run from the repository root after the ten held-out reports have been finalized.

```bash
uv run --locked python -m speech_selection.statistical_analysis
```

The analysis reads the frozen configuration, held-out summary, provenance and ten recording-level reports. It verifies run and dataset fingerprints, report hashes, recording identity and reference word counts before computing results. It requires no audio, checkpoints or inference. The default destination is `runs/controlled-campaign/statistical_analysis/`. Use `--output-dir` to write a new result bundle for comparison. An existing output directory is refused. The bundle contains `statistical_summary.json` and CSV tables for the exact run-level and speaker-level counts, confidence intervals, speaker diagnostics, truncation matrix and sensitivity analysis. WER and error rates in the tables are percentages. WER differences are percentage points (pp).

## Paired comparisons

For each speaker, sum recording-level edit counts and reference word counts. Average the error counts across the three training seeds within each fine-tuned arm. E0 contributes its single pretrained result. For arms A and B, the improvement attributed to B is

```text
100 × sum_speaker(mean_errors_A − mean_errors_B) / sum_speaker(reference_words)
```

Subtracting counts within speaker preserves the pairing across models. Dividing by the pooled reference word count gives the difference in corpus WER and weights longer transcripts by their reference words. The bootstrap draws speakers with replacement using 10,000 replications and NumPy seed 42. For the combined corpus, each draw samples test-clean and test-other separately, preserving each split's speaker count, then pools error differences and reference words before dividing. Each of the six comparisons uses the same deterministic draw schedule within a scope.

The nominal intervals take the 2.5th and 97.5th percentiles. The three combined E1/E2/E3 comparisons also report post-hoc Bonferroni sensitivity intervals at 98.333…% confidence per comparison, using a family size of three. All intervals are conditional on the fixed training subsets and the trained models. Training seeds are averaged before bootstrapping and are never resampled. The intervals describe held-out speaker sampling variability under this design. Selection seed variability and training variability for future reruns are outside their scope.

## Robustness diagnostics

- Substitution, deletion and insertion rates each divide the exact edit count by reference words. The three rates sum to corpus WER. Arm-level changes in the decomposition are relative to E0.
- Speaker diagnostics count improved, unchanged and worsened speakers, and report unweighted speaker summaries. Spearman correlation relates pretrained speaker WER to the paired improvement. The correlation is descriptive, and comparisons involving E0 share a quantity on both axes. Undefined correlations are stored as null.
- Leave-one-speaker-out recomputes the combined corpus difference after removing each speaker in turn for the three data-selection comparisons. Its minimum and maximum are sensitivity ranges, never confidence intervals.
- A segment is flagged for truncation when it reaches the generation cap without an end-of-sequence token. The failure matrix reports flagged segments by recording and model. This flag captures only that failure mode. The exclusion sensitivity removes the union of affected recordings from every model before recomputing WER from the remaining counts. It is exploratory. The primary results keep all recordings.

## Reproduction on the completed campaign

The verified inputs contain 5,559 recordings across 73 speakers and 105,909 reference words. All ten models cover the same recordings. There were 18 model-recording truncation events spanning six unique recordings. The module reproduced the notebook tables after evaluating the original analysis cells on the saved predictions.

| Combined comparison | Improvement (pp) | Nominal 95% interval (pp) | Post-hoc 98.333…% interval (pp) |
| --- | ---: | ---: | ---: |
| E1 − E2 | 0.14887 | [0.02540, 0.29192] | [0.00217, 0.32695] |
| E1 − E3 | 0.17783 | [0.05014, 0.33901] | [0.02618, 0.37925] |
| E2 − E3 | 0.02896 | [−0.02416, 0.08365] | [−0.03425, 0.09543] |
