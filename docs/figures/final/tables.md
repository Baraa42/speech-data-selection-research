# Publication tables

WER is shown as a percentage. Differences are percentage points (pp). The ± values are sample standard deviations across training seeds. Combined WER pools the exact error and reference-word counts before division.

## Training subsets

| Arm | Duration (min) | Recordings | Transcript words | Mean SNR (dB) | Mean quality | Unique speakers | Effective speakers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 Random | 119.9848 | 569 | 19845 | 32.4709 | 0.504116 | 231 | 201.5464 |
| E2 Top quality | 119.9922 | 558 | 19612 | 53.2052 | 0.920118 | 78 | 58.4194 |
| E3 Mixed | 119.9998 | 571 | 19480 | 47.9292 | 0.789911 | 169 | 106.1035 |

## Training subset overlap

| Pair | Shared recordings | Shared minutes | Jaccard |
| --- | ---: | ---: | ---: |
| E1/E2 | 52 | 11.1805 | 0.048372 |
| E1/E3 | 48 | 9.9642 | 0.043956 |
| E2/E3 | 393 | 83.9773 | 0.533967 |

Effective speaker count is the exponential of entropy over speaker duration shares. E3 intentionally reuses the quality-selected portion of E2.

## Development hyperparameter exploration

| Run | Learning rate | Gradient norm cap | Last-20 mean loss | Clipped updates (%) | Step 50 WER (%) | Step 100 WER (%) | Step 200 WER (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 pilot | 1e-05 | 1 | 0.254532 | 100.00 | 9.79441 | — | — |
| H1 | 1e-06 | 1 | 0.396302 | 100.00 | — | 9.52730 | 9.46993 |
| H2 | 3e-06 | 1 | 0.179826 | 100.00 | — | 9.78688 | 10.14051 |
| H3 | 5e-07 | 1 | 0.486057 | 100.00 | — | 9.53012 | 9.49721 |
| H4 | 1e-06 | 5 | 0.397215 | 72.50 | — | 9.52542 | 9.47275 |
| H5 | 1e-06 | 10 | 0.419232 | 8.50 | — | 9.53483 | 9.49533 |

Pretrained combined development WER at step 0 is 9.48968%. The 50-step pilot had a separate training budget and is omitted from the sensitivity plots. The sweep used E1 and one training seed.

## Combined development WER trajectory (%)

| Arm | 0 | 50 | 100 | 150 | 200 |
| --- | ---: | ---: | ---: | ---: | ---: |
| E1 | 9.4897 | 9.5960 ± 0.0167 | 9.5054 ± 0.0198 | 9.5060 ± 0.0108 | 9.4502 ± 0.0359 |
| E2 | 9.4897 | 9.5486 ± 0.0168 | 9.4010 ± 0.0179 | 9.4151 ± 0.0079 | 9.3533 ± 0.0123 |
| E3 | 9.4897 | 9.5188 ± 0.0065 | 9.3859 ± 0.0437 | 9.3590 ± 0.0075 | 9.3116 ± 0.0061 |

All arms share the single pretrained WER at step 0.

## Final held-out WER (%)

| Arm / seed | Test-clean | Test-other | Combined |
| --- | ---: | ---: | ---: |
| E0 | 5.6122 | 14.1201 | 9.8604 |
| E1 mean | 5.8260 ± 0.0104 | 13.7747 ± 0.0153 | 9.7949 ± 0.0128 |
| E1 / 42 | 5.8310 | 13.7835 | 9.8018 |
| E1 / 43 | 5.8140 | 13.7570 | 9.7801 |
| E1 / 44 | 5.8329 | 13.7835 | 9.8028 |
| E2 mean | 5.8046 ± 0.0105 | 13.4980 ± 0.0124 | 9.6460 ± 0.0043 |
| E2 / 42 | 5.8065 | 13.4866 | 9.6413 |
| E2 / 43 | 5.8140 | 13.4961 | 9.6498 |
| E2 / 44 | 5.7933 | 13.5112 | 9.6470 |
| E3 mean | 5.7581 ± 0.0058 | 13.4866 ± 0.0068 | 9.6171 ± 0.0055 |
| E3 / 42 | 5.7631 | 13.4942 | 9.6234 |
| E3 / 43 | 5.7518 | 13.4847 | 9.6130 |
| E3 / 44 | 5.7593 | 13.4810 | 9.6149 |

Reference words by scope in column order are 53,027, 52,882, 105,909. In the WER figures, split panels use equal vertical spans with different origins.

## Combined paired WER comparisons (pp)

| Comparison | Improvement for second arm | Nominal 95% CI | Post-hoc Bonferroni CI |
| --- | ---: | ---: | ---: |
| E0 − E1 | +0.06547 | [-0.28375, +0.47033] | — |
| E0 − E2 | +0.21433 | [-0.12828, +0.63381] | — |
| E0 − E3 | +0.24329 | [-0.09296, +0.65572] | — |
| E1 − E2 | +0.14887 | [+0.02540, +0.29192] | [+0.00217, +0.32695] |
| E1 − E3 | +0.17783 | [+0.05014, +0.33901] | [+0.02618, +0.37925] |
| E2 − E3 | +0.02896 | [-0.02415, +0.08365] | [-0.03424, +0.09543] |

The paired speaker bootstrap used 10,000 replications. The post-hoc Bonferroni intervals use 98.333% confidence per comparison. The intervals are conditional on fixed subsets and trained models, with training seed error counts averaged before resampling.

## Error rate changes versus pretrained Whisper (pp)

| Split / arm | Substitution | Deletion | Insertion | WER |
| --- | ---: | ---: | ---: | ---: |
| test-clean / E1 | +0.16595 | +0.02703 | +0.02074 | +0.21373 |
| test-clean / E2 | +0.14835 | +0.03394 | +0.01006 | +0.19235 |
| test-clean / E3 | +0.13327 | +0.02514 | -0.01257 | +0.14584 |
| test-other / E1 | +0.06114 | -0.00693 | -0.39963 | -0.34542 |
| test-other / E2 | -0.05484 | -0.00567 | -0.56163 | -0.62214 |
| test-other / E3 | -0.04728 | +0.00189 | -0.58810 | -0.63349 |
| combined / E1 | +0.11362 | +0.01007 | -0.18916 | -0.06547 |
| combined / E2 | +0.04690 | +0.01416 | -0.27539 | -0.21433 |
| combined / E3 | +0.04312 | +0.01353 | -0.29994 | -0.24329 |

## Speaker outcomes by evaluation split

| Comparison / split | Improved | Unchanged | Worsened | Baseline difficulty Spearman ρ |
| --- | ---: | ---: | ---: | ---: |
| E0 − E1 / test-clean | 13 | 0 | 27 | +0.1143 |
| E0 − E1 / test-other | 18 | 0 | 15 | +0.2199 |
| E0 − E2 / test-clean | 16 | 0 | 24 | -0.0889 |
| E0 − E2 / test-other | 18 | 0 | 15 | +0.2614 |
| E0 − E3 / test-clean | 15 | 0 | 25 | +0.0417 |
| E0 − E3 / test-other | 19 | 2 | 12 | +0.3496 |
| E1 − E2 / test-clean | 21 | 3 | 16 | -0.3340 |
| E1 − E2 / test-other | 21 | 0 | 12 | +0.2162 |
| E1 − E3 / test-clean | 25 | 3 | 12 | -0.0597 |
| E1 − E3 / test-other | 23 | 0 | 10 | +0.2610 |
| E2 − E3 / test-clean | 20 | 9 | 11 | +0.3157 |
| E2 − E3 / test-other | 15 | 2 | 16 | +0.2696 |

## Combined leave-one-speaker-out ranges (pp)

| Comparison | Minimum | Maximum |
| --- | ---: | ---: |
| E1 − E2 | +0.09918 | +0.16792 |
| E1 − E3 | +0.11768 | +0.20017 |
| E2 − E3 | +0.01850 | +0.03804 |

The ranges describe sensitivity to omitting one speaker. They carry no confidence level.

## Combined truncation exclusion sensitivity

| Arm | Original WER (%) | Filtered WER (%) | Change (pp) |
| --- | ---: | ---: | ---: |
| E0 | 9.86035 | 9.58425 | -0.27610 |
| E1 | 9.79489 | 9.69829 | -0.09659 |
| E2 | 9.64602 | 9.58236 | -0.06366 |
| E3 | 9.61706 | 9.55338 | -0.06368 |

This exploratory check excludes the same 6 recordings from every model. The primary results use the full corpus.
