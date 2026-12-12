# Quality–Diversity Trade-offs in Low-Resource Speech Data Selection: A Controlled Study of Whisper Fine-Tuning

**Elbaraa Elalami** · Independent Researcher · December 2026

[GitHub repository](https://github.com/Baraa42/speech-data-selection-research)

## Abstract

When only two hours of labeled audio can be used to adapt a pretrained recognizer, selection by acoustic quality proxies can concentrate training on fewer speakers. We compared random, top-quality and mixed selection from a fixed, speaker-proportional 20-hour LibriSpeech candidate pool. We fully fine-tuned Whisper Tiny.en with three training seeds per strategy under a shared configuration selected on development data. On the combined held-out corpus, word error rate (WER) was 9.86% for pretrained Whisper and 9.79%, 9.65% and 9.62% for random, top-quality and mixed selection, respectively. Relative to random selection, top-quality and mixed selection improved WER by 0.149 and 0.178 percentage points. Both nominal paired speaker-bootstrap intervals and post-hoc Bonferroni-adjusted intervals excluded zero. The mixed arm had the lowest point estimate, but its advantage over top-quality selection remained uncertain. All fine-tuned arms had lower WER on test-other and higher WER on test-clean than pretrained Whisper. Reduced insertions accounted for most of the test-other improvement. The fine-tuned ranking survived leave-one-speaker-out analysis and a common truncation exclusion, while the pretrained comparison was substantially sensitive to the exclusion. Statistical conclusions are conditional on the fixed training subsets and trained models.

## 1. Introduction and research questions

A fixed annotation or adaptation budget makes data selection part of the modeling problem. At a constant audio duration, prioritizing recordings that score well on acoustic heuristics can change speaker coverage, chapter coverage, utterance length and transcript composition. A mixed policy can broaden the selected set while keeping many high-scoring utterances. The scientific question is whether these concrete selection policies improve recognition under the same training protocol, and what the resulting comparisons can establish about quality and diversity.

Whisper is a pretrained encoder–decoder speech recognizer developed using large-scale weak supervision [1]. LibriSpeech provides English read speech from public-domain audiobooks and established training, development and test splits [2]. In this study, *low-resource* refers to the amount of audio available for supervised adaptation. The pretrained model and the candidate pool both draw on resources beyond those two hours. The results describe adaptation within a read-speech benchmark.

Prior work has used acoustic filtering when building speech corpora and coverage objectives when selecting ASR training data. Wang et al. used SNR and reverberation criteria during quality control of a Hainan Lingao speech corpus [3]. Wei et al. used submodular feature coverage to select representative subsets of conversational speech for ASR training [4]. These studies motivate treating signal quality and coverage as distinct selection criteria. Here we evaluate selection policies whose acoustic quality and speaker coverage both vary under a fixed adaptation budget.

We ask three questions. First, do top-quality and mixed selection yield lower combined held-out WER than random selection at the same duration budget? Second, does supplementing a high-quality core with additional eligible audio improve on quality-only selection? Third, how do split-specific performance, word-edit types and a small set of generation failures affect comparisons with pretrained Whisper? We treat the first two as comparisons of selection policies on realized manifests. Speaker diversity and the acoustic proxies vary together across these manifests, so the comparisons cannot identify their separate contributions.

## 2. Dataset construction and acoustic quality metrics

### 2.1 Speaker-proportional candidate pool

The source was the clean `train.100` split of `openslr/librispeech_asr` at the revision listed in Appendix B. Recordings were decoded at their original sample rate. Eligibility required 16 kHz mono audio, a duration from 1 to 30 seconds inclusive, a nonblank transcript, finite waveform samples, positive waveform power and a unique utterance ID. The saved audit reports 28,539 source and eligible utterances, with approximately 100.6 hours of eligible audio and no exclusions.

Let $E_s$ be the eligible audio duration of speaker $s$, $E$ the total eligible duration, and $T$ the 20-hour target, all counted in integer sample frames. The initial budget for speaker $s$ was $\lfloor T E_s/E\rfloor$. For each speaker, a seed-42 shuffle of ID-sorted utterances determined the traversal order. The algorithm accepted every complete utterance that fit the remaining speaker budget. A seeded global pass over skipped utterances filled the remaining capacity without replacement or truncation. This final pass can shift the realized speaker proportions slightly. The resulting pool contained 5,852 utterances from 251 speakers and 71,999.88 seconds of audio. The speaker-proportional step preserves exposure to the source speaker distribution before downstream selection changes it.

### 2.2 Acoustic proxies and common rank normalization

Frame power was the mean squared waveform amplitude in a complete 400-sample rectangular window at a hop of 160 samples, corresponding to 25 ms and 10 ms at 16 kHz. The estimated noise power $P_n$ was the 10th percentile of strictly positive frame powers. Excluding exact zeros prevents digital silence from setting the floor to zero when positive-power frames are available. With $P_x$ denoting whole-waveform mean squared amplitude, the signal-to-noise ratio (SNR) proxy is $10\log_{10}((P_x-P_n)/P_n)$ when both powers in the ratio are positive and the recording is nonconstant. The activity proxy is the fraction of all complete frames, including zero-power frames, whose power exceeds $4P_n$. The clipping proxy $c$ is the fraction of waveform samples with absolute amplitude at least 0.99. These measurements depend on the signal and recording conditions. They do not independently observe noise, speech boundaries or actual clipping events.

SNR and activity were ranked separately across the common finite-metric pool. With $n$ eligible utterances and average rank $r$ for tied values, each normalized rank was $(r-1)/(n-1)$, with larger values representing higher proxy scores. The composite was

$$
Q=0.7\,r_{\mathrm{SNR}}+0.3\,r_{\mathrm{activity}}-5c,
$$

where the two $r$ values in the equation are normalized ranks and $c$ is the raw clipping ratio. All 5,852 candidates had finite values in the final enrichment. Computing ranks before any selection gives all arms the same reference population. The weights were set during a composition exploration before fine-tuning. Compared with SNR alone, the 70/30 version reduced the top-ten speakers' share in the exploratory quality subset from 36.5% to 29.5%, while retaining greater emphasis on SNR than an equal-weight score. These diagnostics motivated the score design without establishing that its weights optimize WER. [Selection design and composition diagnostics](experimental_design.md)

## 3. Data selection strategies

All three strategies took complete utterances from the same scored pool. They traversed their respective orders and skipped any item exceeding the remaining integer sample-frame budget. Each used a two-hour target with at most 30 seconds of shortfall. No utterance could be selected twice within an arm.

- **E1, random.** A seed-42 random permutation of the eligible utterances, after sorting by sample ID.
- **E2, top quality.** A traversal in descending composite score, with ties broken by ascending sample ID.
- **E3, mixed.** An 84-minute budget for the highest-ranking utterances within E2, followed by a seed-42 permutation of eligible utterances outside all of E2. The random component filled the realized remaining duration. The high-quality and random components contained 393 and 178 recordings, respectively.

**Table 1.** Realized training subsets. Effective speakers are calculated from each speaker's share of selected audio duration.

| Arm | Minutes | Recordings | Mean SNR (dB) | Mean quality | Unique spk. | Effective spk. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 | 119.9848 | 569 | 32.4709 | 0.504116 | 231 | 201.5464 |
| E2 | 119.9922 | 558 | 53.2052 | 0.920118 | 78 | 58.4194 |
| E3 | 119.9998 | 571 | 47.9292 | 0.789911 | 169 | 106.1035 |

![Training subset mean SNR, mean composite quality, unique speakers and effective speakers](figures/final/01_training_subsets.png)

**Figure 1.** Training subset characteristics for the three fixed manifests. Bars show saved composition statistics. The SNR is an energy-based proxy.

Table 1 and Figure 1 show how quality ranking changed the composition of the selected audio. Speaker counts alone obscure concentration. For duration shares $p_s$, the effective number of speakers is $\exp(-\sum_s p_s\log p_s)$, equal to the raw count when speakers receive equal duration. The top ten speakers accounted for 9.8%, 29.5% and 24.3% of E1, E2 and E3 audio, respectively. E2 and E3 shared 83.98 minutes across 393 utterances, with utterance-ID Jaccard similarity 0.534. This overlap accounts for roughly 70% of each arm's duration. E1 shared 11.18 minutes with E2 and 9.96 minutes with E3. E3 retained a substantial portion of the top-quality subset while increasing both the unique and effective speaker counts. This design makes E2 and E3 related policies and limits the interpretation of their difference.

## 4. Experimental methodology

### 4.1 Fine-tuning and token weighting

The model was the English-only `openai/whisper-tiny.en` checkpoint [5], with 37,760,256 parameters and a pinned revision. Each fine-tuning run started from identical pretrained weights and updated the full encoder and decoder in PyTorch using Hugging Face Transformers. Training used 16 kHz mono audio and zero padding to 30 seconds, yielding an $80\times3000$ log-Mel tensor per utterance. There was no additional amplitude normalization or augmentation. Features and unpadded target tokens were cached across runs. The tokenizer received a lowercased copy of each transcript with punctuation preserved. Targets used Whisper's no-timestamps convention. The initial decoder start token was removed from the labels because the model adds it when shifting decoder inputs. The end-of-sequence token was retained. Each micro-batch right-padded labels to its longest target with the ignored value $-100$.

If micro-batch $i$ has summed cross-entropy $L_i$ over $N_i$ valid target tokens, the accumulated objective for one update is

$$
\mathcal{L}=\frac{\sum_i L_i}{\sum_i N_i}.
$$

This makes each valid token contribute equally even when target lengths or micro-batch sizes differ. Taking an unweighted mean of micro-batch means would give tokens in shorter micro-batches more weight. The final incomplete micro-batch of an epoch was retained. Accumulation windows could span epoch boundaries, and gradient clipping was applied once to the accumulated, token-normalized gradient before the optimizer step.

### 4.2 Development-only exploration and frozen H4 campaign

The initial 50-step pilot and five 200-step configurations H1–H5 used the fixed E1 manifest and training seed 42. The sweep compared learning rates at a global gradient norm limit of 1 and compared gradient norm limits of 1, 5 and 10 at learning rate $10^{-6}$. The comparison used dev-clean and dev-other only. As Figure 2 shows, at step 200 H2 had the lowest last-20-update mean training loss (0.180), yet the highest combined development WER (10.14%). At $10^{-6}$, H1, H4 and H5 had step-200 combined WERs of 9.470%, 9.473% and 9.495% despite clipping 100%, 72.5% and 8.5% of updates. H4 was chosen as an intermediate clipping configuration with development performance close to H1. H1 actually had three fewer development word errors at step 200, so the exploratory comparison provides no evidence that H4 outperforms H1.

![Hyperparameter exploration on development data](figures/final/02_hyperparameter_exploration.png)

**Figure 2.** Training loss and development WER for the step-200 sweep, plus learning-rate and clipping sensitivity at steps 100 and 200. The panels share the WER scale. The 50-step pilot used a different budget and is omitted.

The controlled campaign froze H4 at AdamW [6], a learning rate of $10^{-6}$, weight decay of 0.01, a global gradient norm limit of 5.0, 20 linear warmup updates followed by linear decay, and 200 successful optimizer updates. Runs used FP32 on Apple M5 Pro MPS, micro-batches of 8 and two micro-batches per update, for a nominal effective batch size of 16. Each of the E1, E2 and E3 manifests was fixed across training seeds 42, 43 and 44. There were nine new fine-tuning runs and one pretrained baseline, E0. The H4 sweep run itself was outside the controlled campaign. Manifest hashes, model revision, data fingerprints, hardware and training settings were bound to the saved campaign configuration.

The budgets matched selected audio duration to tolerance and optimizer-step counts exactly. Actual example presentations were 3,165, 3,190 and 3,175 per run for E1, E2 and E3, respectively. Non-padding target-token counts ranged from 125,826 to 129,327 across the nine runs. These differences follow in part from utterance and label lengths and show why the controlled budget does not imply identical compute or token exposure.

### 4.3 Checkpoints, decoding and metrics

Development evaluations used the complete dev-clean and dev-other splits at steps 50, 100, 150 and 200. Step 0 represents the shared pretrained model. The nine final step-200 checkpoints and E0 were evaluated on the complete test-clean and test-other splits. Test data did not determine hyperparameters, decoding settings or checkpoint choice. The primary comparison uses the final checkpoint regardless of the development trajectory.

The identical decoder used batched greedy autoregressive generation with batch size 8, no sampling or timestamps, and a cap of 128 new tokens per segment. Evaluation recordings longer than 30 seconds were segmented into contiguous blocks; predictions were joined and compared with the full original reference. All models used the same Whisper English text normalization and word-level edit accounting. For total substitutions $S$, deletions $D$, insertions $I$ and normalized reference words $N$, corpus WER in percent is

$$
\mathrm{WER}=100\,\frac{S+D+I}{N}.
$$

Combined WER pools the counts from both splits before division. It is not the arithmetic mean of split-level WERs. Development consisted of 5,567 recordings and 106,326 reference words. Held-out evaluation comprised 2,620 test-clean and 2,939 test-other recordings, with 53,027 and 52,882 reference words, respectively. The saved provenance confirms matching recording IDs, speakers and references across the ten test evaluations.

## 5. Development and held-out results

### 5.1 Development trajectories

All three arms increased combined development WER at step 50 relative to the pretrained value of 9.49%. At step 200, the means were 9.45% for E1, 9.35% for E2 and 9.31% for E3. The E2 mean was lower at step 100 than at step 150, showing that the trajectory need not be monotonic. The final development ranking held on both development splits. The step-zero point is one pretrained evaluation shared by all arms. The subsequent individual traces in Figure 3 show variability across the three training seeds and do not quantify uncertainty across possible future manifests.

![Development WER trajectories by split, arm and training seed](figures/final/03_development_wer_trajectories.png)

**Figure 3.** Development WER at steps 0, 50, 100, 150 and 200. Thin traces represent individual seeds and heavier traces represent their arithmetic means. The panels use equal vertical spans with split-specific origins.

### 5.2 Final held-out results

**Table 2.** Final held-out corpus WER (%). Fine-tuned entries show mean and sample standard deviation across three training seeds. E0 is a single evaluation.

| Arm | Test-clean | Test-other | Combined |
| --- | ---: | ---: | ---: |
| E0 | 5.6122 | 14.1201 | 9.8604 |
| E1 | 5.8260 ± 0.0104 | 13.7747 ± 0.0153 | 9.7949 ± 0.0128 |
| E2 | 5.8046 ± 0.0105 | 13.4980 ± 0.0124 | 9.6460 ± 0.0043 |
| E3 | 5.7581 ± 0.0058 | 13.4866 ± 0.0068 | 9.6171 ± 0.0055 |

![Final held-out WER with individual training seed results](figures/final/04_heldout_wer.png)

**Figure 4.** Final held-out WER by split and on the combined corpus. Whiskers represent sample standard deviation over the three training seeds. The pretrained baseline has no training-seed whisker.

E3 had the lowest fine-tuned point estimate in Table 2 and Figure 4. E2 also had lower WER than E1 in all three scopes. The combined means were lower than E0 for all fine-tuned arms, while the split results moved in opposite directions. Test-other WER decreased by 0.35 to 0.63 percentage points compared with E0, while test-clean WER increased by 0.15 to 0.21 points. The held-out split labels summarize corpus-defined difficulty. They do not assign a measured acoustic cause to the changes. The pretrained comparison is descriptive, with statistical uncertainty considered below.

## 6. Statistical analysis

### 6.1 Estimand and stratified paired resampling

We used the nonparametric bootstrap [7] with the speaker as the resampling unit, consistent with the speaker-level approach to ASR comparisons described by Bisani and Ney [8]. Repeated utterances from a speaker contribute together, and each utterance has paired predictions across all models. For speaker $s$, let $N_s$ be the common number of reference words and $\overline{e}_{A,s}$ the error count averaged across the three trained models for arm $A$. E0 contributes its one pretrained error count. The improvement for the second arm in comparison $A-B$, measured in percentage points, is

$$
\Delta_{A-B}=100\,\frac{\sum_s(\overline{e}_{A,s}-\overline{e}_{B,s})}{\sum_s N_s}.
$$

A positive value favors $B$. Each of 10,000 replications sampled speakers with replacement using seed 42, with the same draw applied to both arms. For the combined corpus, draws were separate within the 40 test-clean and 33 test-other speakers and retained those stratum sizes. Each replication pooled the sampled error differences and reference-word counts across the strata before division. The nominal interval uses the 2.5th and 97.5th percentiles. Seeds were averaged before bootstrapping and were never resampled. The intervals reflect speaker sampling under the fixed training subsets and trained models. They provide no estimate of variability from redrawing training subsets or training additional models.

A post-hoc Bonferroni sensitivity analysis applied two-sided intervals with per-comparison level $1-0.05/3=98.333\ldots\%$ to the three combined comparisons among E1–E3. This family excludes E0 contrasts and split-specific results. It was chosen after the experiment and should be interpreted accordingly.

### 6.2 Paired WER differences

**Table 3.** Combined paired WER comparisons. Positive values favor the second arm. All differences and interval endpoints are in percentage points.

| Pair | Improvement | Nominal 95% CI | Post-hoc 98.333% CI |
| --- | ---: | ---: | ---: |
| E0 − E1 | +0.06547 | [-0.28375, +0.47033] | — |
| E0 − E2 | +0.21433 | [-0.12828, +0.63381] | — |
| E0 − E3 | +0.24329 | [-0.09296, +0.65572] | — |
| E1 − E2 | +0.14887 | [+0.02540, +0.29192] | [+0.00217, +0.32695] |
| E1 − E3 | +0.17783 | [+0.05014, +0.33901] | [+0.02618, +0.37925] |
| E2 − E3 | +0.02896 | [-0.02415, +0.08365] | [-0.03424, +0.09543] |

![Forest plot of combined paired WER comparisons](figures/final/05_paired_wer_forest.png)

**Figure 5.** Combined-corpus differences for all six pairs. Solid lines show nominal 95% speaker-bootstrap intervals. Dashed lines show post-hoc Bonferroni-adjusted intervals for the three data-selection comparisons.

The combined comparisons in Table 3 and Figure 5 support improvements of E2 and E3 over E1 for the realized manifests under both intervals. The E1–E2 adjusted lower endpoint is only +0.00217 points, close to zero. The E2–E3 interval overlaps zero even at the nominal level, so the observed +0.02896-point advantage for E3 is statistically inconclusive. An interval crossing zero leaves open effects in both directions. All three combined contrasts with E0 have intervals that include zero. The combined gains over pretrained Whisper therefore remain descriptive. Table S2 gives the split-specific nominal results. The combined-family correction applies only to Table 3.

## 7. Error decomposition and robustness analysis

### 7.1 Word-edit components

As shown in Figure 6, test-other insertion rates fell by 0.40, 0.56 and 0.59 percentage points for E1, E2 and E3 relative to E0. These reductions were the largest component of each arm's WER change. E1's substitution rate rose by 0.06 points and offset part of its insertion reduction. E2 and E3 also had small reductions in substitutions. Deletion changes were small. On test-clean, substitution and deletion rates rose for all fine-tuned arms, with substitutions accounting for the largest share of the WER increase. The decomposition is arithmetic. It does not reveal why fine-tuning changed any edit type or establish that a reduction in insertions was driven by acoustic quality.

![Substitution, deletion and insertion rate changes relative to pretrained Whisper](figures/final/06_error_decomposition.png)

**Figure 6.** Changes in word-edit rates relative to pretrained Whisper, averaged across training seeds. Negative bars indicate fewer errors per reference word. The three changes sum to the WER change.

### 7.2 Speaker-level patterns and leave-one-speaker-out analysis

Compared with E1, E3 improved WER for 25 of 40 test-clean speakers and 23 of 33 test-other speakers. There were three ties on test-clean and none on test-other. Speaker counts give equal weight to speakers, while corpus WER weights by reference word counts. The Spearman association between pretrained speaker WER and the E3-over-E1 gain was −0.060 on test-clean and +0.261 on test-other. These descriptives show variability across speakers and offer limited evidence about whether baseline difficulty predicts gains. Baseline WER can reflect text, acoustics, speaker traits or model behavior. Figures S1 and S2 show these speaker-level diagnostics.

Removing each speaker in turn retained the combined fine-tuned ranking. Across removals, gains ranged from +0.099 to +0.168 points for E2 over E1, +0.118 to +0.200 for E3 over E1, and +0.019 to +0.038 for E3 over E2. The minimum gain in each pair occurred after omitting the same test-other speaker. A positive leave-one-out range establishes that no single observed speaker reverses the point-estimate ranking. A bootstrap replication can change the weight of multiple speakers at once. The ranges in Figure S3 carry no confidence level and do not resolve the E2–E3 uncertainty.

### 7.3 Exploratory common truncation exclusion

A segment was flagged when it reached the 128-token cap without an end-of-sequence token. The union comprised six test-other recordings, with 18 flagged model-recording events across the ten models. The denominator for the combined comparison decreased by 100 reference words after removing those same recordings for every model. E0 lost 302 word errors under this exclusion. The large change in errors relative to the reference-word count indicates that the flagged recordings included disproportionate generation failures. Other pathological outputs can terminate before the cap and remain unflagged.

After exclusion, combined WER was 9.584% for E0, 9.698% for E1, 9.582% for E2 and 9.553% for E3. The fine-tuned ranking was unchanged in Figure S4. Compared with E0, E1's small descriptive gain reversed, E2's difference narrowed to approximately 0.002 percentage points, and E3's gain shrank from 0.243 to approximately 0.031 points. Apparent improvements over pretrained Whisper are therefore substantially sensitive to these few recordings. The flags are derived from model outputs, making this a post hoc, model-dependent subset analysis. The primary full-corpus results retain the affected recordings and their errors.

## 8. Limitations

**Fixed subsets and limited training replication.** Each strategy was represented by one realized manifest. E1 and E3 shared selection seed 42, while E2 was deterministic given the common scored pool. Three training seeds per arm provide a limited description of optimization variability conditional on those manifests. Neither their sample standard deviations nor the speaker-bootstrap intervals capture variability across alternative selection seeds or candidate pools. The sweep used E1 and one training seed; using the resulting configuration for all arms controls training settings but leaves open whether tuning favored E1 or whether another configuration would change the ranking.

**Quality and diversity moved together.** The energy-based score is a heuristic. E2 and E3 differ in proxies, speaker duration shares and content composition, while their intentional overlap means much of their training material is shared. The mixed arm's best observed WER does not establish a causal benefit of speaker diversity, an optimal mixture fraction, or superiority to E2 under the sampled-speaker uncertainty. Chapter, transcript and utterance-length differences may also matter. Matching duration and updates did not match unique examples, label tokens or compute exactly.

**Scope and inference.** The experiment used one English-only model size, one read-speech corpus and one two-hour budget. It does not identify whether the patterns transfer to larger models, spontaneous speech, new languages or different noise conditions. LibriSpeech splits were held out from this adaptation campaign. The study did not verify that those recordings were absent from the model's original pretraining corpus. The bootstrap conditions on trained models, the multiplicity correction was post-hoc and limited to three combined comparisons, and the common truncation exclusion was exploratory. The cap-based flag does not detect every failure mode.

## 9. Conclusion and future research

For this two-hour Whisper Tiny.en protocol, top-quality and mixed selection improved combined LibriSpeech WER relative to random selection. The mixed arm retained more speakers and had the best point estimate, but its advantage over top-quality selection remained inconclusive. The descriptive combined gains over pretrained Whisper masked opposite changes on the two test splits and depended substantially on a few generation failures.

A follow-up should draw multiple subsets per policy, cross quality thresholds with speaker quotas at fixed duration, and use more training seeds per subset. Varying the mixed fraction and controlling overlap would help isolate contributions from selection and diversity. Future studies could predefine the comparison family, audit repetitive or unsupported text alongside WER, and replicate across model sizes, adaptation budgets and speech domains.

## References

[1] Alec Radford, Jong Wook Kim, Tao Xu, Greg Brockman, Christine McLeavey, and Ilya Sutskever. 2023. *Robust Speech Recognition via Large-Scale Weak Supervision*. Proceedings of the 40th International Conference on Machine Learning, PMLR 202, 28492–28518. [Proceedings and paper](https://proceedings.mlr.press/v202/radford23a.html)

[2] Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur. 2015. *LibriSpeech: An ASR Corpus Based on Public Domain Audio Books*. IEEE International Conference on Acoustics, Speech and Signal Processing. [Original paper](https://www.danielpovey.com/files/2015_icassp_librispeech.pdf) · [DOI](https://doi.org/10.1109/ICASSP.2015.7178964)

[3] Zhong Wang, Chunjie Cao, Xia Xie, Yongqing Chen, and Yuanbo Guo. 2026. *Systematic Annotation Framework for Robust Speech Recognition*. Applied Sciences 16(10), 4850. [Published paper](https://www.mdpi.com/2076-3417/16/10/4850)

[4] Kai Wei, Yuzong Liu, Katrin Kirchhoff, Chris Bartels, and Jeff Bilmes. 2014. *Submodular Subset Selection for Large-Scale Speech Training Data*. IEEE International Conference on Acoustics, Speech and Signal Processing. [Authors' paper](https://people.ece.uw.edu/bilmes/p/mypubs/wei2014-supervised-large-icassp.pdf)

[5] OpenAI. *Whisper Tiny.en model repository*. Checkpoint revision `87c7102`. [Pinned release files](https://huggingface.co/openai/whisper-tiny.en/tree/87c7102498dcde7456f24cfd30239ca606ed9063)

[6] Ilya Loshchilov and Frank Hutter. 2019. *Decoupled Weight Decay Regularization*. International Conference on Learning Representations. [Authors' paper](https://arxiv.org/abs/1711.05101)

[7] Bradley Efron. 1979. *Bootstrap Methods: Another Look at the Jackknife*. The Annals of Statistics 7(1), 1–26. [DOI](https://doi.org/10.1214/aos/1176344552)

[8] Maximilian Bisani and Hermann Ney. 2004. *Bootstrap Estimates for Confidence Intervals in ASR Performance Evaluation*. IEEE International Conference on Acoustics, Speech, and Signal Processing. [Authors' paper](https://www-i6.informatik.rwth-aachen.de/publications/download/401/Bisani-ICASSP-2004.pdf)

## Supplementary appendix

### A. Held-out counts and split-specific intervals

**Table S1.** Exact held-out word errors and per-seed combined WER. Each seed has 53,027 test-clean and 52,882 test-other reference words. E0 is a single pretrained evaluation.

| Arm / seed | Test-clean errors | Test-other errors | Combined errors | Combined WER (%) |
| --- | ---: | ---: | ---: | ---: |
| E0 | 2,976 | 7,467 | 10,443 | 9.8604 |
| E1 / 42 | 3,092 | 7,289 | 10,381 | 9.8018 |
| E1 / 43 | 3,083 | 7,275 | 10,358 | 9.7801 |
| E1 / 44 | 3,093 | 7,289 | 10,382 | 9.8028 |
| E2 / 42 | 3,079 | 7,132 | 10,211 | 9.6413 |
| E2 / 43 | 3,083 | 7,137 | 10,220 | 9.6498 |
| E2 / 44 | 3,072 | 7,145 | 10,217 | 9.6470 |
| E3 / 42 | 3,056 | 7,136 | 10,192 | 9.6234 |
| E3 / 43 | 3,050 | 7,131 | 10,181 | 9.6130 |
| E3 / 44 | 3,054 | 7,129 | 10,183 | 9.6149 |

**Table S2.** Split-specific paired WER differences in percentage points, with nominal 95% speaker-bootstrap intervals. Positive values favor the second arm.

| Pair | Test-clean improvement [CI] | Test-other improvement [CI] |
| --- | ---: | ---: |
| E0 − E1 | -0.21373 [-0.42267, +0.02376] | +0.34542 [-0.31942, +1.10133] |
| E0 − E2 | -0.19235 [-0.40528, +0.04124] | +0.62214 [-0.02628, +1.42899] |
| E0 − E3 | -0.14584 [-0.35985, +0.08543] | +0.63349 [-0.00594, +1.42663] |
| E1 − E2 | +0.02137 [-0.05874, +0.10050] | +0.27672 [+0.04475, +0.55239] |
| E1 − E3 | +0.06789 [-0.00765, +0.14105] | +0.28806 [+0.04479, +0.60677] |
| E2 − E3 | +0.04652 [-0.00829, +0.10391] | +0.01135 [-0.07713, +0.10486] |

### B. Reproducibility and artifacts

The source dataset revision was `71cacbfb7e2354c4226d01e70d77d5fca3d04ba1`. The [frozen configuration](../configs/controlled_campaign.json) pins the model revision, settings, manifest hashes and development fingerprints. See the [selection](experimental_design.md), [fine-tuning](finetuning_design.md), [hyperparameter](hyperparameter_analysis.md) and [statistical](statistical_analysis.md) methods.

The [public results bundle](../results/README.md) contains exact aggregate counts and provenance. The [publication tables](figures/final/tables.md) show seed-level results and split-level edit rates. Per-recording predictions remain in the original campaign directory.

The [historical source archive](../results/historical_source/README.md) preserves the recovered `asr.py` and `decode_benchmark.py` files with their original SHA-256 fingerprints. Applying both files to each recorded Git revision restores the saved Python source-tree hash. The archive identifies the matching dependency lockfiles. The hardware record identifies Apple M5 Pro MPS in FP32. It does not pin the macOS build or MPS driver, so byte-identical experimental outputs on a new system remain unverified.

### C. Speaker diagnostics and truncation sensitivity

![Pretrained speaker WER versus E3 improvement over E1](figures/final/s01_speaker_difficulty.png)

**Figure S1.** Baseline difficulty and E3 improvement over E1 for each evaluation speaker, with split-specific Spearman correlations.

![Speaker-level counts of improved, unchanged and worsened WER](figures/final/s02_speaker_outcomes.png)

**Figure S2.** Speaker counts by direction of change for all six pairs and both test splits. Outcomes are defined for the second arm in each comparison.

![Leave-one-speaker-out ranges for the combined corpus](figures/final/s03_leave_one_speaker_out.png)

**Figure S3.** Minimum and maximum combined paired WER differences after excluding one speaker at a time. Circles show the full-corpus point estimates. The ranges measure sensitivity to removals.

![Original and filtered WER after a common truncation exclusion](figures/final/s04_truncation_sensitivity.png)

**Figure S4.** Combined WER before and after the same six truncation-flagged recordings were removed for all models.
