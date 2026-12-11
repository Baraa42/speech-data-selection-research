# MPS hyperparameter exploration

Read-only analysis of the saved E0 baseline, 50-step E1 pilot, and H1–H5 sweep under `runs/finetune-mps-benchmark/` and `runs/hyperparameter-sweep/`. The sweep used the fixed E1 manifest, training seed 42, full fine-tuning on Apple M5 Pro MPS in FP32, batch size 8 with two micro-batches per update, 200 updates, and 20 warmup updates. The pilot used 50 updates and five warmup updates. Comparisons use development data.

## Configurations

| Run | Learning rate | Gradient clip | Development checkpoints |
|---|---:|---:|---|
| E0 | — | — | Pretrained |
| E1 pilot | 1e-5 | 1.0 | 50 |
| H1 | 1e-6 | 1.0 | 100, 200 |
| H2 | 3e-6 | 1.0 | 100, 200 |
| H3 | 5e-7 | 1.0 | 100, 200 |
| **H4** | **1e-6** | **5.0** | **100, 200** |
| H5 | 1e-6 | 10.0 | 100, 200 |

## Development WER

Dev-clean has 54,798 normalized reference words and dev-other has 51,528. Each cell shows **errors / WER (%) / relative change versus E0 (%)**. Relative change is `100 × (run WER / E0 WER − 1)`, with negative values indicating improvement. Combined WER uses summed errors over 106,326 reference words.

| Run | Step | Dev-clean | Dev-other | Combined |
|---|---:|---:|---:|---:|
| E0 | 0 | 3,202 / 5.843279 / — | 6,888 / 13.367490 / — | 10,090 / 9.489683 / — |
| E1 pilot | 50 | 3,345 / 6.104237 / +4.465959 | 7,069 / 13.718755 / +2.627758 | 10,414 / 9.794406 / +3.211100 |
| H1 | 100 | 3,265 / 5.958247 / +1.967520 | 6,865 / 13.322854 / -0.333914 | 10,130 / 9.527303 / +0.396432 |
| H1 | 200 | 3,171 / 5.786708 / -0.968145 | 6,898 / 13.386896 / +0.145180 | 10,069 / 9.469932 / -0.208127 |
| H2 | 100 | 3,353 / 6.118836 / +4.715803 | 7,053 / 13.687704 / +2.395470 | 10,406 / 9.786882 / +3.131814 |
| H2 | 200 | 3,512 / 6.408993 / +9.681449 | 7,270 / 14.108834 / +5.545877 | 10,782 / 10.140511 / +6.858276 |
| H3 | 100 | 3,237 / 5.907150 / +1.093067 | 6,896 / 13.383015 / +0.116144 | 10,133 / 9.530124 / +0.426165 |
| H3 | 200 | 3,235 / 5.903500 / +1.030606 | 6,863 / 13.318972 / -0.362950 | 10,098 / 9.497207 / +0.079286 |
| H4 | 100 | 3,268 / 5.963721 / +2.061212 | 6,860 / 13.313150 / -0.406504 | 10,128 / 9.525422 / +0.376611 |
| H4 | 200 | 3,170 / 5.784883 / -0.999375 | 6,902 / 13.394659 / +0.203252 | 10,072 / 9.472754 / -0.178394 |
| H5 | 100 | 3,282 / 5.989270 / +2.498438 | 6,856 / 13.305387 / -0.464576 | 10,138 / 9.534827 / +0.475719 |
| H5 | 200 | 3,196 / 5.832330 / -0.187383 | 6,900 / 13.390778 / +0.174216 | 10,096 / 9.495326 / +0.059465 |

![Combined development WER and training loss by optimizer step](figures/hyperparameter_sweep.png)

## Optimization and resource use

Loss values are means over the first and last 20 successful updates. Gradient statistics use pre-clipping norms across all successful updates. Training time excludes validation and checkpoint writes. Development time sums saved evaluation elapsed times. Memory is in GiB. MPS columns are the largest **logged current** allocations, sampled after updates. They do not measure allocator peaks. Process RSS is the maximum logged process high-water value.

| Run | First loss | Last loss | Grad mean | Median | P95 | Max | Clipped updates | Train (s) | Dev (s) | RSS | MPS tensors | MPS driver |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | — | — | — | — | — | — | — | — | 122.30 | — | — | — |
| E1 pilot | 0.493010 | 0.254532 | 5.579 | 5.115 | 10.450 | 10.825 | 50/50 (100.0%) | 37.96 | 119.23 | 2.276 | 0.430 | 8.326 |
| H1 | 0.649461 | 0.396302 | 6.194 | 5.478 | 10.430 | 12.513 | 200/200 (100.0%) | 136.72 | 238.58 | 6.008 | 0.431 | 10.341 |
| H2 | 0.617911 | 0.179826 | 4.818 | 4.201 | 9.533 | 11.828 | 200/200 (100.0%) | 135.49 | 241.91 | 5.822 | 0.431 | 9.325 |
| H3 | 0.658975 | 0.486057 | 7.329 | 6.736 | 10.831 | 12.682 | 200/200 (100.0%) | 132.91 | 245.24 | 6.159 | 0.431 | 9.325 |
| H4 | 0.649461 | 0.397215 | 6.195 | 5.479 | 10.430 | 12.513 | 145/200 (72.5%) | 132.49 | 237.04 | 6.388 | 0.431 | 9.325 |
| H5 | 0.649492 | 0.419232 | 6.323 | 5.646 | 10.430 | 12.513 | 17/200 (8.5%) | 133.16 | 239.02 | 6.325 | 0.431 | 10.333 |

## Generation truncation

The cap was 128 new tokens per segment. Cells show truncated recordings / truncated segments. Per evaluation, dev-clean scored 2,703 recordings and 2,712 segments. Dev-other scored 2,864 recordings and 2,871 segments. In dev-other, one truncation corresponds to 0.0349% of recordings and 0.0348% of segments. Two correspond to 0.0698% and 0.0697%, respectively.

| Run | Step | Dev-clean | Dev-other | Combined |
|---|---:|---:|---:|---:|
| E0 | 0 | 0 / 0 | 1 / 1 | 1 / 1 |
| E1 pilot | 50 | 0 / 0 | 2 / 2 | 2 / 2 |
| H1 | 100 | 0 / 0 | 0 / 0 | 0 / 0 |
| H1 | 200 | 0 / 0 | 1 / 1 | 1 / 1 |
| H2 | 100 | 0 / 0 | 1 / 1 | 1 / 1 |
| H2 | 200 | 0 / 0 | 0 / 0 | 0 / 0 |
| H3 | 100 | 0 / 0 | 0 / 0 | 0 / 0 |
| H3 | 200 | 0 / 0 | 0 / 0 | 0 / 0 |
| H4 | 100 | 0 / 0 | 0 / 0 | 0 / 0 |
| H4 | 200 | 0 / 0 | 1 / 1 | 1 / 1 |
| H5 | 100 | 0 / 0 | 0 / 0 | 0 / 0 |
| H5 | 200 | 0 / 0 | 1 / 1 | 1 / 1 |

## Interpretation

- Within this sweep, learning-rate variation had a larger observed effect on validation WER than clipping-threshold variation at `1e-6`. H2 reached a last-20 training loss of 0.179826 yet had the worst sweep validation WER at step 200.
- H1, H3, H4, and H5 finished close to E0 on combined WER. At `1e-6`, thresholds 1, 5, and 10 produced similar WER despite clipping 100%, 72.5%, and 8.5% of updates.
- H4 is the pragmatic configuration for the campaign. H1 had three fewer combined word errors at step 200, and this single-seed comparison provides no statistical evidence that H4 improves on H1.
- The sweep used only E1 and seed 42. Choosing settings on E1 may favor it in the arm comparison. The observed loss and WER patterns do not establish a causal mechanism.

## Campaign budget estimate

H4 spent 132.49 seconds on training, about 24 example presentations and 965 target tokens per training second. A full dev-clean/dev-other evaluation averaged 118.52 seconds in H4. Nine runs with four development checkpoints each, plus the 122.30-second E0 development pass, project to about **93 minutes** before process startup, checkpoint I/O, or contention. Budget **95–105 minutes** with the existing feature caches and similar MPS performance.

Each model-only checkpoint was 151,101,937 bytes and the latest resumable checkpoint was 453,333,891 bytes. Four model checkpoints and one latest checkpoint per run give **9.52 GB** for nine runs, before reports and transient atomic writes. Allow **11 GB of additional free disk** with existing caches. Shared training and development feature caches occupy about **6.56 GB**. The clean training Parquet shards occupy **6.43 GB** separately. Actual wall time and space will depend on the host and filesystem.
