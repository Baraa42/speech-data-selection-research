# Quality–Diversity Trade-offs in Low-Resource Speech Data Selection

[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25180483.svg)](https://doi.org/10.5281/zenodo.25180483)

**A controlled study of Whisper fine-tuning**

[Elbaraa Elalami (ORCID)](https://orcid.org/0009-0006-9161-5837) · Independent Researcher · December 12, 2026

[Research report (PDF)](docs/research_report.pdf) · [Markdown](docs/research_report.md) · [Publication tables](docs/figures/final/tables.md) · [Downloadable results and provenance](results/README.md)

## Research question

With a fixed two-hour budget for labeled adaptation audio, does quality-aware selection improve a pretrained speech recognizer? Selecting higher-scoring recordings can concentrate training on fewer speakers. This study compares three selection policies and examines how their ranking changes across speakers, evaluation splits and generation failures.

## Study design

We sampled a speaker-proportional 20-hour candidate pool from LibriSpeech train-clean-100. The composite score combines normalized ranks of estimated SNR and speech activity with a clipping penalty. We formed three fixed two-hour subsets from the same scored pool. **E1** orders utterances randomly, **E2** takes the highest-scoring utterances, and **E3** combines an approximately 84-minute high-quality core from E2 with randomly ordered eligible material outside E2. The two randomized orderings use selection seed 42. E2 and E3 intentionally share about 84 minutes.

Each strategy used three new Whisper Tiny.en full fine-tuning runs at training seeds 42, 43 and 44. All used the same pretrained weights, 200-update budget and H4 configuration selected on development data. The final step-200 checkpoints and the pretrained baseline E0 used identical greedy decoding and text normalization. Combined corpus WER pools exact edit and reference-word counts from test-clean and test-other. The paired speaker bootstrap averages training-seed error counts before resampling and stratifies by test split.

## Final held-out results

| Arm | Test-clean WER | Test-other WER | Combined WER |
| --- | ---: | ---: | ---: |
| E0 · Pretrained | 5.6122% | 14.1201% | 9.8604% |
| E1 · Random | 5.8260% | 13.7747% | 9.7949% |
| E2 · Top quality | 5.8046% | 13.4980% | 9.6460% |
| E3 · Mixed | 5.7581% | 13.4866% | 9.6171% |

The fine-tuned entries are means of three seeds. E0 is a single evaluation. The test corpus contains 105,909 normalized reference words.

![Final held-out WER by split, arm and training seed. Whiskers show sample standard deviations.](docs/figures/final/04_heldout_wer.png)

On the combined corpus, E2 and E3 improved WER relative to E1 by **0.14887** and **0.17783 percentage points**, respectively. Both nominal 95% paired speaker-bootstrap intervals and post-hoc Bonferroni-adjusted intervals exclude zero for these comparisons. E3 had the best point estimate. Its estimated 0.02896-point advantage over E2 remains statistically inconclusive. All three combined comparisons with E0 have intervals that include zero.

![Combined WER differences with nominal and post-hoc adjusted paired speaker-bootstrap intervals.](docs/figures/final/05_paired_wer_forest.png)

All fine-tuned arms improved test-other and degraded test-clean descriptively relative to E0. Fewer insertions account for most of the test-other gains. The entry ordering among fine-tuned arms survived removal of any one speaker and an exploratory exclusion of the same six truncation-flagged recordings. That exclusion substantially reduced the apparent gains over E0.

The intervals apply to the trained models and fixed subsets. Each policy has one realized subset and three training seeds, and the hyperparameter sweep used E1 and a single seed. Acoustic quality, speaker coverage and transcript composition vary together across the arms. The study examines one English model size, one read-speech domain and one adaptation budget. Truncation flags capture generation that hits the token cap without EOS and cover only one failure mode.

[Supplementary figures](docs/figures/final/) · [Experimental design](docs/experimental_design.md) · [Fine-tuning protocol](docs/finetuning_design.md) · [Development sweep](docs/hyperparameter_analysis.md) · [Statistical methods](docs/statistical_analysis.md)

## Repository structure

| Path | Contents |
| --- | --- |
| [`src/speech_selection/`](src/speech_selection/) | Dataset construction, quality scoring, selection, training, evaluation, statistics and figure generation |
| [`configs/controlled_campaign.json`](configs/controlled_campaign.json) | Frozen hyperparameters, model revision, selection hashes and development fingerprints |
| [`docs/`](docs/) | Research report, methodology and publication figures |
| [`results/publication/`](results/publication/) | Compact aggregate JSON, CSVs, provenance and file checksums |
| [`results/historical_source/`](results/historical_source/) | Recovered source files and verified historical environment reconstruction |
| [`scripts/`](scripts/) | Publication bundle exporter |
| [`tests/`](tests/) | Offline regression tests and opt-in feature-extractor agreement tests |
| [`notebooks/`](notebooks/) | Exploratory notebooks |
| `data/`, `runs/` | Local corpus, caches and experiment outputs, excluded from version control |

## Reproduction

### Inspect the released results

Read the [results guide](results/README.md) to verify bundle checksums and recompute held-out WER from exact counts. The published summaries also support recomputing per-arm means and standard deviations and checking the reported interval endpoints, rate decompositions and sensitivity results. The downloadable figures and report are ready to read. This path requires ordinary Python or a spreadsheet and no model assets.

### Verify the implementation

Use uv and Python 3.12. The lockfile fixes the environment. The complete suite, including the synthetic Whisper feature-extractor tests, runs without downloading models or datasets.

```sh
uv sync --locked
uv run --locked pytest -m 'integration or not integration'
uv run --locked ruff check src tests scripts
uv run --locked ruff format --check src tests scripts
```

### Recreate the campaign from source data

Start in a fresh checkout with separate local output directories. The following sequence prepares the pinned data and the development features, runs the frozen H4 campaign, scores the final checkpoints and computes the speaker bootstrap on the new predictions. The commands download corpus and model assets as needed. Use the [development sweep settings](docs/hyperparameter_analysis.md) separately to recreate the exploratory pilot and H1–H5 artifacts.

```sh
uv run --locked python -m speech_selection.candidates
uv run --locked python -m speech_selection.candidate_quality
uv run --locked python -m speech_selection.selection --seed 42
uv run --locked python - <<'PY'
from pathlib import Path
from speech_selection.evaluation import prepare_evaluation_cache

cache = Path("data/librispeech/train-clean-100/evaluation_features")
for split in ("dev-clean", "dev-other"):
    prepare_evaluation_cache(split, cache)
PY
uv run --locked python -m speech_selection.campaign
uv run --locked python -m speech_selection.campaign_analysis
uv run --locked python -m speech_selection.heldout_campaign
uv run --locked python -m speech_selection.statistical_analysis
```

Given the full local artifacts, regenerate the figures and the public bundle into new folders. Building the PDF needs Tectonic and the figure PDFs supplied in `docs/figures/final/`.

```sh
uv run --locked python -m speech_selection.report_figures --output-dir /tmp/speech-figures-new
uv run --locked python scripts/export_publication_results.py --output-dir /tmp/speech-results-new
(cd docs && tectonic research_report.tex)
```

The [historical source archive](results/historical_source/README.md) reconstructs and verifies the exact recorded Python source trees and lockfiles for the development and held-out runs.

### Hardware and storage

The reference campaign ran in FP32 on an Apple M5 Pro using PyTorch MPS with 48 GiB of unified memory. The recorded development training and evaluation accounted for about 92 minutes. Held-out evaluation accounted for about 20 minutes. These times exclude parts of setup and depend on hardware and cache availability. The saved controlled checkpoints occupy about 9.5 GB. The local dataset directory, including features, occupied about 19 GiB. Allow roughly 35 GiB of free space for the full pipeline and transient writes, with more space for retained exploratory runs. CPU or CUDA runs with different settings represent a separate replication from the frozen MPS campaign.

## Citation

Cite the [version 1.0.0 preprint](https://doi.org/10.5281/zenodo.25180483) for the results reported here. The [concept DOI](https://doi.org/10.5281/zenodo.25180482) identifies the paper across versions. Machine-readable metadata is in [`CITATION.cff`](CITATION.cff).

**APA**

Elalami, E. (2026). *Quality–diversity trade-offs in low-resource speech data selection: A controlled study of Whisper fine-tuning* [Preprint]. Zenodo. [https://doi.org/10.5281/zenodo.25180483](https://doi.org/10.5281/zenodo.25180483)

**BibTeX**

```bibtex
@misc{elalami2026qualitydiversity,
  author    = {Elalami, Elbaraa},
  title     = {Quality--Diversity Trade-offs in Low-Resource Speech Data Selection: A Controlled Study of {Whisper} Fine-Tuning},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  note      = {Preprint, version 1.0.0},
  doi       = {10.5281/zenodo.25180483},
  url       = {https://doi.org/10.5281/zenodo.25180483}
}
```

## License

The [Zenodo preprint](https://doi.org/10.5281/zenodo.25180483) is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original project code is released under the [MIT license](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for LibriSpeech, Whisper and dependency terms.
