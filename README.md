# Speech data selection for ASR

Does quality-aware selection of speech recordings improve automatic speech recognition (ASR) under a fixed fine-tuning budget? If the choice of recordings matters, a small training subset could make better use of limited GPU time.

The proposed study uses LibriSpeech and pretrained Whisper Tiny.en. It compares a pretrained baseline with fine-tuning on random, highest-quality, and mixed subsets drawn from a shared candidate pool. Word error rate (WER) on clean and challenging speech is the primary measure. See [the experimental design](docs/experimental_design.md) for hypotheses, controls, and open decisions.

## Setup

Use uv with Python 3.12. The project pins the Python minor version and records its development dependencies in `uv.lock`.

```sh
uv sync --locked
uv run python --version
uv run ruff check .
uv run ruff format --check .
uv run pytest --version
```

## Repository layout

| Path | Purpose |
|---|---|
| `src/speech_selection/` | Importable research package |
| `configs/` | YAML experiment configurations |
| `scripts/` | Experiment entry points |
| `notebooks/` | Interactive exploration |
| `tests/` | Tests for implemented functionality |
| `docs/` | Experimental design and research notes |
| `data/` | Local dataset storage |
| `results/` | Lightweight metrics, reports, and figures |

## Status

The repository scaffold is ready for review. Dataset exploration, model benchmarking, and experiments are pending.
