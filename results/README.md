# Publication results

The [publication bundle](publication/) contains exact aggregate counts and full-precision values for the December 2026 study. The [report](../docs/research_report.pdf) explains the estimands, and the [Markdown tables](../docs/figures/final/tables.md) provide rounded values for reading.

| File | Contents |
| --- | --- |
| [`provenance.json`](publication/provenance.json) | Frozen configuration and original input hashes, model and dataset revisions, selection manifest hashes, split fingerprints, checkpoint hashes, hardware and software versions |
| [`dataset_selection.json`](publication/dataset_selection.json), [`selection_subsets.csv`](publication/selection_subsets.csv) | Candidate and quality audits, subset composition, and intentional overlap |
| [`hyperparameter_summary.json`](publication/hyperparameter_summary.json), [`hyperparameter_wer.csv`](publication/hyperparameter_wer.csv) | Development pilot and H1–H5 metrics and final-window training diagnostics |
| [`development_summary.json`](publication/development_summary.json), [`development_wer.csv`](publication/development_wer.csv) | Development trajectories and per-run training totals |
| [`heldout_summary.json`](publication/heldout_summary.json), [`corpus_by_run.csv`](publication/corpus_by_run.csv) | Held-out WER, exact edit and reference counts, and per-run results |
| [`statistical_summary.json`](publication/statistical_summary.json), [`bootstrap.csv`](publication/bootstrap.csv), [`bonferroni.csv`](publication/bonferroni.csv) | Paired contrasts, nominal and adjusted intervals, speaker outcome counts, and aggregate sensitivity tables |
| [`SHA256SUMS`](publication/SHA256SUMS) | SHA-256 checksums for the exported JSON and CSV files |

## What can be reproduced from the bundle

The exact split-level and combined WERs, arm means and sample standard deviations can be recomputed from the public counts. The bundle exposes the saved bootstrap endpoints, error rate changes, leave-one-speaker-out ranges and filtered WER counts for inspection and independent tabulation. Check file integrity with `(cd results/publication && shasum -a 256 -c SHA256SUMS)` on macOS or `sha256sum -c SHA256SUMS` from the same directory on Linux.

For example, this standard-library calculation pools held-out counts, checks each model's combined denominator and output, then reports the arm means.

```sh
python3 - <<'PY'
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

data = json.loads(Path("results/publication/heldout_summary.json").read_text())
arms = defaultdict(list)
for run in data["runs"]:
    clean, other = (run["metrics"][split] for split in ("test-clean", "test-other"))
    errors = clean["total_errors"] + other["total_errors"]
    words = clean["total_words"] + other["total_words"]
    combined = run["metrics"]["combined"]
    assert (errors, words) == (combined["total_errors"], combined["total_words"])
    arms[run["arm"]].append(100 * errors / words)

for arm, scores in arms.items():
    variation = f" ± {stdev(scores):.4f}" if len(scores) > 1 else ""
    print(f"{arm}: {mean(scores):.4f}{variation}% corpus WER")
PY
```

Resampling speakers from scratch, revisiting individual errors, deriving the truncation union and recreating the full figure set require the original local analysis or evaluation artifacts. Rebuilding the training subsets and rerunning training or inference requires the pinned corpus and model. The public export excludes audio, feature caches, checkpoints, prediction text and per-recording tables. The SHA-256 values in `original_input_sha256` identify the original local inputs. The separate `SHA256SUMS` file verifies the exported aggregate files, whose byte representations can differ after trimming local-only fields. See the [repository reproduction instructions](../README.md#reproduction) for the full pipeline and export command.

The [historical source archive](historical_source/README.md) supplies the exact versions of `asr.py` and `decode_benchmark.py` used in both phases. The archived files and recorded base revisions reproduce both source fingerprints and both lockfile hashes. The archive gives separate worktree instructions for recreating the dependency environments and describes the limits of experimental replay.
