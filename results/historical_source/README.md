# Historical source and environment reconstruction

The two files in [`overlay/src/speech_selection/`](overlay/src/speech_selection/) were recovered from the local working tree and copied byte for byte. The [archive checksums](SHA256SUMS) cover both files. The base Git commits alone produce different source digests. Applying these files to each base reproduces both original digests recorded in the [publication provenance](../publication/provenance.json).

| Phase | Recorded Git commit | Rewritten Git commit | Verified historical source-tree SHA-256 |
| --- | --- | --- | --- |
| Controlled development campaign | `08630e716dd71c6544f060cc3b5a7970e957fd46` | `83abffa81cca7fdd19d6bb5b19e182c7b89ade83` | `0f0f39a1dcbb8bc2d2f8d17d8b7034c44f681c1c80957359dca120f5a4812d6b` |
| Held-out evaluation runtime | `c8e75e69702579ee48863b5609c1cb039801d87d` | `328389bbe10d1b4d6385f1fc181292c9600d22ae` | `666bae7bbcf02f0789cad02810183a730f3c893b485a5bef56dd05cbb00ac929` |

The publication provenance retains the original commit IDs. The verifier reads the [two-commit mapping](../../scripts/historical_commits.json) to locate the equivalent commits in the rewritten history. It checks the overlays, reconstructed Python source trees and historical lockfiles against the recorded SHA-256 values.

Run the verifier from `main` in a full Git clone with Python 3 and Git. The `v1.0.0` tag preserves the original verifier, which expects the original commit IDs. In the rewritten history, use `main` to verify the same published archive and provenance. A source ZIP or shallow clone without both historical commits is insufficient.

```sh
python3 scripts/verify_historical_source.py
```

To materialize the original sources and install the locked dependencies, use separate detached worktrees. Run from the same `main` checkout. Each worktree uses its historical `uv.lock`.

```sh
release="$(git rev-parse --show-toplevel)"
replay="$(mktemp -d)"
overlay="$release/results/historical_source/overlay/src/speech_selection"

git worktree add --detach "$replay/development" 83abffa81cca7fdd19d6bb5b19e182c7b89ade83
git worktree add --detach "$replay/heldout" 328389bbe10d1b4d6385f1fc181292c9600d22ae

for phase in development heldout; do
  cp "$overlay/asr.py" "$overlay/decode_benchmark.py" "$replay/$phase/src/speech_selection/"
  (cd "$replay/$phase" && uv sync --locked --python 3.12.15)
done
```

Both phases recorded Python 3.12.15, PyTorch 2.15.0 and Transformers 5.24.1, with FP32 on Apple M5 Pro MPS. The [frozen configuration](../../configs/controlled_campaign.json) and [provenance](../publication/provenance.json) identify the model revision, dataset revision, manifest hashes and feature split fingerprints. The hold-out launcher also requires the matching development campaign outputs and final checkpoints. These assets and caches are outside the public bundle.

The archive verifies the exact historical Python source trees and dependency lockfiles. The saved hardware signature does not pin the macOS build or MPS driver, and this reconstruction does not verify byte-identical training or inference outputs on a new system. The held-out execution source and lock state can be reconstructed without launching an experiment.
