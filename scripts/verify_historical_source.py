"""Verify both historical source trees and lockfiles from Git and the saved overlays."""

import json
import subprocess
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results" / "historical_source"
PROVENANCE = ROOT / "results" / "publication" / "provenance.json"
COMMIT_MAP = Path(__file__).with_name("historical_commits.json")


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def verify() -> None:
    overlays = {}
    for line in (ARCHIVE / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        source_path = name.removeprefix("overlay/")
        payload = (ARCHIVE / name).read_bytes()
        if sha256(payload).hexdigest() != expected:
            raise ValueError(f"Archived overlay checksum differs for {source_path}")
        overlays[source_path] = expected

    commit_map = json.loads(COMMIT_MAP.read_bytes())
    provenance = json.loads(PROVENANCE.read_bytes())
    phases = {
        "development": provenance["development_campaign"],
        "heldout": provenance["heldout_campaign"]["evaluation_runtime"],
    }
    for phase, metadata in phases.items():
        recorded = metadata["git_commit"]
        commit = commit_map.get(recorded, recorded)
        paths = git(
            "ls-tree", "-r", "--name-only", "-z", commit, "src/speech_selection"
        )
        # This path set matches the campaign's nonrecursive Python source fingerprint.
        modules = [
            name
            for name in paths.decode().split("\0")
            if name.endswith(".py")
            and Path(name).parent.as_posix() == "src/speech_selection"
        ]
        if not overlays.keys() <= set(modules):
            raise ValueError(f"Overlay paths absent from the {phase} commit")
        source_hashes = {
            name: overlays[name]
            if name in overlays
            else sha256(git("show", f"{commit}:{name}")).hexdigest()
            for name in modules
        }
        encoded_hashes = json.dumps(
            source_hashes, sort_keys=True, allow_nan=False
        ).encode()
        source_digest = sha256(encoded_hashes).hexdigest()
        if source_digest != metadata["source_tree_sha256"]:
            raise ValueError(f"Reconstructed source digest differs for {phase}")
        if (
            sha256(git("show", f"{commit}:uv.lock")).hexdigest()
            != metadata["uv_lock_sha256"]
        ):
            raise ValueError(f"Historical lockfile checksum differs for {phase}")
        print(f"{phase}: recorded {recorded}, verified {commit}")
        print(f"  source tree SHA-256 {source_digest}")
        print(f"  uv.lock SHA-256 {metadata['uv_lock_sha256']}")


if __name__ == "__main__":
    verify()
