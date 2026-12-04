"""Fetch the organizer's pinned public interface test only after checkpoint selection."""

from pathlib import Path
import urllib.request

from sg.common import ROOT, SETTINGS, save_json, sha256

if __name__ == "__main__":
    directory = ROOT / "cache/organizer"
    files = ["evaluate.py", "data/test.jsonl", "data/test_labels.jsonl"]
    hashes = {}
    for name in files:
        destination = directory / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/nicher92/swedish_correctness_classifier/{SETTINGS['starter_revision']}/{name}"
        with urllib.request.urlopen(url, timeout=120) as response:
            destination.write_bytes(response.read())
        hashes[name] = sha256(destination)
    save_json(
        directory / "provenance.json",
        {
            "repository": "nicher92/swedish_correctness_classifier",
            "revision": SETTINGS["starter_revision"],
            "sha256": hashes,
        },
    )
    print(directory)
