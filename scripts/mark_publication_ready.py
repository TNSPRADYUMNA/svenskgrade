"""Seal the evaluated artifacts after the paper's rendered pages were inspected."""

import argparse
import json
import re
from pathlib import Path

from sg.audit import audit_data
from sg.common import ROOT, save_json, sha256

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-reviewed", action="store_true", required=True)
    args = parser.parse_args()
    audit_data()
    for directory in (ROOT / "model", ROOT / "cards"):
        for path in directory.rglob("*"):
            if (
                path.is_file()
                and path.suffix not in {".safetensors", ".onnx", ".pdf"}
                and re.search(rb"hf_[A-Za-z0-9]{20,}", path.read_bytes())
            ):
                raise ValueError(
                    f"Potential credential found in publication file: {path.name}"
                )
    selection = json.loads(
        (ROOT / "results/selection.json").read_text(encoding="utf-8")
    )
    if sha256(ROOT / "model/model.safetensors") != selection["model_sha256"]:
        raise ValueError("Model differs from frozen selection")
    names = [
        "model/model.safetensors",
        "model/model.onnx",
        "model/onnx-provenance.json",
        "model/onnx-parity.json",
        "model/config.json",
        "model/tokenizer_config.json",
        "model/vocab.txt",
        "model/experiment.json",
        "model/training-selection.jsonl",
        "cards/model.md",
        "cards/dataset.md",
        "data/processed/train.jsonl",
        "data/processed/validation.jsonl",
        "data/processed/test.jsonl",
        "data/processed/provenance.json",
        "results/public-test.json",
        "results/dalaj-test.json",
        "results/selection.json",
        "results/experiment-plan.json",
        "results/ablation-results.json",
        "results/inference-profile.json",
        "results/public-misses.json",
        "paper/paper.pdf",
        "LICENSE",
        "NOTICE.md",
    ]
    save_json(
        ROOT / "cache/publish-ready.json",
        {
            "sha256": {name: sha256(ROOT / name) for name in names},
            "paper_rendered_and_reviewed": True,
        },
    )
    print("Reviewed publication bundle sealed")
