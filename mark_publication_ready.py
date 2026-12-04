"""Seal the evaluated artifacts after the paper's rendered pages were inspected."""
import argparse
import json
from pathlib import Path

from sg.audit import audit_data
from sg.common import ROOT,save_json,sha256

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-reviewed",action="store_true",required=True)
    args = parser.parse_args()
    audit_data()
    selection = json.loads((ROOT/"results/selection.json").read_text())
    if sha256(ROOT/"model/model.safetensors") != selection["model_sha256"]:
        raise ValueError("Model differs from frozen selection")
    names = ["model/model.safetensors","model/config.json","model/tokenizer_config.json","model/vocab.txt",
             "model/experiment.json","model/training-selection.jsonl","cards/model.md","cards/dataset.md",
             "data/processed/train.jsonl","data/processed/validation.jsonl","data/processed/test.jsonl",
             "data/processed/provenance.json","results/public-test.json","results/dalaj-test.json","results/selection.json",
             "paper/paper.pdf","LICENSE","NOTICE.md"]
    save_json(ROOT/"cache/publish-ready.json",{"sha256":{name:sha256(ROOT/name) for name in names},"paper_rendered_and_reviewed":True})
    print("Reviewed publication bundle sealed")
