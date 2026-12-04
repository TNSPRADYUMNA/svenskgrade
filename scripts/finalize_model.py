"""Freeze the validation-selected checkpoint before any organizer-test evaluation."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from sg.common import ROOT, save_json, sha256

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="checkpoints/electra-main")
    args = parser.parse_args()
    experiment = Path(args.experiment)
    history = json.loads((experiment / "history.json").read_text(encoding="utf-8"))
    configuration = json.loads(
        (experiment / "training_config.json").read_text(encoding="utf-8")
    )
    if len(history) != configuration["epochs"]:
        raise ValueError("Training has not completed all declared epochs")
    if (ROOT / "results/selection.json").exists():
        raise FileExistsError(
            "A model selection has already been frozen; preserve it for evaluation"
        )
    destination = ROOT / "model"
    if destination.exists():
        raise FileExistsError("Model directory already exists")
    shutil.copytree(experiment / "best", destination)
    shutil.copy2(
        experiment / "training-selection.jsonl",
        destination / "training-selection.jsonl",
    )
    shutil.copy2(experiment / "history.json", destination / "history.json")
    shutil.copy2(experiment / "environment.txt", destination / "environment.txt")
    best = next(row for row in history if row["epoch"] == configuration["best_epoch"])
    save_json(
        ROOT / "results/selection.json",
        {
            "frozen_at": datetime.now(timezone.utc).isoformat(),
            "best_epoch": configuration["best_epoch"],
            "validation": best["validation"],
            "model_sha256": sha256(destination / "model.safetensors"),
            "training_selection_sha256": sha256(
                destination / "training-selection.jsonl"
            ),
            "selection_rule": "Highest DaLAJ validation ROC-AUC; no organizer test used",
        },
    )
    shutil.copy2(experiment / "history.json", ROOT / "results/training-history.json")
    shutil.copy2(
        experiment / "training_config.json", ROOT / "results/training-config.json"
    )
    print(destination)
