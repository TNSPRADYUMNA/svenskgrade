"""Run the pinned organizer harness unchanged after model selection is frozen."""

import json
from pathlib import Path
import re
import subprocess
import sys

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from sg.common import ROOT, read_jsonl, save_json, sha256
from scripts.prepare_data import normalize

if __name__ == "__main__":
    selection = json.loads(
        (ROOT / "results/selection.json").read_text(encoding="utf-8")
    )
    if sha256(ROOT / "model/model.safetensors") != selection["model_sha256"]:
        raise ValueError("Selected model weights changed before organizer evaluation")
    subprocess.run(
        [sys.executable, "-m", "scripts.fetch_public_test"], check=True, cwd=ROOT
    )
    folder = ROOT / "cache/organizer"
    command = [
        sys.executable,
        str(folder / "evaluate.py"),
        "--repo",
        str(ROOT),
        "--input",
        str(folder / "data/test.jsonl"),
        "--labels",
        str(folder / "data/test_labels.jsonl"),
        "--output",
        str(ROOT / "results/public-test.scores.jsonl"),
    ]
    result = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=1800,
    )
    (ROOT / "results/organizer-evaluation.txt").write_text(
        result.stdout + result.stderr, encoding="utf-8", newline="\n"
    )
    match = re.search(
        r"\|\s*([+-]?[0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|",
        result.stdout,
    )
    if match is None:
        raise ValueError("Could not parse organizer metric table")
    gold = {row["id"]: row for row in read_jsonl(folder / "data/test_labels.jsonl")}
    inputs = read_jsonl(folder / "data/test.jsonl")
    predictions = read_jsonl(ROOT / "results/public-test.scores.jsonl")
    if [row["id"] for row in inputs] != [row["id"] for row in predictions]:
        raise ValueError("Organizer output order differs from input order")
    scores = [row["score"] for row in predictions]
    metrics = {
        "samples": len(predictions),
        "spearman": float(
            spearmanr(
                [gold[row["id"]]["score"] for row in predictions], scores
            ).statistic
        ),
        "roc_auc": float(
            roc_auc_score(
                [gold[row["id"]]["label"] == "good" for row in predictions], scores
            )
        ),
        "organizer_reported_seconds": float(match[3]),
        "organizer_reported_samples_per_minute": float(match[4]),
        "timing_scope": "Unmodified organizer evaluate.py; cold predict.py subprocess including model loading; printed time rounded to 0.1 second",
        "model_sha256": selection["model_sha256"],
        "onnx_sha256": (
            sha256(ROOT / "model/model.onnx")
            if (ROOT / "model/model.onnx").exists()
            else None
        ),
        "runtime": "Default predictor automatic device/backend policy; recorded run on CPU uses FP32 ONNX",
    }
    save_json(ROOT / "results/public-test.json", metrics)
    training = read_jsonl(ROOT / "data/processed/train.jsonl")
    train_texts = {normalize(row["text"]).casefold() for row in training}
    overlaps = [
        row["id"] for row in inputs if normalize(row["text"]).casefold() in train_texts
    ]
    save_json(
        ROOT / "results/public-overlap-audit.json",
        {
            "exact_normalized_training_matches": overlaps,
            "count": len(overlaps),
            "scope": "Audit performed after checkpoint freeze; organizer examples were never used for training",
        },
    )
    errors = []
    for original, prediction in zip(inputs, predictions):
        target = gold[original["id"]]
        errors.append(
            {
                "id": original["id"],
                "score": target["score"],
                "label": target["label"],
                "prediction": prediction["score"],
                "absolute_error": abs(prediction["score"] - target["score"]),
            }
        )
    # Organizer texts remain in cache; published diagnostics contain only IDs and numeric outcomes.
    save_json(
        ROOT / "results/public-error-analysis.json",
        sorted(errors, key=lambda row: row["absolute_error"], reverse=True)[:6],
    )
    print(result.stdout)
    print(json.dumps(metrics, indent=2))
