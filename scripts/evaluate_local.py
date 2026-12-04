"""Evaluate a frozen checkpoint with cold-start timing and per-example evidence."""

import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, roc_auc_score

from sg.common import ROOT, read_jsonl, save_json, write_jsonl, cpu_name


def evaluate(rows, output, prediction_output, model=None):
    input_path = Path(output).with_suffix(".inputs.jsonl")
    write_jsonl(input_path, [{"id": row["id"], "text": row["text"]} for row in rows])
    command = [
        sys.executable,
        str(ROOT / "predict.py"),
        "--input",
        str(input_path),
        "--output",
        str(prediction_output),
    ]
    if model:
        command.extend(["--model", str(model)])
    start = time.perf_counter()
    subprocess.run(command, check=True, timeout=1800)
    seconds = time.perf_counter() - start
    predictions = read_jsonl(prediction_output)
    if [row["id"] for row in predictions] != [row["id"] for row in rows]:
        raise ValueError("Prediction IDs or ordering differ from input")
    scores = [row["score"] for row in predictions]
    record = {
        "samples": len(rows),
        "spearman": float(spearmanr([row["score"] for row in rows], scores).statistic),
        "roc_auc": float(
            roc_auc_score([row["label"] == "good" for row in rows], scores)
        ),
        "mae": float(mean_absolute_error([row["score"] for row in rows], scores)),
        "cold_seconds": seconds,
        "samples_per_minute": len(rows) / seconds * 60,
        "platform": platform.platform(),
        "cpu": cpu_name(),
        "timing_scope": "Entire predict.py subprocess, including imports, model loading, tokenization and scoring",
    }
    save_json(output, record)
    save_json(
        Path(output).with_name(Path(output).stem + "-examples.json"),
        [
            {**row, "prediction": score, "absolute_error": abs(row["score"] - score)}
            for row, score in zip(rows, scores)
        ],
    )
    print(json.dumps(record, indent=2))
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed/test.jsonl")
    parser.add_argument("--output", default="results/dalaj-test.json")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    evaluate(
        read_jsonl(args.data),
        args.output,
        Path(args.output).with_suffix(".scores.jsonl"),
        args.model,
    )
