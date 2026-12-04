"""Measure complete cold subprocesses and their import/load/inference stages."""

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time

from sg.common import ROOT, read_jsonl, save_json, write_jsonl, sha256, cpu_name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    rows = read_jsonl(ROOT / "data/processed/validation.jsonl")[:120]
    inputs = ROOT / "cache/profile.inputs.jsonl"
    write_jsonl(inputs, [{"id": row["id"], "text": row["text"]} for row in rows])
    result = {
        "model_sha256": sha256(ROOT / "model/model.safetensors"),
        "onnx_sha256": sha256(ROOT / "model/model.onnx"),
        "repeats": args.repeats,
        "inference_threads": 4,
        "batch_size": 32,
        "tokenizer_parallelism": "library default",
        "samples": len(rows),
        "cpu": cpu_name(),
        "platform": platform.platform(),
        "scope": f"Sequential cold subprocesses on the same 120 validation texts, local FP32 weights, no network. Repeats per backend: {args.repeats}. OS file caches are not flushed. Model-load timing includes deferred backend class imports. Not the organizer laptop benchmark.",
        "backends": {},
    }
    predictions = {}
    for backend in ("torch", "onnx"):
        runs = []
        for i in range(args.repeats):
            output = ROOT / f"cache/profile-{backend}.scores.jsonl"
            timing = ROOT / f"cache/profile-{backend}.json"
            start = time.perf_counter()
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "predict.py"),
                    "--input",
                    str(inputs),
                    "--output",
                    str(output),
                    "--backend",
                    backend,
                    "--device",
                    "cpu",
                    "--threads",
                    "4",
                    "--batch-size",
                    "32",
                    "--profile",
                    str(timing),
                ],
                cwd=ROOT,
                check=True,
            )
            wall = time.perf_counter() - start
            runs.append(
                {
                    **json.loads(timing.read_text(encoding="utf-8")),
                    "cold_wall_seconds": wall,
                    "samples_per_minute": len(rows) / wall * 60,
                }
            )
            predictions[backend] = read_jsonl(output)
        result["backends"][backend] = {
            "runs": runs,
            "median_cold_seconds": statistics.median(
                run["cold_wall_seconds"] for run in runs
            ),
            "median_samples_per_minute": statistics.median(
                run["samples_per_minute"] for run in runs
            ),
        }
    result["max_prediction_difference"] = max(
        abs(a["score"] - b["score"])
        for a, b in zip(predictions["torch"], predictions["onnx"])
    )
    if result["max_prediction_difference"] > 2e-5:
        raise ValueError("Runtime parity failed on validation texts")
    save_json(ROOT / "results/inference-profile.json", result)
    print(json.dumps(result, indent=2))
