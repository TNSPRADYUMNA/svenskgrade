"""Run a preregistered CPU/GPU experiment plan; never reads organizer test data."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from sg.common import ROOT, save_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    plans = [
        ("reference", ["--epochs", "1"]),
        ("no-synthetic", ["--epochs", "1", "--exclude-synthetic"]),
        ("no-ranking", ["--epochs", "1", "--ranking-weight", "0"]),
        ("unfrozen", ["--epochs", "1", "--freeze-layers", "0"]),
        (
            "full-unfrozen",
            ["--epochs", "3", "--freeze-layers", "0", "--max-train-rows", "0"],
        ),
        # A bounded CPU feasibility pilot, explicitly not a matched architecture comparison.
        (
            "bert-base-pilot",
            [
                "--epochs",
                "1",
                "--max-train-rows",
                "4000",
                "--freeze-layers",
                "0",
                "--batch-size",
                "8",
                "--base-model",
                "cache/bert-base",
                "--base-revision",
                "ce7c3424687f042f1320e0528293d492c82918c4",
            ],
        ),
    ]
    plan_path = ROOT / "results/experiment-plan.json"
    plan = {
        "registered_at": datetime.now(timezone.utc).isoformat(),
        "device": args.device,
        "data_sha256": sha256(ROOT / "data/processed/train.jsonl"),
        "selection_rule": "Highest DaLAJ validation ROC-AUC among completed corrected-data candidates; no public-test selection",
        "protocol": "Three matched one-factor, one-epoch ablations against a one-epoch reference. Full-data candidate: three epochs. Larger BERT: 4000-row one-epoch CPU feasibility pilot; not a fair architecture comparison.",
        "runs": [{"name": name, "arguments": options} for name, options in plans],
    }
    if plan_path.exists():
        previous = json.loads(plan_path.read_text(encoding="utf-8"))
        comparable = json.loads(json.dumps(previous))
        # Older registrations serialized the identical local encoder as an
        # absolute Windows path. Normalize that spelling for portable replay.
        for run in comparable["runs"]:
            run["arguments"] = [
                (
                    "cache/bert-base"
                    if str(value).replace("\\", "/").endswith("/cache/bert-base")
                    else value
                )
                for value in run["arguments"]
            ]
        if any(
            comparable[key] != plan[key] for key in ("device", "data_sha256", "runs")
        ):
            raise ValueError("Experiment plan changed; preserve the original plan")
    else:
        save_json(plan_path, plan)
    summary = []
    for name, options in plans:
        destination = ROOT / "checkpoints" / ("v2-" + name)
        if not (destination / "history.json").exists():
            if destination.exists():
                raise RuntimeError(
                    f"Incomplete experiment requires investigation: {name}"
                )
            command = [
                sys.executable,
                "-m",
                "scripts.train",
                "--output",
                str(destination),
                "--device",
                args.device,
                *options,
            ]
            with (ROOT / "cache" / ("train-v2-" + name + ".log")).open(
                "w", encoding="utf-8"
            ) as log:
                subprocess.run(
                    command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True
                )
        configuration = json.loads(
            (destination / "training_config.json").read_text(encoding="utf-8")
        )
        if configuration["data_sha256"]["train"] != plan["data_sha256"]:
            raise ValueError(
                "Experiment used a different training pool from the registered plan"
            )
        if (
            summary
            and configuration["data_sha256"]
            != summary[0]["configuration"]["data_sha256"]
        ):
            raise ValueError(
                "Corpus fingerprints differ across the registered experiments"
            )
        history = json.loads((destination / "history.json").read_text(encoding="utf-8"))
        if len(history) != configuration["epochs"]:
            raise RuntimeError(f"Experiment has not completed: {name}")
        best = next(
            row for row in history if row["epoch"] == configuration["best_epoch"]
        )
        summary.append(
            {
                "name": name,
                "configuration": configuration,
                "history": history,
                "best": best,
                "model_sha256": sha256(destination / "best/model.safetensors"),
            }
        )
        save_json(
            ROOT / "results/ablation-results.json",
            {"plan_sha256": sha256(plan_path), "runs": summary},
        )
        print(
            json.dumps({"completed": name, "validation": best["validation"]}),
            flush=True,
        )


if __name__ == "__main__":
    main()
