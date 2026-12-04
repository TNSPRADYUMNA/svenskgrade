"""Complete local evaluation/report artifacts after all registered runs finish.

This never uploads files. PDF review and publication remain explicit final steps.
"""

import argparse
import json
import subprocess
import sys
import time

from sg.common import ROOT


def experiments_complete():
    try:
        plan = json.loads(
            (ROOT / "results/experiment-plan.json").read_text(encoding="utf-8")
        )
        results = json.loads(
            (ROOT / "results/ablation-results.json").read_text(encoding="utf-8")
        )
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    return {row["name"] for row in results["runs"]} == {
        row["name"] for row in plan["runs"]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    deadline = time.monotonic() + 4 * 3600
    while not experiments_complete():
        if not args.wait:
            parser.error("Registered experiments have not all completed")
        if time.monotonic() > deadline:
            raise TimeoutError(
                "Training did not finish within four hours; inspect logs"
            )
        time.sleep(5)
    for step in (
        "select_model",
        "export_onnx",
        "evaluate_local",
        "evaluate_organizer",
        "public_diagnostics",
        "analyze_errors",
        "profile_inference",
        "build_release_notes",
        "build_report",
    ):
        print("Running " + step, flush=True)
        subprocess.run([sys.executable, "-m", "scripts." + step], cwd=ROOT, check=True)
    from scripts.publish_dataset import stage_dataset

    stage_dataset(ROOT / "model/training-selection.jsonl")
    print(
        "Local artifacts complete. Render/review the paper before publishing.",
        flush=True,
    )
