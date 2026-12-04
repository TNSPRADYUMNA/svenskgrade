"""Freeze the best completed corrected-data candidate using validation only."""

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from sg.common import ROOT, save_json, sha256


if __name__ == "__main__":
    results = json.loads(
        (ROOT / "results/ablation-results.json").read_text(encoding="utf-8")
    )
    plan = json.loads(
        (ROOT / "results/experiment-plan.json").read_text(encoding="utf-8")
    )
    if len(results["runs"]) != len(plan["runs"]) or results["plan_sha256"] != sha256(
        ROOT / "results/experiment-plan.json"
    ):
        raise ValueError("The registered experiment plan has not finished")
    expected_data = results["runs"][0]["configuration"]["data_sha256"]
    if expected_data["train"] != plan["data_sha256"] or any(
        run["configuration"]["data_sha256"] != expected_data for run in results["runs"]
    ):
        raise ValueError(
            "Candidate data fingerprints do not match the registered experiment pool"
        )
    winner = max(
        results["runs"],
        key=lambda run: (run["best"]["validation"]["roc_auc"], run["name"]),
    )
    experiment = ROOT / "checkpoints" / ("v2-" + winner["name"])
    if sha256(experiment / "best/model.safetensors") != winner["model_sha256"]:
        raise ValueError("Candidate weights changed")
    destination = ROOT / "model"
    archive = ROOT / "cache/v1-model"
    for path in (destination, archive):
        if not path.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError("Release path escaped the workspace")
    if archive.exists():
        raise FileExistsError(
            "v2 selection was already attempted; inspect before replacing a release"
        )
    if destination.exists():
        destination.rename(archive)
    shutil.copytree(experiment / "best", destination)
    for name in ("training-selection.jsonl", "history.json", "environment.txt"):
        shutil.copy2(experiment / name, destination / name)
    configuration = winner["configuration"]
    save_json(
        ROOT / "results/selection.json",
        {
            "frozen_at": datetime.now(timezone.utc).isoformat(),
            "experiment": winner["name"],
            "best_epoch": configuration["best_epoch"],
            "validation": winner["best"]["validation"],
            "model_sha256": winner["model_sha256"],
            "training_selection_sha256": sha256(
                destination / "training-selection.jsonl"
            ),
            "selection_rule": plan["selection_rule"],
            "plan_sha256": results["plan_sha256"],
            "public_test_disclosure": "The previous release's DaLAJ and public assignment tests had already been evaluated. Neither test is used by this selection script or training. Revised test evaluations are post-selection diagnostics, not newly unseen tests.",
        },
    )
    shutil.copy2(experiment / "history.json", ROOT / "results/training-history.json")
    shutil.copy2(
        experiment / "training_config.json", ROOT / "results/training-config.json"
    )
    print(
        json.dumps(
            {"selected": winner["name"], "validation": winner["best"]["validation"]}
        )
    )
