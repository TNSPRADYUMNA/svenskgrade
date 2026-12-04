"""Measured report inputs shared by Markdown, model card and paper builders."""

import json

from .common import ROOT


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def bundle():
    return {
        "selection": read("results/selection.json"),
        "config": read("results/training-config.json"),
        "lexical": read("results/lexical-validation.json"),
        "dalaj": read("results/dalaj-test.json"),
        "public": read("results/public-test.json"),
        "misses": read("results/public-misses.json"),
        "previous": read("results/previous-release/public-misses.json"),
        "provenance": read("data/processed/provenance.json"),
        "ablation": read("results/ablation-results.json"),
        "profile": read("results/inference-profile.json"),
    }


def ablation_rows(data):
    return [
        [
            run["name"],
            run["configuration"]["selected_rows"],
            len(run["history"]),
            f'{run["best"]["validation"]["roc_auc"]:.4f}',
            f'{run["best"]["validation"]["spearman"]:.4f}',
        ]
        for run in data["ablation"]["runs"]
    ]


def ablation_findings(data):
    runs = {run["name"]: run for run in data["ablation"]["runs"]}
    reference = runs["reference"]["best"]["validation"]["roc_auc"]
    sentences = []
    for name, factor in [
        ("no-synthetic", "Removing synthetic examples"),
        ("no-ranking", "Removing ranking loss"),
        ("unfrozen", "Unfreezing all encoder layers"),
    ]:
        delta = runs[name]["best"]["validation"]["roc_auc"] - reference
        direction = "raised" if delta >= 0 else "lowered"
        sentences.append(
            f"{factor} {direction} one-epoch validation ROC-AUC by {abs(delta):.4f}."
        )
    sentences.append(
        "Synthetic data and ranking loss therefore did not help in these one-epoch, single-seed runs."
    )
    full = runs["full-unfrozen"]
    trajectory = ", ".join(
        f'{row["validation"]["roc_auc"]:.4f}' for row in full["history"]
    )
    sentences.append(
        f"Full-data validation ROC-AUC by epoch: {trajectory}; best epoch {full['configuration']['best_epoch']}."
    )
    if (
        full["history"][-1]["validation"]["roc_auc"]
        < full["best"]["validation"]["roc_auc"]
    ):
        sentences.append("The final epoch did not improve the selected checkpoint.")
    return (
        " ".join(sentences)
        + " The final model retains both components because the registered highest-validation-AUC selection rule selected the three-epoch full-data configuration among completed candidates. Matched full-data, three-epoch runs without synthetic data or ranking loss were not run; retaining them is not evidence of benefit at that budget. These single-seed comparisons do not establish significance. The smaller-data BERT pilot is not budget-matched and cannot isolate architecture effects."
    )


def markdown_table(headers, rows):
    return (
        "| "
        + " | ".join(headers)
        + " |\n| "
        + " | ".join("---" for _ in headers)
        + " |\n"
        + "".join(
            "| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |\n"
            for row in rows
        )
    )
