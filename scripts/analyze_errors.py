"""Describe measured error-category behavior without changing the selected model."""

import json
import re

from sklearn.metrics import roc_auc_score

from sg.common import ROOT, save_json


if __name__ == "__main__":
    rows = json.loads(
        (ROOT / "results/dalaj-test-examples.json").read_text(encoding="utf-8")
    )
    good = [row for row in rows if row["label"] == "good"]
    descriptions = {
        "M": "morphology",
        "S": "syntax",
        "O": "orthography",
        "L": "lexical choice",
        "P": "punctuation",
    }
    result = []
    for tag, name in descriptions.items():
        poor = [
            row
            for row in rows
            if row["label"] == "poor" and tag in re.split(r"[,\s]+", row["error_type"])
        ]
        if not poor:
            continue
        subset = good + poor
        result.append(
            {
                "category": tag,
                "description": name,
                "poor_examples": len(poor),
                "correct_reference_examples": len(good),
                "roc_auc_against_correct": float(
                    roc_auc_score(
                        [row["label"] == "good" for row in subset],
                        [row["prediction"] for row in subset],
                    )
                ),
                "mean_poor_score": sum(row["prediction"] for row in poor) / len(poor),
            }
        )
    save_json(
        ROOT / "results/error-categories.json",
        {
            "categories": result,
            "scope": "Overlapping source error tags; each compared with all retained correct DaLAJ test examples. Diagnostic only; no model retuning.",
        },
    )
    print(json.dumps(result, indent=2))
