"""Write the final submission links only after successful Hub publication."""

import json

from sg.common import ROOT, save_json


if __name__ == "__main__":
    publication = json.loads((ROOT / "hub_manifest.json").read_text(encoding="utf-8"))
    if not publication.get("published"):
        raise ValueError("Model and dataset have not both been published")
    config = json.loads(
        (ROOT / "results/training-config.json").read_text(encoding="utf-8")
    )
    metrics = json.loads(
        (ROOT / "results/public-test.json").read_text(encoding="utf-8")
    )
    if config["parameters"] >= 1_300_000_000 or not (ROOT / "paper/paper.pdf").exists():
        raise ValueError("Parameter limit or required paper constraint failed")
    save_json(
        ROOT / "submission.json",
        {
            "github_repository": "https://github.com/TNSPRADYUMNA/svenskgrade",
            "model_id": publication["model_id"],
            "model_revision": publication["model_revision"],
            "dataset_ids": [publication["dataset_id"]],
            "dataset_revision": publication["dataset_revision"],
            "paper": "paper/paper.pdf",
            "parameters": config["parameters"],
            "public_test_results": metrics,
            "private_test_results": None,
        },
    )
    text = f"""# Submission

1. **Code:** https://github.com/TNSPRADYUMNA/svenskgrade
2. **Hugging Face model ID:** [`{publication['model_id']}`](https://huggingface.co/{publication['model_id']})
3. **Hugging Face dataset ID:** [`{publication['dataset_id']}`](https://huggingface.co/datasets/{publication['dataset_id']})
4. **Short paper:** [two-page report plus references](paper/paper.pdf)

Model revision: `{publication['model_revision']}`. Dataset revision: `{publication['dataset_revision']}`. Parameter count: **{config['parameters']:,}** (strictly below 1.3B).

## Required command

```bash
python predict.py --input test.jsonl --output scores.jsonl
```

The predictor preserves IDs, writes one finite 0–1 score per valid input record, and supports long texts with complete overlapping windows. See README for the pinned Python environment, from-scratch downstream training procedure, and exact data preparation.

## Measured public-test result

The unchanged organizer harness reported **Spearman {metrics['spearman']:.3f}**, **ROC-AUC {metrics['roc_auc']:.3f}**, and **{metrics['organizer_reported_samples_per_minute']:.0f} samples/minute**, including model loading. This was measured on the CPU documented in the paper. The 120-example public test was re-evaluated after validation-based model selection was frozen, but its examples/results were already inspected for the previous release. This is a diagnostic, not a newly unseen test. No public-test metric selected the checkpoint. No private-test result is available.

The training data uses real DaLAJ examples with expert binary annotations and explicitly tagged synthetic training-only edits. Numeric training scores are heuristic targets, not independently graded continuous human ratings. See [the experiment report](EXPERIMENTS.md) for limitations, failure analysis and raw evidence.
"""
    (ROOT / "SUBMISSION.md").write_text(text, encoding="utf-8", newline="\n")
    print("Submission manifest and links written")
