"""Generate submission documentation from actual frozen experiment results."""

import json
from pathlib import Path
import shutil

from sg.common import ROOT, SETTINGS, read_jsonl, save_json


def build():
    selection = json.loads((ROOT / "results/selection.json").read_text(encoding="utf-8"))
    configuration = json.loads((ROOT / "results/training-config.json").read_text(encoding="utf-8"))
    lexical = json.loads((ROOT / "results/lexical-validation.json").read_text(encoding="utf-8"))
    dalaj = json.loads((ROOT / "results/dalaj-test.json").read_text(encoding="utf-8"))
    public = json.loads((ROOT / "results/public-test.json").read_text(encoding="utf-8"))
    overlap = json.loads((ROOT / "results/public-overlap-audit.json").read_text(encoding="utf-8"))
    table = (
        "| Evaluation | Samples | Spearman | ROC-AUC |\n| --- | ---: | ---: | ---: |\n"
    )
    for name, result in [
        ("Lexical / DaLAJ validation", lexical),
        ("ELECTRA / DaLAJ validation", selection["validation"]),
        ("ELECTRA / cleaned DaLAJ test", dalaj),
        ("ELECTRA / organizer public test", public),
    ]:
        table += f"| {name} | {result['samples']:,} | {result['spearman']:.3f} | {result['roc_auc']:.3f} |\n"
    report = f"""# Measured experiments

## Protocol

The compact Swedish ELECTRA checkpoint has **{configuration['parameters']:,} parameters**, including its trained sequence-scoring head. It was adapted from the exact KBLab revision in `settings.json`, with {configuration['trainable_parameters']:,} trainable parameters. The base encoder is a public pretrained model; this experiment reproduces downstream adaptation, not upstream language-model pretraining.

The curated DaLAJ splits contain 38,278 / 4,536 / 4,228 rows. The model and lexical reference use the same **{configuration['selected_rows']:,} group-selected training examples**, and the selection IDs are published. Synthetic edits are confined to training. The organizer's starter examples are not used for training.

Three epochs were planned before looking at the organizer test. Checkpoint selection used only DaLAJ validation ROC-AUC. Epoch **{selection['best_epoch']}** was selected and frozen at `{selection['frozen_at']}` before the public test files were fetched. The frozen weight fingerprint is `{selection['model_sha256']}`.

## Results

{table}

The lexical reference uses character-word-boundary ngrams of length 3-5 and Ridge regression (alpha 10). The neural run uses soft-target binary cross entropy and within-group ranking, freezing embeddings and the first six encoder blocks. Hyperparameters were fixed for the three-epoch run rather than selected on the organizer test. All epoch validation results are retained in [training-history.json](results/training-history.json).

## Speed

The **unmodified organizer evaluate.py** reported **{public['organizer_reported_seconds']:.1f} seconds** and **{public['organizer_reported_samples_per_minute']:.0f} graded samples/minute** for 120 public examples, including Python imports, model loading, tokenization and inference. Its output rounds seconds to 0.1. Hardware: `{configuration['cpu']}`, `{configuration['platform']}`, CPU FP32, four PyTorch threads, prediction batch size 32. This is not a GPU measurement.

The cleaned DaLAJ test evaluation took {dalaj['cold_seconds']:.2f} seconds for {dalaj['samples']:,} texts ({dalaj['samples_per_minute']:.0f} samples/minute), also including cold subprocess startup. Different input lengths and sample counts make these two throughput figures workload-specific.

The organizer's externally reported starter baseline was Spearman 0.528 and ROC-AUC 0.783, with 714 samples/minute on its laptop. That baseline was not rerun on this machine; its speed is **not** a controlled comparison. Private held-out performance is unknown.

## Data and uncertainty

DaLAJ acceptability labels are binary. Scores 0.95 and 0.35 are heuristic regression targets, so DaLAJ Spearman measures association with a two-level mapping, not independent fine-grained human scoring. Synthetic edits may remain acceptable Swedish. Source train/dev annotations are noisy and correction grouping is limited to recoverable relationships. A single training seed does not quantify training variance. There were **{overlap['count']} exact normalized training-text matches** in the organizer public-test audit, performed after freezing the model.

The model may misjudge uncommon but correct phrases, lexical choice, spelling, punctuation and register. Windowed inference covers long inputs but may miss cross-window agreement and discourse errors. The report's scores should not be used as consequential assessments of individual learners.

## Evidence

- [Frozen checkpoint selection](results/selection.json)
- [Training configuration](results/training-config.json)
- [Neural validation history](results/training-history.json)
- [Lexical validation results](results/lexical-validation.json)
- [Cleaned DaLAJ test metrics](results/dalaj-test.json)
- [Organizer public-test metrics](results/public-test.json)
- [Original organizer harness output](results/organizer-evaluation.txt)
- [Public-test overlap audit](results/public-overlap-audit.json)
- [Numeric public-test error diagnostics](results/public-error-analysis.json)

Original organizer test texts remain in the local download cache. The training-data license and attribution are retained in [NOTICE.md](NOTICE.md). See [paper/paper.pdf](paper/paper.pdf) for the two-page technical report plus references.
"""
    (ROOT / "EXPERIMENTS.md").write_text(report, encoding="utf-8", newline="\n")
    card = f"""---
language:
- sv
license: mit
library_name: transformers
pipeline_tag: text-classification
base_model: KBLab/electra-small-swedish-cased-discriminator
datasets:
- pradyumna123456/svenskgrade-dalaj
tags:
- swedish
- grammaticality
- electra
- regression
---

# SvenskGrade: compact Swedish grammaticality scorer

A **{configuration['parameters']:,}-parameter** Swedish ELECTRA sequence scorer, fine-tuned from KBLab's public discriminator. This is an original downstream adaptation, not a reused task-specific checkpoint. The lower six blocks and embeddings were frozen, while the upper blocks and new head were trained.

## Usage

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_id = "pradyumna123456/svenskgrade-electra-small"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id).eval()
batch = tokenizer("Den gamla bron över älven renoverades förra sommaren.", return_tensors="pt")
with torch.inference_mode():
    score = torch.sigmoid(model(**batch).logits[0, 0]).item()
print(score)
```

The checkpoint returns one logit; **apply sigmoid** to obtain a score in [0,1]. Scores approximate weakly supervised grammatical acceptability, not calibrated human ratings. Use the repository's `predict.py` for complete overlapping-window handling of longer passages. Empty text is explicitly scored zero by that predictor.

## Data and training

Training data: [pradyumna123456/svenskgrade-dalaj](https://huggingface.co/datasets/pradyumna123456/svenskgrade-dalaj), derived from DaLAJ-GED-SuperLim 2.0 by Elena Volodina and Yousuf Ali Mohammed, Språkbanken Text, University of Gothenburg, CC BY 4.0. DOI: https://doi.org/10.23695/kxvz-tx42 . Original annotations are binary, mapped to targets 0.95/0.35. Group-related source variants are isolated across splits, contradictory normalized labels are removed and training-only synthetic edits are identified. Learner background metadata is omitted.

The model uses {configuration['selected_rows']:,} deterministic, whole-group-selected examples from the 38,278-row training pool. `training-selection.jsonl` lists their IDs. Seed 2026; AdamW 3e-5; three epochs; 24-example batches; gradient clipping 1.0; 10% warm-up/cosine decay; BCE with a 0.1-weight ranking loss. Validation ROC-AUC selected epoch {selection['best_epoch']}. Organizer test data was not used for training or checkpoint selection.

## Measured evaluation

{table}

The organizer's unchanged harness reported {public['organizer_reported_seconds']:.1f} seconds and {public['organizer_reported_samples_per_minute']:.0f} samples/minute on the public 120-example test, including model loading. Hardware: {configuration['cpu']}, {configuration['platform']}; CPU FP32, four PyTorch threads. Public-test performance does not establish private-test performance. The model is substantially below the assignment's strict 1.3B parameter limit.

## Limitations and licenses

The targets are heuristics derived from binary judgments. Unusual vocabulary, domain/register, spelling, punctuation and genuinely valid constructions can be confused with grammar. Synthetic errors can be noisy. Group isolation does not guarantee absence of semantic overlap, and only one training seed was evaluated. Long passages can have cross-window errors that the fixed mean/min aggregation misses. Intended for research, not consequential learner assessment.

The original encoder is credited to National Library of Sweden / KBLab; its exact revision and licensing provenance are described in `NOTICE.md`. The fine-tuned artifact and project code are provided under MIT, without removing upstream attributions. Derived training data is CC BY 4.0. Source authors do not endorse the model.

Code, reproduction instructions and paper: https://github.com/TNSPRADYUMNA/svenskgrade . `experiment.json`, `history.json`, and `environment.txt` record the run and exact package versions. No access token or private learner metadata is included.
"""
    (ROOT / "cards").mkdir(exist_ok=True)
    (ROOT / "cards/model.md").write_text(card, encoding="utf-8", newline="\n")
    shutil.copy2(
        ROOT / "data/processed/provenance.json", ROOT / "results/data-provenance.json"
    )
    readme = ROOT / "README.md"
    current = readme.read_text(encoding="utf-8")
    marker = "\n## Measured submission results\n"
    current = (
        current.split(marker)[0]
        + marker
        + "\n"
        + table
        + f"\nThe unchanged organizer harness measured **{public['organizer_reported_samples_per_minute']:.0f} samples/minute** including model loading on the recorded CPU. See [EXPERIMENTS.md](EXPERIMENTS.md) and [the short paper](paper/paper.pdf) for scope, failure analysis and reproduction. Private-test performance is unknown.\n"
    )
    readme.write_text(current, encoding="utf-8", newline="\n")
    print("Measured report and model card generated")


if __name__ == "__main__":
    build()
