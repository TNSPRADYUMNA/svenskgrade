---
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

A **16,083,841-parameter** Swedish ELECTRA sequence scorer, fine-tuned from KBLab's public discriminator. This is an original downstream adaptation, not a reused task-specific checkpoint. The lower six blocks and embeddings were frozen, while the upper blocks and new head were trained.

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

The model uses 16,000 deterministic, whole-group-selected examples from the 38,278-row training pool. `training-selection.jsonl` lists their IDs. Seed 2026; AdamW 3e-5; three epochs; 24-example batches; gradient clipping 1.0; 10% warm-up/cosine decay; BCE with a 0.1-weight ranking loss. Validation ROC-AUC selected epoch 3. Organizer test data was not used for training or checkpoint selection.

## Measured evaluation

| Evaluation | Samples | Spearman | ROC-AUC |
| --- | ---: | ---: | ---: |
| Lexical / DaLAJ validation | 4,536 | 0.550 | 0.818 |
| ELECTRA / DaLAJ validation | 4,536 | 0.660 | 0.881 |
| ELECTRA / cleaned DaLAJ test | 4,228 | 0.649 | 0.875 |
| ELECTRA / organizer public test | 120 | 0.741 | 0.905 |


The organizer's unchanged harness reported 13.0 seconds and 555 samples/minute on the public 120-example test, including model loading. Hardware: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel, Windows-10-10.0.26300-SP0; CPU FP32, four PyTorch threads. Public-test performance does not establish private-test performance. The model is substantially below the assignment's strict 1.3B parameter limit.

## Limitations and licenses

The targets are heuristics derived from binary judgments. Unusual vocabulary, domain/register, spelling, punctuation and genuinely valid constructions can be confused with grammar. Synthetic errors can be noisy. Group isolation does not guarantee absence of semantic overlap, and only one training seed was evaluated. Long passages can have cross-window errors that the fixed mean/min aggregation misses. Intended for research, not consequential learner assessment.

The original encoder is credited to National Library of Sweden / KBLab; its exact revision and licensing provenance are described in `NOTICE.md`. The fine-tuned artifact and project code are provided under MIT, without removing upstream attributions. Derived training data is CC BY 4.0. Source authors do not endorse the model.

Code, reproduction instructions and paper: https://github.com/TNSPRADYUMNA/svenskgrade . `experiment.json`, `history.json`, and `environment.txt` record the run and exact package versions. No access token or private learner metadata is included.
