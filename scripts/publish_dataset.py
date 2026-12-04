"""Publish only the audited training corpus while model fine-tuning continues."""

import json
from pathlib import Path
import shutil

from huggingface_hub import HfApi

from sg.audit import audit_data
from sg.common import ROOT, SETTINGS, read_jsonl, save_json, sha256


def stage_dataset(selection):
    counts = audit_data()
    provenance = json.loads(
        (ROOT / "data/processed/provenance.json").read_text(encoding="utf-8")
    )
    train_ids = {row["id"] for row in read_jsonl(ROOT / "data/processed/train.jsonl")}
    selected = read_jsonl(selection)
    if len({row["id"] for row in selected}) != len(selected) or not all(
        row["id"] in train_ids for row in selected
    ):
        raise ValueError("Training selection contains duplicate or non-training IDs")
    card = f"""---
license: cc-by-4.0
language:
- sv
task_categories:
- text-classification
tags:
- grammaticality
- swedish
- regression
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: validation
    path: validation.jsonl
  - split: test
    path: test.jsonl
---

# SvenskGrade: grouped Swedish grammaticality data

Derived from **DaLAJ-GED-SuperLim 2.0** by Elena Volodina and Yousuf Ali Mohammed, Språkbanken Text, University of Gothenburg. License: **CC BY 4.0**. DOI: https://doi.org/10.23695/kxvz-tx42 . Original resource: https://sprakbanken.se/en/resources/dalaj-ged-superlim . Paper: Volodina et al. (2023), https://aclanthology.org/2023.nlp4call-1.11/ . The source authors do not endorse this adaptation.

| Split | Rows | Use |
| --- | ---: | --- |
| Train | {counts['train']} | Real source sentences plus {provenance['synthetic_training_rows']:,} tagged synthetic edits |
| Validation | {counts['validation']} | Checkpoint selection; no synthetic augmentation |
| Test | {counts['test']} | Retained official source test rows; no synthetic augmentation |

## Preparation and labels

Unicode/whitespace are normalized. Exact texts and recoverably corrected variants are linked into groups. Conflicting normalized-text labels are removed; lower-priority records are removed when their group appears in a held-out split. Retained records preserve their source partition. Data is not randomly redistributed across source splits.

The numeric `score` is a **heuristic target**: 0.95 for source `correct` and 0.35 for `incorrect`. The source does not contain independently graded continuous grammar scores. `label` is `good` or `poor`. Synthetic gender/agreement, modal-inflection and duplication edits are training-only and share their source group. Modal edits now use a known infinitive-to-present verb whitelist, skipping adverbs and unknown words; the original unrestricted suffix rule is removed. Other heuristics can occasionally produce valid sentences and should not be treated as native-speaker gold annotations.

## Fields

`id`, `text`, `score`, `label`, `group`, `error_type`, `source`, `original_split`. Original learner background metadata, native language and proficiency fields are omitted. Only the already publicly released sentence text is retained.

## Training selection

The released model uses **{len(selected):,} training rows**. `training-selection.jsonl` lists the exact IDs and groups, in selection order. The experiment report records validation-only selection across synthetic/ranking/freezing ablations, a full-data run and a larger-model pilot. The lexical reference and short ablations can use a smaller subset; consult their exact recorded configuration rather than assuming every run uses the released selection.

Code: https://github.com/TNSPRADYUMNA/svenskgrade . Model: https://huggingface.co/pradyumna123456/svenskgrade-electra-small . Run `python -m scripts.prepare_data` and the documented training commands to recreate the data and selection. The organizer's starter examples and public test are **not included** in this dataset.

## Provenance and limitations

Source archive SHA-256: `{SETTINGS['source_sha256']}`. Exact split-file hashes and filtering counts are in `provenance.json`. Source train/dev annotations are not uniformly proofread. Group linking depends on recoverable correction spans; near duplicates or related meanings may remain. Binary acceptability, spelling, lexical choice and stylistic/register differences are not cleanly separable. Use is intended for research, not consequential assessment of individual learners.
"""
    cards = ROOT / "cards"
    cards.mkdir(exist_ok=True)
    (cards / "dataset.md").write_text(card, encoding="utf-8", newline="\n")
    staging = ROOT / "cache/dataset-upload"
    staging.mkdir(parents=True, exist_ok=True)
    for name in ("train.jsonl", "validation.jsonl", "test.jsonl", "provenance.json"):
        shutil.copy2(ROOT / "data/processed" / name, staging / name)
    shutil.copy2(selection, staging / "training-selection.jsonl")
    shutil.copy2(cards / "dataset.md", staging / "README.md")
    return staging


if __name__ == "__main__":
    staging = stage_dataset(ROOT / "model/training-selection.jsonl")
    api = HfApi()
    if api.whoami()["name"].casefold() != "pradyumna123456":
        raise ValueError("Unexpected Hugging Face account")
    repo = SETTINGS["dataset_id"]
    api.create_repo(repo, repo_type="dataset", private=False, exist_ok=True)
    commit = api.upload_folder(
        repo_id=repo,
        repo_type="dataset",
        folder_path=staging,
        commit_message="Publish audited, group-isolated DaLAJ adaptation and exact training selection",
    )
    save_json(
        ROOT / "dataset_manifest.json",
        {"published": True, "dataset_id": repo, "dataset_revision": commit.oid},
    )
    print(json.dumps({"dataset_id": repo, "revision": commit.oid}))
