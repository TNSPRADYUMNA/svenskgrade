---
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
| Train | 38301 | Real source sentences plus 4,222 tagged synthetic edits |
| Validation | 4536 | Checkpoint selection; no synthetic augmentation |
| Test | 4228 | Retained official source test rows; no synthetic augmentation |

## Preparation and labels

Unicode/whitespace are normalized. Exact texts and recoverably corrected variants are linked into groups. Conflicting normalized-text labels are removed; lower-priority records are removed when their group appears in a held-out split. Retained records preserve their source partition. Data is not randomly redistributed across source splits.

The numeric `score` is a **heuristic target**: 0.95 for source `correct` and 0.35 for `incorrect`. The source does not contain independently graded continuous grammar scores. `label` is `good` or `poor`. Synthetic gender/agreement, modal-inflection and duplication edits are training-only and share their source group. Modal edits now use a known infinitive-to-present verb whitelist, skipping adverbs and unknown words; the original unrestricted suffix rule is removed. Other heuristics can occasionally produce valid sentences and should not be treated as native-speaker gold annotations.

## Fields

`id`, `text`, `score`, `label`, `group`, `error_type`, `source`, `original_split`. Original learner background metadata, native language and proficiency fields are omitted. Only the already publicly released sentence text is retained.

## Training selection

The released model uses **38,301 training rows**. `training-selection.jsonl` lists the exact IDs and groups, in selection order. The experiment report records validation-only selection across synthetic/ranking/freezing ablations, a full-data run and a larger-model pilot. The lexical reference and short ablations can use a smaller subset; consult their exact recorded configuration rather than assuming every run uses the released selection.

Code: https://github.com/TNSPRADYUMNA/svenskgrade . Model: https://huggingface.co/pradyumna123456/svenskgrade-electra-small . Run `python -m scripts.prepare_data` and the documented training commands to recreate the data and selection. The organizer's starter examples and public test are **not included** in this dataset.

## Provenance and limitations

Source archive SHA-256: `7f40e1ea3ac11bb33263d1b81f4158ff9b438d3263006362247072acf95f0146`. Exact split-file hashes and filtering counts are in `provenance.json`. Source train/dev annotations are not uniformly proofread. Group linking depends on recoverable correction spans; near duplicates or related meanings may remain. Binary acceptability, spelling, lexical choice and stylistic/register differences are not cleanly separable. Use is intended for research, not consequential assessment of individual learners.
