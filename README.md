# SvenskGrade

**A compact Swedish grammaticality scorer with reproducible data preparation, downstream fine-tuning, and the assignment's exact JSONL prediction interface.**

Given Swedish text, the model produces one score in `[0,1]`. Higher means more likely to be grammatically acceptable under the training distribution. Scores are learned from heuristic continuous targets derived from binary annotations; they are not independently calibrated native-speaker grammar ratings.

This repository implements the [AI Sweden Swedish grammaticality assignment](https://github.com/nicher92/swedish_correctness_classifier). It uses the original licensed DaLAJ-GED corpus rather than relying on the 598 toy examples. The organizer's public test is reserved for evaluation after checkpoint selection. Performance on the organizer's private test is unknown.

## Model and data

- Encoder: `KBLab/electra-small-swedish-cased-discriminator`, pinned to revision `fe42404c3238a1fccb8e8d8119f3721eb4ac7792`.
- Released scorer: a standard Hugging Face `ElectraForSequenceClassification` checkpoint with one output logit; apply sigmoid for the score.
- Parameter count: **16,083,841**, below the strict 1.3B limit.
- Real source: [DaLAJ-GED-SuperLim 2.0](https://sprakbanken.se/en/resources/dalaj-ged-superlim), CC BY 4.0, by Elena Volodina and Yousuf Ali Mohammed, distributed by Språkbanken Text, University of Gothenburg.
- Data preparation joins identical and recoverably corrected variants into groups, removes contradictory text labels, and removes lower-priority split records when a related group appears in a held-out split.
- Cleaned dataset: 38,278 train, 4,536 validation, 4,228 test. Training contains 4,199 explicit synthetic edits. Learner background metadata is not included in the export.

The original source annotations are `correct` / `incorrect`. Training targets are 0.95 / 0.35. Gender/agreement changes, modal inflection and duplicate words provide bounded training-only augmentation. These rules are imperfect and can sometimes produce valid Swedish; they are explicitly identified as synthetic rather than human-annotated errors.

See [NOTICE.md](NOTICE.md) for attribution, source versions and licenses. Data cards, model cards, measured results and the short paper document the final trained artifact.

## Installation

Python **3.11** is the tested interpreter. From this repository folder:

```powershell
uv python install 3.11
uv venv --python 3.11 .venv
$env:UV_HTTP_TIMEOUT = "600"
uv pip install --python .venv/Scripts/python.exe torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

All direct dependency versions are pinned. The final dependency snapshot records the exact CPU training environment. Linux/macOS users can use a Python 3.11 virtual environment and the equivalent `python -m pip` commands. This implementation needs no Docker, Node, hosted LLM or inference API key.

For the complete recorded CPU environment, use `uv pip install --python .venv/Scripts/python.exe -r requirements-cpu.lock` instead of the two package-install commands. That file pins transitive packages as well as the direct dependencies. Paper generation additionally uses `requirements-paper.txt`; PDF rendering uses Poppler (`pdftoppm`).

## Required prediction interface

```bash
python predict.py --input test.jsonl --output scores.jsonl
```

Input:

```json
{"id":"example-1","text":"Den gamla bron över älven renoverades förra sommaren."}
```

Output contains the same ID and one finite floating-point score:

```json
{"id":"example-1","score":0.8}
```

The value above illustrates the file format, not a measured prediction. The predictor reads UTF-8 JSONL, preserves ID values and line order, and writes the output atomically. It does not replace malformed records with invented scores. Empty/whitespace-only text has an explicit score of zero. A line over two million characters is rejected rather than silently cut off.

Inference defaults to CPU, four PyTorch threads and forward batches of 32 windows. A bounded 256-text input buffer permits useful length sorting while preserving output order. Optional flags: `--model PATH_OR_HUB_ID`, `--batch-size`, `--threads`, `--device cpu|cuda`. A local `model/` checkpoint is preferred. After Hub publication, `hub_manifest.json` pins the exact released model revision for automatic download when no local checkpoint is present. There is no random-model, lexical-model or rule-based fallback if the trained checkpoint is missing.

Texts are tokenized without truncation, split into overlapping 128-token windows with 32-token overlap, and scored in length-sorted batches. All windows are processed. The text score is `0.75 × mean(window_scores) + 0.25 × min(window_scores)`. The weighting is fixed in advance, not tuned on the organizer's test set. A single-window input keeps its original score. This helps reduce dilution of one bad span in a long passage, but does not solve discourse-level grammar.

## Reproduce downstream training from the pretrained encoder

```bash
python prepare_data.py
python download_base.py
python train_baseline.py
python train.py --output checkpoints/electra-main --epochs 3 --max-train-rows 16000 --batch-size 24 --threads 4 --freeze-layers 6
```

The script downloads the pinned corpus archive and checks its SHA-256. It writes canonical JSONL and records source hashes, filtering counts and label distributions. Synthetic edits are seeded and confined to training groups. The code preserves the original split assignment for retained records; conflicting lower-priority records are dropped, not moved into a different split.

Training selects up to 16,000 rows by whole groups and records every selected ID. It freezes embeddings and the first six encoder blocks, then fine-tunes the remaining encoder blocks and a newly initialized sequence-scoring head. The loss combines soft-target binary cross entropy with a small within-group ranking term. AdamW, warm-up/cosine learning-rate scheduling, gradient clipping, Python/NumPy/PyTorch seeds and deterministic PyTorch algorithms are configured explicitly.

The best epoch is selected by ROC-AUC on the DaLAJ validation split. Test data is never used by `train.py`. `train_baseline.py` fits a character-ngram TF-IDF/Ridge reference on the same selected training rows. Its numbers are an ablation, not an alternative inference fallback.

The selected checkpoint is stored under `checkpoints/electra-main/best/`. Copy that directory to `model/` for the default prediction command, or use `--model checkpoints/electra-main/best`. This is reproduction of downstream training from public pretrained weights, not reproduction of the upstream Swedish language-model pretraining.

## Evaluation

After freezing the selected checkpoint:

```bash
python evaluate_local.py --data data/processed/test.jsonl --output results/dalaj-test.json
python fetch_public_test.py
python cache/organizer/evaluate.py --repo . --input cache/organizer/data/test.jsonl --labels cache/organizer/data/test_labels.jsonl --output scores.jsonl
```

The organizer script is downloaded at its pinned revision and run unchanged. Its timing includes the entire `predict.py` subprocess: Python imports, model loading, tokenization and scoring. Numbers from a different laptop are not used as a speed comparison. The local evaluator also records predictions and errors for failure analysis.

The recorded cold-start measurements load already-local trained weights; they do not include downloading a checkpoint over the internet. Before timing a fresh clone, download/cache the released artifact with `python verify_release.py`, or supply a copied local checkpoint. The private test set is neither available nor claimed to have been evaluated.

DaLAJ has binary acceptability annotations, so its Spearman statistic uses mapped two-level targets and should not be confused with correlation against independent graded human judgments. The small public assignment test is only a diagnostic; the private test is unavailable. The model can confuse rare vocabulary, unusual but valid constructions, spelling, domain, register and grammaticality.

## Verification

```bash
python -m pytest -q
```

Tests cover JSONL IDs and Unicode, malformed input, atomic output behavior, complete long-text window coverage, invalid-score rejection, related-group selection, Hugging Face checkpoint reload, and real corpus split isolation. A tiny random checkpoint is used only inside interface tests, never for reported model quality.

## Publication

The public [trained model](https://huggingface.co/pradyumna123456/svenskgrade-electra-small) and [training dataset](https://huggingface.co/datasets/pradyumna123456/svenskgrade-dalaj) are available without sign-in. See [SUBMISSION.md](SUBMISSION.md) for all four submission items and exact published revisions.

`publish_hub.py --namespace pradyumna123456 --use-local-login` uses the local Hugging Face login without storing credentials in this repository. Publication checks artifact hashes before uploading the dataset and model. `hub_manifest.json` is written only after successful uploads and records the actual Hub revisions. Never place access tokens in code, configuration files, model cards or commit history.

## Measured submission results

| Evaluation | Samples | Spearman | ROC-AUC |
| --- | ---: | ---: | ---: |
| Lexical / DaLAJ validation | 4,536 | 0.550 | 0.818 |
| ELECTRA / DaLAJ validation | 4,536 | 0.660 | 0.881 |
| ELECTRA / cleaned DaLAJ test | 4,228 | 0.649 | 0.875 |
| ELECTRA / organizer public test | 120 | 0.741 | 0.905 |

The unchanged organizer harness measured **555 samples/minute** including model loading on the recorded CPU. See [EXPERIMENTS.md](EXPERIMENTS.md) and [the short paper](paper/paper.pdf) for scope, failure analysis and reproduction. Private-test performance is unknown.
