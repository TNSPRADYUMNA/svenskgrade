# SvenskGrade

Swedish grammaticality scoring: text in, one acceptability score in **[0, 1]** out. Higher means more acceptable under the training distribution. Scores are **not percentages of grammatical correctness**. The model does not correct text or explain mistakes.

## Quickstart - Linux

Python **3.11**; CPU execution needs no Docker, API key or Hugging Face login.

```bash
git clone https://github.com/TNSPRADYUMNA/svenskgrade.git
cd svenskgrade
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.lock
python -m scripts.verify_release  # download/cache and verify the pinned public artifacts
printf '%s\n' '{"id":"sv-1","text":"Den gamla bron över älven renoverades förra sommaren."}' > test.jsonl
python predict.py --input test.jsonl --output scores.jsonl
cat scores.jsonl
```

The first run downloads the published checkpoint; network download time is separate from cached-model inference timings. The exact model/dataset revisions are pinned in [hub_manifest.json](hub_manifest.json). [All four submission items](SUBMISSION.md): code, model ID, dataset ID and paper.

## Windows PowerShell

From the cloned `svenskgrade` folder:

```powershell
uv venv --python 3.11 .venv
$env:UV_HTTP_TIMEOUT = "600"
uv pip install --python .venv/Scripts/python.exe -r requirements-cpu.lock
.\.venv\Scripts\python.exe -m scripts.verify_release
'{"id":"sv-1","text":"Den gamla bron över älven renoverades förra sommaren."}' | Set-Content -Encoding utf8 test.jsonl
.\.venv\Scripts\python.exe predict.py --input test.jsonl --output scores.jsonl
Get-Content scores.jsonl
```

## Required interface and runtime

```bash
python predict.py --input test.jsonl --output scores.jsonl
```

Input is UTF-8 JSONL, one object per line:

```json
{"id":"sv-1","text":"Den gamla bron över älven renoverades förra sommaren."}
{"id":2,"text":"Förra året vi reste till Japan."}
```

Output preserves IDs and ordering, with exactly `id` and `score`. This example illustrates the format, **not measured predictions**:

```json
{"id":"sv-1","score":0.8}
{"id":2,"score":0.5}
```

Default `--device auto` uses CUDA if the driver and installed PyTorch support it. Otherwise CPU uses the included **FP32 ONNX export of the same weights**, avoiding PyTorch/Transformers imports at startup. `--backend torch|onnx|auto` and `--device cpu|cuda|auto` provide explicit control. For GPU use, install a CUDA-enabled PyTorch build matching the machine using the [official selector](https://pytorch.org/get-started/locally/); `requirements-cpu.lock` deliberately installs CPU PyTorch. CUDA logic is tested, but no GPU hardware benchmark was available here.

`--model PATH_OR_HUB_ID` overrides the checkpoint. A local `model/` directory is preferred; otherwise the published revision is downloaded. User-supplied HF safetensors checkpoints without an ONNX export use PyTorch. A selected backend's load/execution failure raises an error; no random model, rule classifier or invented score is substituted. Optional `--profile timings.json` records import, load and prediction stages. Defaults: four model-inference threads, batches of 32, bounded 256-text sorting buffer.

All tokens are processed with overlapping 128-token windows (32-token overlap). The score is `0.75 × mean(window scores) + 0.25 × minimum(window scores)`, fixed before test evaluation. Empty/whitespace text explicitly scores zero. Malformed records and lines over two million characters are rejected; output is written atomically. Nothing is silently truncated.

## Data and reproducible experiments

Real source: [DaLAJ-GED-SuperLim 2.0](https://sprakbanken.se/en/resources/dalaj-ged-superlim), CC BY 4.0; attribution and source hashes are in [NOTICE.md](NOTICE.md). Binary source labels map to **heuristic targets 0.95/0.35**. They do not establish continuous score calibration. Exact/correction-related groups remain isolated across splits, and learner background metadata is omitted.

Corrected training pool: **38,301** rows, including **4,222** tagged synthetic edits; validation **4,536**, test **4,228**. Modal edits use a known verb-form whitelist and skip unknown words/adverbs. Other synthetic rules can still produce noisy labels. The no-synthetic ablation tests that trade-off.

```bash
python -m scripts.prepare_data
python -m scripts.download_base
python -m scripts.download_larger
python -m scripts.run_experiments --device cpu
```

The registered plan runs a matched one-epoch reference and three one-factor ablations (no synthetic data, no ranking loss, no frozen layers), a three-epoch **all-data/unfrozen** candidate, and a one-epoch/4,000-row larger Swedish BERT feasibility pilot. Both encoders are downloaded at pinned revisions before the plan starts.

The runner records the plan before fitting and refuses to change or overwrite an incomplete run. Every experiment records exact group-selected IDs, seed 2026, pinned encoder revisions, dependency versions, hashes, configuration and all epoch validation metrics. AdamW: learning rate 3e-5, weight decay .01, warm-up 10%, cosine decay, clipping 1.0; matched runs use batch size 24. BCE uses soft targets, with an optional .1-weight/.5-margin within-group ranking term. This reproduces downstream fine-tuning from public pretrained weights, not upstream pretraining.

For one independent run:

```bash
python -m scripts.train --output checkpoints/custom --epochs 3 --max-train-rows 0 --freeze-layers 0 --device cpu
```

Use `--device cuda` on a configured GPU host. No paid cloud job is started by these scripts. The recorded experiments ran on local CPU; the larger pilot has a smaller budget and cannot establish a fair architecture ranking. **Only DaLAJ validation ROC-AUC selects the final checkpoint.** Both the DaLAJ and public assignment tests were evaluated during v1. Revised test scores are post-selection diagnostics, not newly unseen tests; neither test selects the model. Private-test performance is unknown.

## Validation and project layout

```bash
python -m pytest -q
python -m scripts.verify_release
```

Tests cover known modal verb forms and skipped adverbs, complete windows, Unicode/IDs, malformed input, atomic writes, group isolation, HF reload, device selection and ONNX/PyTorch parity. Tiny random weights occur only in interface tests, never in quality results.

- `predict.py`: required submission entry point.
- `sg/`: runtime, inference, windowing, data audit and shared utilities.
- `scripts/`: data preparation, training, evaluation and release tools, invoked with `python -m scripts.NAME`.
- `tests/`: meaningful contract and regression tests.
- `results/`: measured experiments, frozen selection, diagnostics and prior-release evidence.
- `paper/`, `cards/`: paper and public artifact documentation.

Training artifacts and raw data stay out of Git. The standard HF checkpoint and data are public on Hugging Face. See [EXPERIMENTS.md](EXPERIMENTS.md) for what did not work, verified misses, startup profiles and remaining limitations.

## Rebuilding release artifacts

After **all** planned runs finish:

```bash
python -m pip install -r requirements-export.txt -r requirements-paper.txt
python -m scripts.train_baseline
python -m scripts.complete_release
```

The local pipeline selects and freezes the checkpoint, exports ONNX, evaluates, profiles inference, stages the dataset and builds the reports. It never uploads files. Selection preserves any previous local model before replacement. You can also point `predict.py --model checkpoints/v2-NAME/best` at any completed checkpoint. Inspect all rendered PDF pages before publication.

## Measured submission results

| Evaluation | N | Spearman | ROC-AUC |
| --- | --- | --- | --- |
| Lexical / validation | 4536 | 0.547 | 0.816 |
| Selected / validation | 4536 | 0.724 | 0.918 |
| Selected / DaLAJ test | 4228 | 0.716 | 0.914 |
| Selected / public assignment test | 120 | 0.751 | 0.924 |

Organizer CPU throughput: **8336/minute**, including loading. See [EXPERIMENTS.md](EXPERIMENTS.md) for ablations, startup timings, known misses and limits. Private-test performance is unknown.
