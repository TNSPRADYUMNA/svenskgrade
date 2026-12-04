---
language: [sv]
license: mit
library_name: transformers
pipeline_tag: text-classification
base_model: KBLab/electra-small-swedish-cased-discriminator
datasets: [pradyumna123456/svenskgrade-dalaj]
tags: [grammaticality, regression, swedish]
---

# SvenskGrade: Swedish grammaticality scoring

Standard single-logit Hugging Face classifier; **16,083,841 parameters**. Apply sigmoid to the logit. A score is not a calibrated percentage of grammatical correctness. Use the repository predictor for complete long-text windowing; a generic truncated HF pipeline does not implement that policy.

Validation-selected candidate `full-unfrozen`, epoch 3; 38,301 rows, 4,222 synthetic, 0 frozen layers, ranking weight 0.1. The modal corruption rule was corrected and the model retrained. Seed 2026. Full settings, selection IDs and histories accompany the weights.

| Evaluation | N | Spearman | ROC-AUC |
| --- | --- | --- | --- |
| Lexical / validation | 4536 | 0.547 | 0.816 |
| Selected / validation | 4536 | 0.724 | 0.918 |
| Selected / DaLAJ test | 4228 | 0.716 | 0.914 |
| Selected / public assignment test | 120 | 0.751 | 0.924 |


Public-test results were already known from v1: this revision's result is a post-selection diagnostic, not a new unseen test. Only DaLAJ validation selected the checkpoint. Private-test performance is unknown. [Actual ablations and what did not work](https://github.com/TNSPRADYUMNA/svenskgrade/blob/main/EXPERIMENTS.md).

Organizer CPU throughput: 8336/minute including loading, on the paper's hardware. Included FP32 ONNX weights have verified parity with the HF checkpoint. The predictor uses ONNX on CPU and PyTorch on available supported CUDA hardware; no GPU speed result is claimed.

## Data, limitations and licensing

Data: DaLAJ-GED-SuperLim 2.0, Elena Volodina and Yousuf Ali Mohammed, Språkbanken Text, University of Gothenburg; CC BY 4.0, https://doi.org/10.23695/kxvz-tx42 . Binary labels map to heuristic 0.95/0.35 targets. Tagged synthetic edits are train-only; related groups are split-isolated; background metadata is omitted.

Some poor sentences still receive high scores. Annotation noise, domain/register cues, rare valid phrases, synthetic-label noise, one training seed and cross-window errors limit reliability. See the error audit. Not for consequential learner assessment. Own code/fine-tuned artifact: MIT, retaining KBLab attribution and licensing provenance in `NOTICE.md`; derived data: CC BY 4.0. Source authors do not endorse this work.

[Code, reproduction and paper](https://github.com/TNSPRADYUMNA/svenskgrade).
