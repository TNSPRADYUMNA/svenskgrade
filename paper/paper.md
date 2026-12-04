# SvenskGrade: Swedish Grammaticality Scoring

<b>Technical report, revised.</b> A reproducible compact scorer, controlled training ablations and explicit error/startup analysis.

## 1. Approach and data

We choose native Swedish encoders for CPU feasibility and direct scalar prediction. We fine-tune a single-logit encoder and apply sigmoid to estimate acceptability. The selected checkpoint has 16,083,841 parameters, below 1.3B. The registered experiments compare KBLab ELECTRA-small [1,2] with a bounded Swedish BERT-base pilot [4]. Real data is DaLAJ-GED-SuperLim 2.0 [3], CC BY 4.0. Binary labels map to heuristic 0.95/0.35 targets, not independently graded continuous grammar ratings.

Unicode/whitespace normalization, corrected-variant grouping, contradictory-label removal and higher-priority held-out group exclusion preserve original partitions. The corrected pool has 38,301 training rows (4,222 tagged synthetic), 4,536 validation and 4,228 test rows. Validation/test hashes are unchanged. Learner-background metadata is omitted. Modal augmentation now uses explicit verb pairs (läsa/läser; vara/är), skipping adverbs and unknown words. The old unrestricted suffix rule manufactured non-words; it was removed before retraining. Other heuristic edits remain noisy.

## 2. Training and experiment design

Seed 2026; AdamW 3e-5, weight decay .01, 10% warm-up/cosine decay, gradient clip 1.0, length 128. Matched runs use batch 24 and one epoch. Reference: 16,000 whole-group-selected rows, embeddings/first six layers frozen, BCE plus .1-weight/.5-margin ranking. One factor changes per ablation. No-synthetic filtering happens after identical group selection, preserving the real examples. The all-data/unfrozen run uses three epochs. The BERT pilot uses 4,000 rows, one epoch and batch 8 on CPU; it is not an equal-budget architecture comparison.

| Run | Rows | Epochs | Val AUC | Val Spearman |
| --- | --- | --- | --- | --- |
| reference | 16000 | 1 | 0.8646 | 0.6310 |
| no-synthetic | 14222 | 1 | 0.8695 | 0.6396 |
| no-ranking | 16000 | 1 | 0.8741 | 0.6475 |
| unfrozen | 16000 | 1 | 0.8867 | 0.6693 |
| full-unfrozen | 38301 | 3 | 0.9184 | 0.7243 |
| bert-base-pilot | 4000 | 1 | 0.9088 | 0.7076 |


## 3. What did and did not work

Removing synthetic examples changed one-epoch validation ROC-AUC by +0.0050. Removing ranking loss changed one-epoch validation ROC-AUC by +0.0095. Unfreezing all encoder layers changed one-epoch validation ROC-AUC by +0.0221. Full-data validation ROC-AUC by epoch: 0.9093, 0.9180, 0.9184; best epoch 3. These single-seed, one-epoch comparisons are directional diagnostics, not significance tests. The three-epoch full-data run and smaller-data BERT pilot have different budgets and cannot isolate architecture or dataset-size effects.

Candidate <b>full-unfrozen</b>, epoch 3, maximized DaLAJ validation ROC-AUC across the registered completed runs. It uses 38,301 rows and 16,083,841 trainable parameters. Selection never reads organizer test data. Exact configurations, histories, group IDs, seeds and hashes are public. All runs used local CPU; no CUDA device was available. GPU hardware performance was not evaluated.

## 4. Final evaluation

The unchanged organizer harness [5] runs the required JSONL predictor and times imports, model loading and inference. Both DaLAJ and public assignment tests were evaluated for v1 and are reused here for post-selection diagnostics. Only DaLAJ validation selects the model. The private assignment test remains unavailable.

| Evaluation | N | Spearman | ROC-AUC |
| --- | --- | --- | --- |
| TF-IDF/Ridge / validation | 4536 | 0.547 | 0.816 |
| Selected / validation | 4536 | 0.724 | 0.918 |
| Selected / DaLAJ test | 4228 | 0.716 | 0.914 |
| Selected / public assignment test | 120 | 0.751 | 0.924 |


## 5. Startup and inference speed

On 13th Gen Intel(R) Core(TM) i7-1355U, Windows-10-10.0.26300-SP0, four model-inference threads, the organizer measured 0.9s and 8336 samples/minute for 120 texts. The 4,228-text test took 15.62s (16240/minute). We profile three sequential cold subprocesses per backend on the same 120 validation texts, with local FP32 weights and no concurrent training. Median PyTorch startup-plus-inference: 11.099s; ONNX: 1.049s. Stage timings separate imports, loading and scoring. Maximum score difference: 0.00000168. CPU ONNX avoids heavy training-library imports; CUDA is automatically selected when supported, but was not hardware-tested. The external baseline's 714/minute used different hardware, so it is not a controlled speed comparison.

Long texts use complete 128-token windows with overlap 32; score = .75 window mean + .25 minimum. This fixed rule can miss cross-window/discourse errors. The same HF weights are exported in FP32; export/reload tests cover empty and long text. Prediction errors are reported explicitly.

## 6. Verified misses and remaining limits

The original model scored 16/60 poor public texts above .8; its maximum was .883900. Revised: 13/60 above .8, maximum 0.929937. Four public-assignment examples, verified against organizer labels, illustrate remaining misses in ordinary/formal Swedish.

| Organizer-labelled poor text | Issue | Old | Revised |
| --- | --- | --- | --- |
| Bil stod parkerad utanför huset hela natten. | missing article in ordinary prose | 0.88 | 0.92 |
| Oss två borde prata. | subject pronoun case in formal Swedish | 0.88 | 0.91 |
| Fönstren är smutsig. | plural agreement | 0.88 | 0.93 |
| Företaget planerar att anställa mer utvecklare nästa år. | mer instead of fler for countable plural | 0.87 | 0.92 |


The earlier paper's malformed DaLAJ sentences labelled good are removed as model-error evidence: their low scores may expose annotation noise. Binary/heuristic targets do not calibrate continuous scores. Label noise, register/domain cues, imperfect corruptions and cross-window errors remain. One seed and short ablations cannot establish significance or later convergence; the smaller-budget BERT pilot does not isolate architecture effects. The inspected public set is small. Not intended for consequential learner assessment.

[1] KBLab. Swedish ELECTRA-small discriminator. https://huggingface.co/KBLab/electra-small-swedish-cased-discriminator . Revision fe42404c3238a1fccb8e8d8119f3721eb4ac7792.

[2] Clark et al. (2020). ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators. https://arxiv.org/abs/2003.10555 .

[3] Volodina, Ali Mohammed, Berdicevskis, Bouma and Öhman (2023). DaLAJ-GED: a dataset for Grammatical Error Detection tasks on Swedish. NLP4CALL, 94-101. https://aclanthology.org/2023.nlp4call-1.11/ . Data: https://doi.org/10.23695/kxvz-tx42 (CC BY 4.0).

[4] Malmsten, Börjeson and Haffenden (2020). Playing with Words at the National Library of Sweden - Making a Swedish BERT. https://arxiv.org/abs/2007.01658 . KBLab/bert-base-swedish-cased revision ce7c3424687f042f1320e0528293d492c82918c4.

[5] AI Sweden assignment and evaluation interface. https://github.com/nicher92/swedish_correctness_classifier . Revision a3f4f81b16694473f528975f20939e4ca586c88a.

Code, experiment plan, histories, profiles and paper: https://github.com/TNSPRADYUMNA/svenskgrade . Model: https://huggingface.co/pradyumna123456/svenskgrade-electra-small . Data: https://huggingface.co/datasets/pradyumna123456/svenskgrade-dalaj . Exact published revisions: hub_manifest.json. Reproducible downstream fine-tuning from pinned pretrained encoders; upstream pretraining is outside this work.