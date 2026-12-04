# Measured experiments

## Protocol

The compact Swedish ELECTRA checkpoint has **16,083,841 parameters**, including its trained sequence-scoring head. It was adapted from the exact KBLab revision in `settings.json`, with 4,804,609 trainable parameters. The base encoder is a public pretrained model; this experiment reproduces downstream adaptation, not upstream language-model pretraining.

The curated DaLAJ splits contain 38,278 / 4,536 / 4,228 rows. The model and lexical reference use the same **16,000 group-selected training examples**, and the selection IDs are published. Synthetic edits are confined to training. The organizer's starter examples are not used for training.

Three epochs were planned before looking at the organizer test. Checkpoint selection used only DaLAJ validation ROC-AUC. Epoch **3** was selected and frozen at `2026-12-04T04:51:42.998970+00:00` before the public test files were fetched. The frozen weight fingerprint is `1f24ce0acf8f92768aa65ab7c7c1c7559000102d7c5596f8d21d759c0dfe1461`.

## Results

| Evaluation | Samples | Spearman | ROC-AUC |
| --- | ---: | ---: | ---: |
| Lexical / DaLAJ validation | 4,536 | 0.550 | 0.818 |
| ELECTRA / DaLAJ validation | 4,536 | 0.660 | 0.881 |
| ELECTRA / cleaned DaLAJ test | 4,228 | 0.649 | 0.875 |
| ELECTRA / organizer public test | 120 | 0.741 | 0.905 |


The lexical reference uses character-word-boundary ngrams of length 3-5 and Ridge regression (alpha 10). The neural run uses soft-target binary cross entropy and within-group ranking, freezing embeddings and the first six encoder blocks. Hyperparameters were fixed for the three-epoch run rather than selected on the organizer test. All epoch validation results are retained in [training-history.json](results/training-history.json).

## Speed

The **unmodified organizer evaluate.py** reported **13.0 seconds** and **555 graded samples/minute** for 120 public examples, including Python imports, model loading, tokenization and inference. Its output rounds seconds to 0.1. Hardware: `Intel64 Family 6 Model 186 Stepping 3, GenuineIntel`, `Windows-10-10.0.26300-SP0`, CPU FP32, four PyTorch threads, prediction batch size 32. This is not a GPU measurement.

The cleaned DaLAJ test evaluation took 30.79 seconds for 4,228 texts (8238 samples/minute), also including cold subprocess startup. Different input lengths and sample counts make these two throughput figures workload-specific.

The organizer's externally reported starter baseline was Spearman 0.528 and ROC-AUC 0.783, with 714 samples/minute on its laptop. That baseline was not rerun on this machine; its speed is **not** a controlled comparison. Private held-out performance is unknown.

## Data and uncertainty

DaLAJ acceptability labels are binary. Scores 0.95 and 0.35 are heuristic regression targets, so DaLAJ Spearman measures association with a two-level mapping, not independent fine-grained human scoring. Synthetic edits may remain acceptable Swedish. Source train/dev annotations are noisy and correction grouping is limited to recoverable relationships. A single training seed does not quantify training variance. There were **0 exact normalized training-text matches** in the organizer public-test audit, performed after freezing the model.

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
