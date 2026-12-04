# Measured experiments and corrections

## Data and protocol

The corrected pool contains **38,301 training rows**, including **4,222 tagged synthetic edits**. Validation/test remain 4,536/4,228, with unchanged hashes. Source: DaLAJ-GED-SuperLim 2.0 (CC BY 4.0). Binary annotations map to heuristic targets 0.95/0.35, not independent continuous human ratings. Related groups remain isolated. See [NOTICE](NOTICE.md) for attribution.

The broken modal rule is replaced by an explicit infinitive-to-present verb map: `kan läsa → kan läser`, `kan vara → kan är`. Adverbs, unknown words and intervening tokens are skipped. It no longer manufactures `inter`, `ocksår` or maps `vara → varar`. Other augmentation rules remain noisy heuristics.

The [registered experiment plan](results/experiment-plan.json) uses three one-factor, one-epoch ablations against a one-epoch reference, a three-epoch full-data/unfrozen candidate and a bounded Swedish BERT-base CPU pilot. In the no-synthetic comparison, group selection precedes filtering, preserving identical real examples. Every run uses seed 2026 and the same unchanged DaLAJ validation split. Both the DaLAJ and public assignment tests were evaluated for v1. Revised results are **post-selection diagnostics, not newly unseen tests**. Neither test selects the checkpoint.

## Ablations: what did and did not work

| Run | Rows | Epochs | Val AUC | Val Spearman |
| --- | --- | --- | --- | --- |
| reference | 16000 | 1 | 0.8646 | 0.6310 |
| no-synthetic | 14222 | 1 | 0.8695 | 0.6396 |
| no-ranking | 16000 | 1 | 0.8741 | 0.6475 |
| unfrozen | 16000 | 1 | 0.8867 | 0.6693 |
| full-unfrozen | 38301 | 3 | 0.9184 | 0.7243 |
| bert-base-pilot | 4000 | 1 | 0.9088 | 0.7076 |


Removing synthetic examples changed one-epoch validation ROC-AUC by +0.0050. Removing ranking loss changed one-epoch validation ROC-AUC by +0.0095. Unfreezing all encoder layers changed one-epoch validation ROC-AUC by +0.0221. Full-data validation ROC-AUC by epoch: 0.9093, 0.9180, 0.9184; best epoch 3. These single-seed, one-epoch comparisons are directional diagnostics, not significance tests. The three-epoch full-data run and smaller-data BERT pilot have different budgets and cannot isolate architecture or dataset-size effects.

The full-data candidate processes all 38,301 rows with zero frozen layers. Swedish BERT-base is pinned to `ce7c3424687f042f1320e0528293d492c82918c4`. Its 4,000-row, one-epoch pilot is explicitly a feasibility experiment, not an equal-budget architecture comparison. The reported experiments used local CPU; no CUDA device was available. GPU training and inference were not benchmarked. Exact settings and complete histories: [ablation-results.json](results/ablation-results.json).

**Selected candidate: full-unfrozen**, epoch 3, 38,301 training rows, 16,083,841/16,083,841 trainable/total parameters. Selection maximizes DaLAJ validation ROC-AUC among the completed registered candidates. The selection script does not read public-test data. [Frozen selection](results/selection.json) records the plan and weight hashes.

## Final measured evaluation

| Evaluation | N | Spearman | ROC-AUC |
| --- | --- | --- | --- |
| Lexical / validation | 4536 | 0.547 | 0.816 |
| Selected / validation | 4536 | 0.724 | 0.918 |
| Selected / DaLAJ test | 4228 | 0.716 | 0.914 |
| Selected / public assignment test | 120 | 0.751 | 0.924 |


The lexical reference is rerun on 16,000 corrected rows, matching the short reference's selection. The full-data candidate has a larger training budget; this lexical/neural comparison does not isolate model architecture. Scores are acceptability estimates, not percentages of correct grammar. Private-test performance is unknown.

## Verified misses and annotation noise

The original release had **16/60 poor public texts above 0.8**, with maximum score **0.883900** across all texts. The revised release has **13/60** poor texts above 0.8 and maximum **0.929937**. These are audits, not tuning objectives.

| Organizer-labelled poor text | Issue | Original score | Revised score |
| --- | --- | --- | --- |
| Bil stod parkerad utanför huset hela natten. | missing article in ordinary prose | 0.879 | 0.923 |
| Oss två borde prata. | subject pronoun case in formal Swedish | 0.878 | 0.912 |
| Fönstren är smutsig. | plural agreement | 0.882 | 0.927 |
| Företaget planerar att anställa mer utvecklare nästa år. | mer instead of fler for countable plural | 0.874 | 0.922 |


These four short examples were supplied by the reviewer and verified against organizer IDs and labels. Issues refer to ordinary/formal Swedish; register can affect acceptability. The original paper's two malformed DaLAJ sentences labelled `good` are removed as model-error examples. Their low scores may reflect **annotation noise**, not model failure. Source label noise, ambiguous style, lexical/domain cues and imperfect synthetic labels remain limitations. [Original evidence](results/previous-release/public-misses.json) and [revised audit](results/public-misses.json) are retained.

## Startup profile and speed

| FP32 backend | Median cold seconds | Samples/minute |
| --- | --- | --- |
| torch | 11.099 | 649 |
| onnx | 1.049 | 6862 |


The profile repeats sequential cold subprocesses on the same 120 validation texts, with local FP32 weights and no concurrent training. [Stage timings](results/inference-profile.json) separate artifact resolution, backend imports, model loading, and prediction/I/O. Maximum ONNX/PyTorch difference: **0.00000168**. The ONNX artifact is an FP32 export of the selected weights, not a replacement model. Export parity also covers long text and empty input. CPU prediction avoids PyTorch/Transformers/scikit-learn imports. Automatic CUDA selection checks both the driver and PyTorch support; explicit overrides exist. CUDA execution was not hardware-tested here.

The unchanged organizer harness measured **0.9s / 8336 samples/minute**, including startup and model loading. Hardware: 13th Gen Intel(R) Core(TM) i7-1355U, Windows-10-10.0.26300-SP0. The 4,228-text DaLAJ test took **15.62s**, or **16240/minute**. Checkpoint downloads are excluded after caching. The externally reported starter baseline's 714/minute uses different hardware and is not a controlled speed comparison.

## Reproducibility and remaining limits

Encoder revisions, dependency versions, seeds, selected IDs, split hashes, training histories and frozen selection are published. Prior artifacts remain addressable by Git/Hub revisions. Only one seed was run. Short ablations do not predict later convergence; the larger-model pilot uses less data. The public test is small and already inspected. Label noise and score calibration remain unresolved. Complete overlapping windows avoid truncation but can miss discourse/cross-window agreement. No error-free grammar assessment is claimed.

See [README](README.md) for Linux/Windows commands and [the paper](paper/paper.pdf) for the two-page report plus references.
