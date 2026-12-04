# Submission

1. **Code:** https://github.com/TNSPRADYUMNA/svenskgrade
2. **Hugging Face model ID:** [`pradyumna123456/svenskgrade-electra-small`](https://huggingface.co/pradyumna123456/svenskgrade-electra-small)
3. **Hugging Face dataset ID:** [`pradyumna123456/svenskgrade-dalaj`](https://huggingface.co/datasets/pradyumna123456/svenskgrade-dalaj)
4. **Short paper:** [two-page report plus references](paper/paper.pdf)

Model revision: `da5a55672f7a55b5c8bef5636ebdc6be7a5e5067`. Dataset revision: `59267172744171929b1b2580ee0170e87e3fa5b0`. Parameter count: **16,083,841** (strictly below 1.3B).

## Required command

```bash
python predict.py --input test.jsonl --output scores.jsonl
```

The predictor preserves IDs, writes one finite 0–1 score per valid input record, and supports long texts with complete overlapping windows. See README for the pinned Python environment, from-scratch downstream training procedure, and exact data preparation.

## Measured public-test result

The unchanged organizer harness reported **Spearman 0.751**, **ROC-AUC 0.924**, and **8336 samples/minute**, including model loading. This was measured on the CPU documented in the paper. The 120-example public test was re-evaluated after validation-based model selection was frozen, but its examples/results were already inspected for the previous release. This is a diagnostic, not a newly unseen test. No public-test metric selected the checkpoint. No private-test result is available.

The training data uses real DaLAJ examples with expert binary annotations and explicitly tagged synthetic training-only edits. Numeric training scores are heuristic targets, not independently graded continuous human ratings. See [the experiment report](EXPERIMENTS.md) for limitations, failure analysis and raw evidence.
