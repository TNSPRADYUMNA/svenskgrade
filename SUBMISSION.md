# Submission

1. **Code:** https://github.com/TNSPRADYUMNA/svenskgrade
2. **Hugging Face model ID:** [`pradyumna123456/svenskgrade-electra-small`](https://huggingface.co/pradyumna123456/svenskgrade-electra-small)
3. **Hugging Face dataset ID:** [`pradyumna123456/svenskgrade-dalaj`](https://huggingface.co/datasets/pradyumna123456/svenskgrade-dalaj)
4. **Short paper:** [two-page report plus references](paper/paper.pdf)

Model revision: `dcf80341fc49a227ce11e4f50d0ff04ac5ae954e`. Dataset revision: `530d5b1a7aa2488f9c98276f45cd7531888ba872`. Parameter count: **16,083,841** (strictly below 1.3B).

## Required command

```bash
python predict.py --input test.jsonl --output scores.jsonl
```

The predictor preserves IDs, writes one finite 0–1 score per valid input record, and supports long texts with complete overlapping windows. See README for the pinned Python environment, from-scratch downstream training procedure, and exact data preparation.

## Measured public-test result

The unchanged organizer harness reported **Spearman 0.741**, **ROC-AUC 0.905**, and **555 samples/minute**, including model loading. This was measured on the CPU documented in the paper. The 120-example public test was evaluated after validation-based model selection was frozen. No private-test result is available.

The training data uses real DaLAJ examples with expert binary annotations and explicitly tagged synthetic training-only edits. Numeric training scores are heuristic targets, not independently graded continuous human ratings. See [the experiment report](EXPERIMENTS.md) for limitations, failure analysis and raw evidence.
