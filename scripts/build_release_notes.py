"""Generate the corrected experiment report and model card from measured files."""

import shutil

from sg.common import ROOT
from sg.reporting import bundle, ablation_rows, ablation_findings, markdown_table


def build():
    d = bundle()
    c, s, p, t = (d[key] for key in ("config", "selection", "public", "dalaj"))
    c = {**c, "cpu": d["profile"]["cpu"], "platform": d["profile"]["platform"]}
    metrics = markdown_table(
        ["Evaluation", "N", "Spearman", "ROC-AUC"],
        [
            [name, r["samples"], f'{r["spearman"]:.3f}', f'{r["roc_auc"]:.3f}']
            for name, r in [
                ("Lexical / validation", d["lexical"]),
                ("Selected / validation", s["validation"]),
                ("Selected / DaLAJ test", t),
                ("Selected / public assignment test", p),
            ]
        ],
    )
    ablations = markdown_table(
        ["Run", "Rows", "Epochs", "Val AUC", "Val Spearman"], ablation_rows(d)
    )
    errors = markdown_table(
        ["Organizer-labelled poor text", "Issue", "Original score", "Revised score"],
        [
            [
                row["text"],
                row["problem"],
                f'{next(old["prediction"] for old in d["previous"]["examples"] if old["id"] == row["id"]):.3f}',
                f'{row["prediction"]:.3f}',
            ]
            for row in d["misses"]["examples"]
        ],
    )
    speed = markdown_table(
        ["FP32 backend", "Median cold seconds", "Samples/minute"],
        [
            [
                name,
                f'{r["median_cold_seconds"]:.3f}',
                f'{r["median_samples_per_minute"]:.0f}',
            ]
            for name, r in d["profile"]["backends"].items()
        ],
    )
    report = f"""# Measured experiments and corrections

## Data and protocol

The corrected pool contains **{d['provenance']['counts']['train']:,} training rows**, including **{d['provenance']['synthetic_training_rows']:,} tagged synthetic edits**. Validation/test remain 4,536/4,228, with unchanged hashes. Source: DaLAJ-GED-SuperLim 2.0 (CC BY 4.0). Binary annotations map to heuristic targets 0.95/0.35, not independent continuous human ratings. Related groups remain isolated. See [NOTICE](NOTICE.md) for attribution.

The broken modal rule is replaced by an explicit infinitive-to-present verb map: `kan läsa → kan läser`, `kan vara → kan är`. Adverbs, unknown words and intervening tokens are skipped. It no longer manufactures `inter`, `ocksår` or maps `vara → varar`. Other augmentation rules remain noisy heuristics.

The [registered experiment plan](results/experiment-plan.json) uses three one-factor, one-epoch ablations against a one-epoch reference, a three-epoch full-data/unfrozen candidate and a bounded Swedish BERT-base CPU pilot. In the no-synthetic comparison, group selection precedes filtering, preserving identical real examples. Every run uses seed 2026 and the same unchanged DaLAJ validation split. Both the DaLAJ and public assignment tests were evaluated for v1. Revised results are **post-selection diagnostics, not newly unseen tests**. Neither test selects the checkpoint.

## Ablations: what did and did not work

{ablations}

{ablation_findings(d)}

The full-data candidate processes all {d['provenance']['counts']['train']:,} rows with zero frozen layers. Swedish BERT-base is pinned to `ce7c3424687f042f1320e0528293d492c82918c4`. Its 4,000-row, one-epoch pilot is explicitly a feasibility experiment, not an equal-budget architecture comparison. The reported experiments used local CPU; no CUDA device was available. GPU training and inference were not benchmarked. Exact settings and complete histories: [ablation-results.json](results/ablation-results.json).

**Selected candidate: {s['experiment']}**, epoch {s['best_epoch']}, {c['selected_rows']:,} training rows, {c['trainable_parameters']:,}/{c['parameters']:,} trainable/total parameters. Selection maximizes DaLAJ validation ROC-AUC among the completed registered candidates. The selection script does not read public-test data. [Frozen selection](results/selection.json) records the plan and weight hashes.

## Final measured evaluation

{metrics}

The lexical reference is rerun on {d['lexical']['training_rows']:,} corrected rows, matching the short reference's selection. The full-data candidate has a larger training budget; this lexical/neural comparison does not isolate model architecture. Scores are acceptability estimates, not percentages of correct grammar. Private-test performance is unknown.

## Verified misses and annotation noise

The original release had **16/60 poor public texts above 0.8**, with maximum score **0.883900** across all texts. The revised release has **{d['misses']['poor_above_0_8']}/{d['misses']['poor_texts']}** poor texts above 0.8 and maximum **{d['misses']['maximum_score']:.6f}**. These are audits, not tuning objectives.

{errors}

These four short examples were supplied by the reviewer and verified against organizer IDs and labels. Issues refer to ordinary/formal Swedish; register can affect acceptability. The original paper's two malformed DaLAJ sentences labelled `good` are removed as model-error examples. Their low scores may reflect **annotation noise**, not model failure. Source label noise, ambiguous style, lexical/domain cues and imperfect synthetic labels remain limitations. [Original evidence](results/previous-release/public-misses.json) and [revised audit](results/public-misses.json) are retained.

## Startup profile and speed

{speed}

The profile repeats sequential cold subprocesses on the same 120 validation texts, with local FP32 weights and no concurrent training. [Stage timings](results/inference-profile.json) separate artifact resolution, backend imports, model loading, and prediction/I/O. Maximum ONNX/PyTorch difference: **{d['profile']['max_prediction_difference']:.8f}**. The ONNX artifact is an FP32 export of the selected weights, not a replacement model. Export parity also covers long text and empty input. CPU prediction avoids PyTorch/Transformers/scikit-learn imports. Automatic CUDA selection checks both the driver and PyTorch support; explicit overrides exist. CUDA execution was not hardware-tested here.

The unchanged organizer harness measured **{p['organizer_reported_seconds']:.1f}s / {p['organizer_reported_samples_per_minute']:.0f} samples/minute**, including startup and model loading. Hardware: {c['cpu']}, {c['platform']}. The 4,228-text DaLAJ test took **{t['cold_seconds']:.2f}s**, or **{t['samples_per_minute']:.0f}/minute**. Checkpoint downloads are excluded after caching. The externally reported starter baseline's 714/minute uses different hardware and is not a controlled speed comparison.

## Reproducibility and remaining limits

Encoder revisions, dependency versions, seeds, selected IDs, split hashes, training histories and frozen selection are published. Prior artifacts remain addressable by Git/Hub revisions. Only one seed was run. Short ablations do not predict later convergence; the larger-model pilot uses less data. The public test is small and already inspected. Label noise and score calibration remain unresolved. Complete overlapping windows avoid truncation but can miss discourse/cross-window agreement. No error-free grammar assessment is claimed.

See [README](README.md) for Linux/Windows commands and [the paper](paper/paper.pdf) for the two-page report plus references.
"""
    (ROOT / "EXPERIMENTS.md").write_text(report, encoding="utf-8", newline="\n")
    base = (
        "KBLab/bert-base-swedish-cased"
        if "bert" in s["experiment"]
        else "KBLab/electra-small-swedish-cased-discriminator"
    )
    card = f"""---
language: [sv]
license: mit
library_name: transformers
pipeline_tag: text-classification
base_model: {base}
datasets: [pradyumna123456/svenskgrade-dalaj]
tags: [grammaticality, regression, swedish]
---

# SvenskGrade: Swedish grammaticality scoring

Standard single-logit Hugging Face classifier; **{c['parameters']:,} parameters**. Apply sigmoid to the logit. A score is not a calibrated percentage of grammatical correctness. Use the repository predictor for complete long-text windowing; a generic truncated HF pipeline does not implement that policy.

Validation-selected candidate `{s['experiment']}`, epoch {s['best_epoch']}; {c['selected_rows']:,} rows, {c['synthetic_rows']:,} synthetic, {c['freeze_layers']} frozen layers, ranking weight {c['ranking_weight']}. The modal corruption rule was corrected and the model retrained. Seed 2026. Full settings, selection IDs and histories accompany the weights.

{metrics}

Public-test results were already known from v1: this revision's result is a post-selection diagnostic, not a new unseen test. Only DaLAJ validation selected the checkpoint. Private-test performance is unknown. [Actual ablations and what did not work](https://github.com/TNSPRADYUMNA/svenskgrade/blob/main/EXPERIMENTS.md).

Organizer CPU throughput: {p['organizer_reported_samples_per_minute']:.0f}/minute including loading, on the paper's hardware. Included FP32 ONNX weights have verified parity with the HF checkpoint. The predictor uses ONNX on CPU and PyTorch on available supported CUDA hardware; no GPU speed result is claimed.

## Data, limitations and licensing

Data: DaLAJ-GED-SuperLim 2.0, Elena Volodina and Yousuf Ali Mohammed, Språkbanken Text, University of Gothenburg; CC BY 4.0, https://doi.org/10.23695/kxvz-tx42 . Binary labels map to heuristic 0.95/0.35 targets. Tagged synthetic edits are train-only; related groups are split-isolated; background metadata is omitted.

Some poor sentences still receive high scores. Annotation noise, domain/register cues, rare valid phrases, synthetic-label noise, one training seed and cross-window errors limit reliability. See the error audit. Not for consequential learner assessment. Own code/fine-tuned artifact: MIT, retaining KBLab attribution and licensing provenance in `NOTICE.md`; derived data: CC BY 4.0. Source authors do not endorse this work.

[Code, reproduction and paper](https://github.com/TNSPRADYUMNA/svenskgrade).
"""
    (ROOT / "cards/model.md").write_text(card, encoding="utf-8", newline="\n")
    shutil.copy2(
        ROOT / "data/processed/provenance.json", ROOT / "results/data-provenance.json"
    )
    readme = ROOT / "README.md"
    current = readme.read_text(encoding="utf-8").split(
        "\n## Measured submission results\n"
    )[0]
    readme.write_text(
        current
        + "\n## Measured submission results\n\n"
        + metrics
        + f"\nOrganizer CPU throughput: **{p['organizer_reported_samples_per_minute']:.0f}/minute**, including loading. See [EXPERIMENTS.md](EXPERIMENTS.md) for ablations, startup timings, known misses and limits. Private-test performance is unknown.\n",
        encoding="utf-8",
        newline="\n",
    )
    print("Corrected report and model card generated")


if __name__ == "__main__":
    build()
