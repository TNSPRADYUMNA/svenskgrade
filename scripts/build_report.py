"""Build the two-page corrected paper plus references from actual experiment files."""

from html import escape
from pathlib import Path

from reportlab import __file__ as reportlab_file
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)

from sg.common import ROOT
from sg.reporting import bundle, ablation_rows, ablation_findings, markdown_table


def build():
    d = bundle()
    c, s, p, t = (d[key] for key in ("config", "selection", "public", "dalaj"))
    c = {**c, "cpu": d["profile"]["cpu"], "platform": d["profile"]["platform"]}
    fonts = Path(reportlab_file).parent / "fonts"
    pdfmetrics.registerFont(TTFont("Vera", str(fonts / "Vera.ttf")))
    pdfmetrics.registerFont(TTFont("VeraBold", str(fonts / "VeraBd.ttf")))
    pdfmetrics.registerFontFamily(
        "Vera", normal="Vera", bold="VeraBold", italic="Vera", boldItalic="VeraBold"
    )
    body = ParagraphStyle(
        "body",
        fontName="Vera",
        fontSize=9,
        leading=12,
        spaceAfter=7,
        textColor=colors.HexColor("#202a36"),
    )
    heading = ParagraphStyle(
        "heading",
        parent=body,
        fontName="VeraBold",
        fontSize=11,
        leading=14,
        spaceBefore=7,
        textColor=colors.HexColor("#17374d"),
    )
    title = ParagraphStyle(
        "title", parent=heading, fontSize=17, leading=21, spaceAfter=11
    )
    small = ParagraphStyle("small", parent=body, fontSize=7.8, leading=10, spaceAfter=1)
    story, markdown = [], []

    def paragraph(text):
        story.append(Paragraph(text, body))
        markdown.append(text)

    def section(name, text):
        story.append(Paragraph(name, heading))
        markdown.append("## " + name)
        paragraph(text)

    def table(rows, widths):
        cells = [[Paragraph(escape(str(cell)), small) for cell in row] for row in rows]
        item = Table(cells, colWidths=widths, hAlign="LEFT")
        item.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf0f4")),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.HexColor("#91a8ba")),
                    ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.HexColor("#dbe3e9")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.extend([item, Spacer(1, 6)])
        markdown.append(markdown_table(rows[0], rows[1:]))

    story.append(Paragraph("SvenskGrade: Swedish<br/>Grammaticality Scoring", title))
    paragraph(
        "<b>Technical report, revised.</b> A reproducible compact scorer, controlled training ablations and explicit error/startup analysis."
    )
    section(
        "1. Approach and data",
        f"We choose native Swedish encoders for CPU feasibility and direct scalar prediction. We fine-tune a single-logit encoder and apply sigmoid to estimate acceptability. The selected checkpoint has {c['parameters']:,} parameters, below 1.3B. The registered experiments compare KBLab ELECTRA-small [1,2] with a bounded Swedish BERT-base pilot [4]. Real data is DaLAJ-GED-SuperLim 2.0 [3], CC BY 4.0. Binary labels map to heuristic 0.95/0.35 targets, not independently graded continuous grammar ratings.",
    )
    paragraph(
        f"Unicode/whitespace normalization, corrected-variant grouping, contradictory-label removal and higher-priority held-out group exclusion preserve original partitions. The corrected pool has {d['provenance']['counts']['train']:,} training rows ({d['provenance']['synthetic_training_rows']:,} tagged synthetic), 4,536 validation and 4,228 test rows. Validation/test hashes are unchanged. Learner-background metadata is omitted. Modal augmentation now uses explicit verb pairs (läsa/läser; vara/är), skipping adverbs and unknown words. The old unrestricted suffix rule manufactured non-words; it was removed before retraining. Other heuristic edits remain noisy."
    )
    section(
        "2. Training and experiment design",
        "Seed 2026; AdamW 3e-5, weight decay .01, 10% warm-up/cosine decay, gradient clip 1.0, length 128. Matched runs use batch 24 and one epoch. Reference: 16,000 whole-group-selected rows, embeddings/first six layers frozen, BCE plus .1-weight/.5-margin ranking. One factor changes per ablation. No-synthetic filtering happens after identical group selection, preserving the real examples. The all-data/unfrozen run uses three epochs. The BERT pilot uses 4,000 rows, one epoch and batch 8 on CPU; it is not an equal-budget architecture comparison.",
    )
    table(
        [["Run", "Rows", "Epochs", "Val AUC", "Val Spearman"], *ablation_rows(d)],
        [150, 75, 55, 95, 115],
    )
    section("3. What did and did not work", ablation_findings(d))
    paragraph(
        f"Candidate <b>{s['experiment']}</b>, epoch {s['best_epoch']}, maximized DaLAJ validation ROC-AUC across the registered completed runs. It uses {c['selected_rows']:,} rows and {c['trainable_parameters']:,} trainable parameters. Selection never reads organizer test data. Exact configurations, histories, group IDs, seeds and hashes are public. All runs used local CPU; no CUDA device was available. GPU hardware performance was not evaluated."
    )
    story.append(PageBreak())
    story.append(Paragraph("Evaluation, speed and limitations", title))
    section(
        "4. Final evaluation",
        "The unchanged organizer harness [5] runs the required JSONL predictor and times imports, model loading and inference. Both DaLAJ and public assignment tests were evaluated for v1 and are reused here for post-selection diagnostics. Only DaLAJ validation selects the model. The private assignment test remains unavailable.",
    )
    table(
        [
            ["Evaluation", "N", "Spearman", "ROC-AUC"],
            *[
                [name, r["samples"], f'{r["spearman"]:.3f}', f'{r["roc_auc"]:.3f}']
                for name, r in [
                    ("TF-IDF/Ridge / validation", d["lexical"]),
                    ("Selected / validation", s["validation"]),
                    ("Selected / DaLAJ test", t),
                    ("Selected / public assignment test", p),
                ]
            ],
        ],
        [245, 65, 90, 90],
    )
    profile = d["profile"]["backends"]
    section(
        "5. Startup and inference speed",
        f"On {escape(c['cpu'])}, {escape(c['platform'])}, four model-inference threads, the organizer measured {p['organizer_reported_seconds']:.1f}s and {p['organizer_reported_samples_per_minute']:.0f} samples/minute for 120 texts. The 4,228-text test took {t['cold_seconds']:.2f}s ({t['samples_per_minute']:.0f}/minute). We profile three sequential cold subprocesses per backend on the same 120 validation texts, with local FP32 weights and no concurrent training. Median PyTorch startup-plus-inference: {profile['torch']['median_cold_seconds']:.3f}s; ONNX: {profile['onnx']['median_cold_seconds']:.3f}s. Stage timings separate imports, loading and scoring. Maximum score difference: {d['profile']['max_prediction_difference']:.8f}. CPU ONNX avoids heavy training-library imports; CUDA is automatically selected when supported, but was not hardware-tested. The external baseline's 714/minute used different hardware, so it is not a controlled speed comparison.",
    )
    paragraph(
        "Long texts use complete 128-token windows with overlap 32; score = .75 window mean + .25 minimum. This fixed rule can miss cross-window/discourse errors. The same HF weights are exported in FP32; export/reload tests cover empty and long text. Prediction errors are reported explicitly."
    )
    section(
        "6. Verified misses and remaining limits",
        f"The original model scored 16/60 poor public texts above .8; its maximum was .883900. Revised: {d['misses']['poor_above_0_8']}/60 above .8, maximum {d['misses']['maximum_score']:.6f}. Four public-assignment examples, verified against organizer labels, illustrate remaining misses in ordinary/formal Swedish.",
    )
    table(
        [
            ["Organizer-labelled poor text", "Issue", "Old", "Revised"],
            *[
                [
                    r["text"],
                    r["problem"],
                    f'{next(old["prediction"] for old in d["previous"]["examples"] if old["id"]==r["id"]):.2f}',
                    f'{r["prediction"]:.2f}',
                ]
                for r in d["misses"]["examples"]
            ],
        ],
        [255, 145, 40, 50],
    )
    paragraph(
        "The earlier paper's malformed DaLAJ sentences labelled good are removed as model-error evidence: their low scores may expose annotation noise. Binary/heuristic targets do not calibrate continuous scores. Label noise, register/domain cues, imperfect corruptions and cross-window errors remain. One seed and short ablations cannot establish significance or later convergence; the smaller-budget BERT pilot does not isolate architecture effects. The inspected public set is small. Not intended for consequential learner assessment."
    )
    story.append(PageBreak())
    story.append(Paragraph("References and artifacts", title))
    references = [
        "[1] KBLab. Swedish ELECTRA-small discriminator. https://huggingface.co/KBLab/electra-small-swedish-cased-discriminator . Revision fe42404c3238a1fccb8e8d8119f3721eb4ac7792.",
        "[2] Clark et al. (2020). ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators. https://arxiv.org/abs/2003.10555 .",
        "[3] Volodina, Ali Mohammed, Berdicevskis, Bouma and Öhman (2023). DaLAJ-GED: a dataset for Grammatical Error Detection tasks on Swedish. NLP4CALL, 94-101. https://aclanthology.org/2023.nlp4call-1.11/ . Data: https://doi.org/10.23695/kxvz-tx42 (CC BY 4.0).",
        "[4] Malmsten, Börjeson and Haffenden (2020). Playing with Words at the National Library of Sweden - Making a Swedish BERT. https://arxiv.org/abs/2007.01658 . KBLab/bert-base-swedish-cased revision ce7c3424687f042f1320e0528293d492c82918c4.",
        "[5] AI Sweden assignment and evaluation interface. https://github.com/nicher92/swedish_correctness_classifier . Revision a3f4f81b16694473f528975f20939e4ca586c88a.",
        "Code, experiment plan, histories, profiles and paper: https://github.com/TNSPRADYUMNA/svenskgrade . Model: https://huggingface.co/pradyumna123456/svenskgrade-electra-small . Data: https://huggingface.co/datasets/pradyumna123456/svenskgrade-dalaj . Exact published revisions: hub_manifest.json. Reproducible downstream fine-tuning from pinned pretrained encoders; upstream pretraining is outside this work.",
    ]
    for reference in references:
        paragraph(escape(reference))

    def decorate(canvas, doc):
        canvas.setStrokeColor(colors.HexColor("#91a8ba"))
        canvas.line(49, 40, A4[0] - 49, 40)
        canvas.setFont("Vera", 8)
        canvas.drawString(
            49, 27, "SvenskGrade | Revised reproducible experiment report"
        )
        canvas.drawRightString(A4[0] - 49, 27, str(doc.page))

    folder = ROOT / "paper"
    folder.mkdir(exist_ok=True)
    SimpleDocTemplate(
        str(folder / "paper.pdf"),
        pagesize=A4,
        leftMargin=49,
        rightMargin=49,
        topMargin=38,
        bottomMargin=53,
        title="SvenskGrade: Swedish Grammaticality Scoring",
        author="TNSPRADYUMNA",
    ).build(story, onFirstPage=decorate, onLaterPages=decorate)
    (folder / "paper.md").write_text(
        "# SvenskGrade: Swedish Grammaticality Scoring\n\n" + "\n\n".join(markdown),
        encoding="utf-8",
        newline="\n",
    )
    print(folder / "paper.pdf")


if __name__ == "__main__":
    build()
