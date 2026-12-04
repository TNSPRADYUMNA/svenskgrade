"""Build a two-page technical paper plus references from measured experiment files."""

from html import escape
import json
from pathlib import Path

from reportlab import __file__ as reportlab_file
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    KeepTogether,
)

from sg.common import ROOT, read_jsonl, save_json, sha256


def build():
    selection = json.loads((ROOT / "results/selection.json").read_text(encoding="utf-8"))
    config = json.loads((ROOT / "results/training-config.json").read_text(encoding="utf-8"))
    lexical = json.loads((ROOT / "results/lexical-validation.json").read_text(encoding="utf-8"))
    dalaj = json.loads((ROOT / "results/dalaj-test.json").read_text(encoding="utf-8"))
    public = json.loads((ROOT / "results/public-test.json").read_text(encoding="utf-8"))
    diagnostics = json.loads((ROOT / "results/dalaj-test-examples.json").read_text(encoding="utf-8"))
    errors = sorted(
        [row for row in diagnostics if len(row["text"]) <= 160],
        key=lambda row: row["absolute_error"],
        reverse=True,
    )
    provenance = json.loads((ROOT / "data/processed/provenance.json").read_text(encoding="utf-8"))
    folder = ROOT / "paper"
    folder.mkdir(exist_ok=True)
    fonts = Path(reportlab_file).parent / "fonts"
    pdfmetrics.registerFont(TTFont("Vera", str(fonts / "Vera.ttf")))
    pdfmetrics.registerFont(TTFont("VeraBold", str(fonts / "VeraBd.ttf")))
    pdfmetrics.registerFontFamily(
        "Vera", normal="Vera", bold="VeraBold", italic="Vera", boldItalic="VeraBold"
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="PaperBody",
            fontName="Vera",
            fontSize=9.2,
            leading=13,
            spaceAfter=8,
            textColor=colors.HexColor("#202a36"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="PaperTitle",
            fontName="VeraBold",
            fontSize=18,
            leading=23,
            spaceAfter=12,
            textColor=colors.HexColor("#17374d"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="PaperHeading",
            fontName="VeraBold",
            fontSize=11,
            leading=15,
            spaceBefore=9,
            spaceAfter=6,
            textColor=colors.HexColor("#17374d"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="PaperSmall",
            fontName="Vera",
            fontSize=8,
            leading=11,
            spaceAfter=6,
            textColor=colors.HexColor("#4c5e6e"),
        )
    )
    story, sections = [], []

    def paragraph(text):
        story.append(Paragraph(text, styles["PaperBody"]))

    def section(title, text):
        story.append(Paragraph(title, styles["PaperHeading"]))
        paragraph(text)
        sections.append((title, text))

    def table(values, widths):
        rows = [
            [Paragraph(escape(str(cell)), styles["PaperSmall"]) for cell in row]
            for row in values
        ]
        result = Table(rows, colWidths=widths, hAlign="LEFT")
        result.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf0f4")),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#91a8ba")),
                    ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor("#dbe3e9")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.extend([result, Spacer(1, 8)])

    story.append(
        Paragraph(
            "SvenskGrade: Compact Swedish<br/>Grammaticality Scoring",
            styles["PaperTitle"],
        )
    )
    paragraph(
        "<b>Technical report.</b> A reproducible submission using a small Swedish ELECTRA encoder, real learner-language annotations, and a standard Hugging Face checkpoint."
    )
    section(
        "1. Approach",
        f"We adapt KBLab's Swedish ELECTRA-small discriminator [1,2] into a single-logit sequence scorer with {config['parameters']:,} parameters. The score is sigmoid(logit). This compact native-Swedish encoder was chosen for CPU feasibility and a substantially smaller model than the 1.3B-parameter ceiling; it is not assumed to outperform larger encoders. A lexical TF-IDF/Ridge baseline provides a simpler alternative. No task-specific model from another submission is reused.",
    )
    section(
        "2. Data and targets",
        "The source is DaLAJ-GED-SuperLim 2.0 [3], containing learner sentences, expert corrections and coursebook examples, licensed CC BY 4.0. We normalize Unicode/whitespace, join identical texts and recoverable corrected variants into groups, remove conflicting labels, and purge lower-priority records when a related group occurs in validation or test. Retained records keep their original partition. Learner background metadata is omitted. Correct/incorrect annotations map to heuristic targets 0.95/0.35; these are not independently graded human scores.",
    )
    table(
        [
            ["Partition", "Rows", "Purpose"],
            [
                "Train",
                provenance["counts"]["train"],
                "Includes 4,199 tagged training-only corruptions",
            ],
            [
                "Validation",
                provenance["counts"]["validation"],
                "Checkpoint selection only",
            ],
            [
                "Test",
                provenance["counts"]["test"],
                "Retained official DaLAJ test records",
            ],
        ],
        [90, 65, 335],
    )
    paragraph(
        "Synthetic training variants alter determiner/agreement forms, modal inflection or duplicate a word. They share their source group. Such edits are noisy: some remain grammatical. Up to 16,000 rows are selected by whole groups, and the exact selected IDs are released. Neither the organizer's toy training set nor its test labels are used for fitting."
    )
    section(
        "3. Training and reproducibility",
        f"We freeze the embeddings and first six of twelve encoder blocks and fine-tune the upper blocks and new scoring head. AdamW uses learning rate 3e-5, weight decay 0.01, 10% warm-up and cosine decay, three epochs, batch size 24, gradient clipping at 1.0 and seed 2026. Soft-target binary cross entropy is combined with a 0.1-weight, 0.5-margin ranking term for different-score variants sharing a batch group. The best epoch is selected by validation ROC-AUC (epoch {selection['best_epoch']}). Source revisions, dependency versions, data hashes and selection fingerprints are recorded.",
    )
    story.append(PageBreak())
    story.append(
        Paragraph("Experiments, results and limitations", styles["PaperTitle"])
    )
    section(
        "4. Experiments",
        "We compare a character-ngram TF-IDF/Ridge baseline (3-5 character ngrams; alpha 10) with the adapted encoder on identical selected training data. The organizer's 120-example public test is downloaded and scored only after checkpoint selection is frozen. The unmodified organizer evaluate.py invokes our required predict.py interface and includes imports, model loading, tokenization and inference in its timing. No private-test result is available.",
    )
    table(
        [
            ["Evaluation", "Spearman", "ROC-AUC"],
            [
                "Lexical / DaLAJ validation",
                f"{lexical['spearman']:.3f}",
                f"{lexical['roc_auc']:.3f}",
            ],
            [
                "ELECTRA / DaLAJ validation",
                f"{selection['validation']['spearman']:.3f}",
                f"{selection['validation']['roc_auc']:.3f}",
            ],
            [
                "ELECTRA / DaLAJ test",
                f"{dalaj['spearman']:.3f}",
                f"{dalaj['roc_auc']:.3f}",
            ],
            [
                "ELECTRA / public assignment test",
                f"{public['spearman']:.3f}",
                f"{public['roc_auc']:.3f}",
            ],
        ],
        [260, 110, 120],
    )
    section(
        "5. Speed and passage handling",
        f"On {escape(config['cpu'])} ({escape(config['platform'])}), using CPU FP32, four PyTorch threads and inference batches of 32, the organizer reported {public['organizer_reported_seconds']:.1f} seconds and {public['organizer_reported_samples_per_minute']:.0f} samples/minute for its 120 inputs. Its printed seconds are rounded to 0.1 s. Longer inputs are fully covered by 128-token windows with overlap 32. Scores combine 0.75 times the window mean and 0.25 times the minimum. This fixed rule limits dilution of local errors; it is not tuned on the organizer test. Hardware differs from the published starter baseline, so their speeds are not directly comparable.",
    )
    examples = errors[:2]
    failure_text = " ".join(
        f"A DaLAJ example labeled {escape(row['label'])} (target {row['score']:.2f}) received {row['prediction']:.2f}: &quot;{escape(row['text'])}&quot;."
        for row in examples
    )
    section(
        "6. Limitations and error analysis",
        "Binary annotations cannot establish fine-grained score calibration. Lexical/source cues, rare names, valid unusual constructions, and spelling or punctuation can be confused with grammar. Noisy training-only corruptions may create false negatives. Correction grouping is limited by recoverable source annotations, and exact matching does not remove all semantic overlap. One training seed and a small organizer public test limit confidence in generalization. "
        + failure_text,
    )
    paragraph(
        "<b>Submission artifacts.</b> Code: github.com/TNSPRADYUMNA/svenskgrade. Model: pradyumna123456/svenskgrade-electra-small. Data: pradyumna123456/svenskgrade-dalaj. The exact published revisions are recorded in hub_manifest.json. Independent evaluators can reproduce downstream training from the pinned pretrained encoder; upstream language-model pretraining is outside this work."
    )
    story.append(PageBreak())
    story.append(Paragraph("References", styles["PaperTitle"]))
    references = [
        "[1] KBLab / National Library of Sweden. Swedish ELECTRA-small discriminator. Pinned revision fe42404c3238a1fccb8e8d8119f3721eb4ac7792. https://huggingface.co/KBLab/electra-small-swedish-cased-discriminator",
        "[2] Clark, K., Luong, M.-T., Le, Q. V., and Manning, C. D. (2020). ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators. https://arxiv.org/abs/2003.10555",
        "[3] Volodina, E., Ali Mohammed, Y., Berdicevskis, A., Bouma, G., and Öhman, J. (2023). DaLAJ-GED: a dataset for Grammatical Error Detection tasks on Swedish. NLP4CALL, 94-101. https://aclanthology.org/2023.nlp4call-1.11/ . Dataset release: https://doi.org/10.23695/kxvz-tx42 (CC BY 4.0).",
        "[4] Malmsten, M., Börjeson, L., and Haffenden, C. (2020). Playing with Words at the National Library of Sweden - Making a Swedish BERT. https://arxiv.org/abs/2007.01658",
        "[5] AI Sweden assignment and public evaluation interface. https://github.com/nicher92/swedish_correctness_classifier . Revision a3f4f81b16694473f528975f20939e4ca586c88a.",
    ]
    for reference in references:
        paragraph(escape(reference))

    def decorate(canvas, document):
        canvas.setStrokeColor(colors.HexColor("#91a8ba"))
        canvas.line(49, 40, A4[0] - 49, 40)
        canvas.setFont("Vera", 8)
        canvas.setFillColor(colors.HexColor("#657788"))
        canvas.drawString(49, 27, "SvenskGrade | Reproducible experiment report")
        canvas.drawRightString(A4[0] - 49, 27, str(document.page))

    document = SimpleDocTemplate(
        str(folder / "paper.pdf"),
        pagesize=A4,
        rightMargin=49,
        leftMargin=49,
        topMargin=42,
        bottomMargin=53,
        title="SvenskGrade: Compact Swedish Grammaticality Scoring",
        author="TNSPRADYUMNA",
    )
    document.build(story, onFirstPage=decorate, onLaterPages=decorate)
    (folder / "paper.md").write_text(
        "# SvenskGrade: Compact Swedish Grammaticality Scoring\n\n"
        + "\n\n".join("## " + title + "\n\n" + text for title, text in sections)
        + "\n\n## References\n\n"
        + "\n\n".join(references),
        encoding="utf-8",
        newline="\n",
    )
    print(folder / "paper.pdf")


if __name__ == "__main__":
    build()
