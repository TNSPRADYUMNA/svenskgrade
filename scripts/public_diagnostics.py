"""Audit organizer-labelled misses; public examples never select checkpoints."""

import json

from sg.common import ROOT, read_jsonl, save_json

EXAMPLES = {
    "Fönstren är smutsig.": "plural agreement",
    "Bil stod parkerad utanför huset hela natten.": "missing article in ordinary prose",
    "Oss två borde prata.": "subject pronoun case in formal Swedish",
    "Företaget planerar att anställa mer utvecklare nästa år.": "mer instead of fler for countable plural",
}


def build():
    inputs = read_jsonl(ROOT / "cache/organizer/data/test.jsonl")
    labels = {
        row["id"]: row
        for row in read_jsonl(ROOT / "cache/organizer/data/test_labels.jsonl")
    }
    predictions = {
        row["id"]: row["score"]
        for row in read_jsonl(ROOT / "results/public-test.scores.jsonl")
    }
    poor = [
        predictions[row["id"]] for row in inputs if labels[row["id"]]["label"] == "poor"
    ]
    examples = [
        {
            "id": row["id"],
            "text": row["text"],
            "problem": EXAMPLES[row["text"]],
            "label": labels[row["id"]]["label"],
            "prediction": predictions[row["id"]],
        }
        for row in inputs
        if row["text"] in EXAMPLES
    ]
    if len(examples) != len(EXAMPLES) or any(
        row["label"] != "poor" for row in examples
    ):
        raise ValueError("Could not verify the requested public-test error examples")
    result = {
        "poor_texts": len(poor),
        "poor_above_0_8": sum(score > 0.8 for score in poor),
        "maximum_score": max(predictions.values()),
        "minimum_score": min(predictions.values()),
        "examples": examples,
        "interpretation": "Known organizer-labelled poor examples; diagnostic only. A score is not a calibrated percentage of grammatical correctness. Low-scoring source-labelled good DaLAJ sentences are not automatically model errors: annotation noise must be considered.",
    }
    save_json(ROOT / "results/public-misses.json", result)
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    build()
