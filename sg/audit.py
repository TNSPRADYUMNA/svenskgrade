"""Fail closed when corpus splits or checkpoint provenance do not match."""

from pathlib import Path

from .common import ROOT, read_jsonl, sha256


def audit_data(folder=None):
    import json

    folder = Path(folder or ROOT / "data/processed")
    provenance = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    previous_groups, previous_texts, previous_ids = set(), set(), set()
    counts = {}
    for split in ("train", "validation", "test"):
        if sha256(folder / f"{split}.jsonl") != provenance["sha256"][split]:
            raise ValueError(f"Corpus file changed: {split}")
        rows = read_jsonl(folder / f"{split}.jsonl")
        groups, texts, ids = (
            {r["group"] for r in rows},
            {r["text"].casefold() for r in rows},
            {r["id"] for r in rows},
        )
        if previous_groups & groups or previous_texts & texts or previous_ids & ids:
            raise ValueError("Cross-split group, text or ID overlap")
        if len(ids) != len(rows) or any(
            not 0 <= r["score"] <= 1 or not r["text"].strip() for r in rows
        ):
            raise ValueError("Invalid corpus records")
        previous_groups.update(groups)
        previous_texts.update(texts)
        previous_ids.update(ids)
        counts[split] = len(rows)
    return counts
