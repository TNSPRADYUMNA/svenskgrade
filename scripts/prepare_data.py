"""Build a licensed, group-isolated DaLAJ dataset without learner metadata."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata
import urllib.request
import zipfile

from sg.common import ROOT, SETTINGS, save_json, sha256, write_jsonl


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


class Groups:
    def __init__(self):
        self.parents = {}

    def find(self, key):
        self.parents.setdefault(key, key)
        if self.parents[key] != key:
            self.parents[key] = self.find(self.parents[key])
        return self.parents[key]

    def join(self, a, b):
        left, right = self.find(a), self.find(b)
        if left != right:
            self.parents[max(left, right)] = min(left, right)


def corrected_text(row):
    text, meta = row["sentence"], row.get("meta", {})
    if row["label"] == "correct":
        return normalize(text)
    span, pair = meta.get("error_span", {}), meta.get("confusion_pair", {})
    start, stop, replacement = (
        span.get("start"),
        span.get("stop"),
        pair.get("correction"),
    )
    if (
        not isinstance(start, int)
        or not isinstance(stop, int)
        or not 0 <= start <= stop <= len(text)
        or not isinstance(replacement, str)
    ):
        return None
    return normalize(text[:start] + replacement + text[stop:])


MODAL_FORMS = {
    "arbeta": "arbetar",
    "betala": "betalar",
    "bo": "bor",
    "bygga": "bygger",
    "börja": "börjar",
    "få": "får",
    "göra": "gör",
    "gå": "går",
    "ha": "har",
    "hjälpa": "hjälper",
    "hitta": "hittar",
    "höra": "hör",
    "komma": "kommer",
    "köpa": "köper",
    "läsa": "läser",
    "lämna": "lämnar",
    "prata": "pratar",
    "resa": "reser",
    "ringa": "ringer",
    "se": "ser",
    "skriva": "skriver",
    "spela": "spelar",
    "tala": "talar",
    "ta": "tar",
    "vara": "är",
    "äta": "äter",
}


def modal_corruptions(text):
    """Only direct modal + whitelisted infinitive -> attested present-tense form.

    Unknown words and intervening adverbs are deliberately left alone. This avoids
    invented forms such as 'inter', 'ocksår', and 'varar' for the verb 'vara'.
    """
    for match in re.finditer(r"\bkan\s+([a-zåäö]+)\b", text, flags=re.IGNORECASE):
        present = MODAL_FORMS.get(match.group(1).casefold())
        if present is not None:
            if match.group(1)[:1].isupper():
                present = present.capitalize()
            yield (
                text[: match.start(1)] + present + text[match.end(1) :],
                "modal_inflection",
            )


def corrupt(text, rng):
    """Conservative, explicitly heuristic edits; no claim of native-speaker gold labels."""
    patterns = [
        (r"\ben\b", "ett", "gender"),
        (r"\bett\b", "en", "gender"),
        (r"\bden\b", "det", "agreement"),
        (r"\bdet\b", "den", "agreement"),
        (r"\bmin\b", "mitt", "agreement"),
        (r"\bmitt\b", "min", "agreement"),
    ]
    candidates = list(modal_corruptions(text))
    for pattern, replacement, error in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            value = replacement
            if match.group(0)[:1].isupper():
                value = value[:1].upper() + value[1:]
            edited = text[: match.start()] + value + text[match.end() :]
            if edited != text:
                candidates.append((edited, error))
    # A duplicated ordinary word is a distinct, easy corruption category.
    tokens = list(re.finditer(r"\b[a-zåäö]{3,}\b", text, flags=re.IGNORECASE))
    if tokens:
        match = rng.choice(tokens)
        candidates.append(
            (
                text[: match.end()] + " " + match.group(0) + text[match.end() :],
                "duplication",
            )
        )
    return rng.choice(candidates) if candidates else None


def build(archive, output, seed=2026, augment_fraction=0.25):
    if sha256(archive) != SETTINGS["source_sha256"]:
        raise ValueError("DaLAJ archive fingerprint changed")
    rows, groups = [], Groups()
    source_counts, dropped = {}, Counter()
    with zipfile.ZipFile(archive) as bundle:
        for partition, suffix in [
            ("train", "train"),
            ("validation", "dev"),
            ("test", "test"),
        ]:
            name = f"dalaj-ged-superlim/dalaj-ged-superlim_{suffix}.jsonl"
            raw = [
                json.loads(line)
                for line in bundle.read(name).decode("utf-8-sig").splitlines()
                if line.strip()
            ]
            source_counts[partition] = len(raw)
            for i, row in enumerate(raw):
                text = normalize(row["sentence"])
                if (
                    row["label"] not in {"correct", "incorrect"}
                    or not text
                    or "\ufffd" in text
                ):
                    dropped["invalid_record"] += 1
                    continue
                corrected = corrected_text(row)
                key = text.casefold()
                groups.find(key)
                if corrected:
                    groups.join(key, corrected.casefold())
                rows.append(
                    {
                        "id": f"dalaj-{suffix}-{i:05d}",
                        "text": text,
                        "label": "good" if row["label"] == "correct" else "poor",
                        "score": (
                            SETTINGS["correct_score"]
                            if row["label"] == "correct"
                            else SETTINGS["incorrect_score"]
                        ),
                        "error_type": str(
                            row.get("meta", {}).get("error_label", "")
                        ).strip(),
                        "source": "dalaj-ged-superlim-2.0",
                        "original_split": partition,
                        "key": key,
                    }
                )
    labels = defaultdict(set)
    priority = {"train": 0, "validation": 1, "test": 2}
    owners = {}
    for row in rows:
        labels[row["key"]].add(row["label"])
        row["group"] = hashlib.sha256(groups.find(row["key"]).encode()).hexdigest()[:24]
        owners[row["group"]] = max(
            priority[row["original_split"]], owners.get(row["group"], -1)
        )
    output_rows, seen = {name: [] for name in priority}, set()
    # Highest-priority official split wins; records are dropped, never moved into another split.
    for row in sorted(rows, key=lambda r: (-priority[r["original_split"]], r["id"])):
        if len(labels[row["key"]]) > 1:
            dropped["conflicting_text_labels"] += 1
        elif priority[row["original_split"]] != owners[row["group"]]:
            dropped["heldout_related_group"] += 1
        elif row["key"] in seen:
            dropped["duplicate_normalized_text"] += 1
        else:
            seen.add(row.pop("key"))
            output_rows[row["original_split"]].append(row)
    rng = random.Random(seed)
    additions = []
    for row in output_rows["train"]:
        if row["label"] == "good" and rng.random() < augment_fraction:
            changed = corrupt(row["text"], rng)
            if (
                changed
                and changed[0].casefold() not in labels
                and changed[0].casefold() not in seen
            ):
                text, error = changed
                seen.add(text.casefold())
                additions.append(
                    {
                        **row,
                        "id": row["id"] + "-synthetic",
                        "text": text,
                        "score": 0.35,
                        "label": "poor",
                        "error_type": error,
                        "source": "synthetic-from-dalaj",
                    }
                )
    output_rows["train"].extend(additions)
    destination = Path(output)
    for partition, records in output_rows.items():
        write_jsonl(destination / f"{partition}.jsonl", records)
    report = {
        "source_url": SETTINGS["source_url"],
        "source_sha256": sha256(archive),
        "license": "cc-by-4.0",
        "seed": seed,
        "source_counts": source_counts,
        "dropped": dict(dropped),
        "synthetic_training_rows": len(additions),
        "augmentation_version": "2: explicit infinitive-to-present verb whitelist",
        "synthetic_error_counts": dict(Counter(row["error_type"] for row in additions)),
        "counts": {name: len(records) for name, records in output_rows.items()},
        "class_counts": {
            name: dict(Counter(r["label"] for r in records))
            for name, records in output_rows.items()
        },
        "sha256": {name: sha256(destination / f"{name}.jsonl") for name in output_rows},
        "score_policy": "Heuristic 0.95 correct / 0.35 incorrect; source annotations are binary, not continuous grammar ratings",
    }
    save_json(destination / "provenance.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default=str(ROOT / "data/raw/dalaj.zip"))
    parser.add_argument("--output", default=str(ROOT / "data/processed"))
    args = parser.parse_args()
    archive = Path(args.archive)
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SETTINGS["source_url"], timeout=120) as response:
            archive.write_bytes(response.read())
    print(json.dumps(build(archive, args.output), indent=2))
