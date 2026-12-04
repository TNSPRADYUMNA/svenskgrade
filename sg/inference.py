"""Windowed Swedish scoring; no silent truncation or substituted models."""

import math
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .common import ROOT, SETTINGS


def chunks(ids, size, overlap):
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError("Invalid window size or overlap")
    if not ids:
        return [[]]
    result = []
    for start in range(0, len(ids), size - overlap):
        result.append(ids[start : start + size])
        if start + size >= len(ids):
            break
    return result


def aggregate(values, minimum_weight=0.25):
    if (
        not values
        or not 0 <= minimum_weight <= 1
        or any(not math.isfinite(v) or not 0 <= v <= 1 for v in values)
    ):
        raise ValueError("Invalid window predictions")
    return float(
        (1 - minimum_weight) * sum(values) / len(values) + minimum_weight * min(values)
    )


@torch.inference_mode()
def score_texts(
    model,
    tokenizer,
    texts,
    batch_size=32,
    max_length=128,
    overlap=32,
    minimum_weight=0.25,
    device="cpu",
):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if not texts:
        return []
    encoded = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
    windows = []
    for owner, ids in enumerate(encoded):
        for chunk in chunks(
            ids, max_length - tokenizer.num_special_tokens_to_add(False), overlap
        ):
            values = tokenizer.build_inputs_with_special_tokens(chunk)
            windows.append(
                (
                    owner,
                    {
                        "input_ids": values,
                        "attention_mask": [1] * len(values),
                        "token_type_ids": [0] * len(values),
                    },
                )
            )
    windows.sort(key=lambda item: len(item[1]["input_ids"]))
    predictions = [[] for _ in texts]
    model.eval()
    for start in range(0, len(windows), batch_size):
        subset = windows[start : start + batch_size]
        batch = tokenizer.pad(
            [record for _, record in subset], padding=True, return_tensors="pt"
        )
        batch = {key: value.to(device) for key, value in batch.items()}
        probabilities = torch.sigmoid(model(**batch).logits[:, 0]).cpu().tolist()
        for (owner, _), probability in zip(subset, probabilities):
            predictions[owner].append(probability)
    return [
        0.0 if not text.strip() else aggregate(values, minimum_weight)
        for text, values in zip(texts, predictions)
    ]


def load_model(identifier=None, device="cpu"):
    revision = None
    if identifier is None:
        if (ROOT / "model/config.json").exists():
            identifier = str(ROOT / "model")
        else:
            import json

            manifest = ROOT / "hub_manifest.json"
            publication = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
            if not publication.get("published"):
                raise FileNotFoundError(
                    "No trained local model. Run train.py, or download the published model when hub_manifest.json is available."
                )
            identifier, revision = (
                publication["model_id"],
                publication["model_revision"],
            )
    tokenizer = AutoTokenizer.from_pretrained(
        identifier, revision=revision, trust_remote_code=False
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        identifier, revision=revision, use_safetensors=True, trust_remote_code=False
    )
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if parameters >= 1_300_000_000 or model.config.num_labels != 1:
        raise ValueError(
            "Checkpoint violates the parameter limit or expected single-logit interface"
        )
    return model.to(device).eval(), tokenizer
