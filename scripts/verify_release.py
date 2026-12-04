"""Verify a published model can be loaded without credentials or a local training cache."""

import argparse
import json
from pathlib import Path
import tempfile

from huggingface_hub import HfApi, hf_hub_download
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from sg.common import ROOT, read_jsonl
from sg.inference import score_texts

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-unpublished", action="store_true")
    args = parser.parse_args()
    manifest = ROOT / "hub_manifest.json"
    if not manifest.exists():
        if args.allow_unpublished:
            print(
                "Hub publication is pending; interface and corpus audits are checked separately"
            )
            raise SystemExit(0)
        raise FileNotFoundError("No successful publication manifest")
    publication = json.loads(manifest.read_text(encoding="utf-8"))
    api = HfApi(token=False)
    model_info = api.model_info(
        publication["model_id"], revision=publication["model_revision"]
    )
    dataset_info = api.dataset_info(
        publication["dataset_id"], revision=publication["dataset_revision"]
    )
    if model_info.private or dataset_info.private:
        raise ValueError("Submission artifacts must be public")
    provenance_path = hf_hub_download(
        publication["dataset_id"],
        "provenance.json",
        repo_type="dataset",
        revision=publication["dataset_revision"],
        token=False,
    )
    provenance = json.loads(Path(provenance_path).read_text(encoding="utf-8"))
    experiment_path = hf_hub_download(
        publication["model_id"],
        "experiment.json",
        revision=publication["model_revision"],
        token=False,
    )
    experiment = json.loads(Path(experiment_path).read_text(encoding="utf-8"))
    for split in ("train", "validation"):
        if experiment["data_sha256"][split] != provenance["sha256"][split]:
            raise ValueError(
                "Published model was trained against a different dataset revision"
            )
    from sg.common import sha256

    for split in ("train", "validation", "test"):
        path = hf_hub_download(
            publication["dataset_id"],
            split + ".jsonl",
            repo_type="dataset",
            revision=publication["dataset_revision"],
            token=False,
        )
        if sha256(path) != provenance["sha256"][split]:
            raise ValueError(
                "Published dataset fingerprint differs from its provenance"
            )
    tokenizer = AutoTokenizer.from_pretrained(
        publication["model_id"], revision=publication["model_revision"], token=False
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        publication["model_id"],
        revision=publication["model_revision"],
        token=False,
        use_safetensors=True,
    )
    parameters = sum(p.numel() for p in model.parameters())
    if parameters >= 1_300_000_000:
        raise ValueError("Published model exceeds the parameter ceiling")
    torch.set_num_threads(4)
    for name, expected in (
        ("model.safetensors", publication["model_sha256"]),
        ("model.onnx", publication.get("onnx_sha256")),
    ):
        if expected:
            path = hf_hub_download(
                publication["model_id"],
                name,
                revision=publication["model_revision"],
                token=False,
            )
            if sha256(path) != expected:
                raise ValueError("Published model fingerprint mismatch: " + name)
    scores = score_texts(
        model,
        tokenizer,
        [
            "Den gamla bron över älven renoverades förra sommaren.",
            "Förra året vi reste till Japan.",
        ],
    )
    assert len(scores) == 2 and all(0 <= score <= 1 for score in scores)
    if publication.get("onnx_sha256"):
        from huggingface_hub import snapshot_download
        from sg.onnx_inference import OnnxScorer

        folder = snapshot_download(
            publication["model_id"],
            revision=publication["model_revision"],
            token=False,
            allow_patterns=[
                "config.json",
                "model.onnx",
                "onnx-provenance.json",
                "tokenizer.json",
            ],
        )
        onnx_scores = OnnxScorer(folder).score(
            [
                "Den gamla bron över älven renoverades förra sommaren.",
                "Förra året vi reste till Japan.",
            ]
        )
        if max(abs(a - b) for a, b in zip(scores, onnx_scores)) > 2e-5:
            raise ValueError("Published ONNX and HF checkpoints disagree")
    print(
        json.dumps(
            {
                "public_model": model_info.id,
                "public_dataset": dataset_info.id,
                "parameters": parameters,
                "smoke_scores": scores,
            },
            ensure_ascii=True,
            indent=2,
        )
    )
