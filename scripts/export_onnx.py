"""Export the selected FP32 checkpoint and verify numerical parity before release."""

import argparse
import json
from pathlib import Path
import os
import shutil
import tempfile

import numpy as np
import torch

from sg.common import ROOT, save_json, sha256
from sg.inference import load_model, score_texts


def export(folder):
    with tempfile.TemporaryDirectory(prefix=".onnx-export-", dir=folder) as directory:
        return export_checked(folder, Path(directory))


def export_checked(folder, staging):
    model, tokenizer = load_model(str(folder), "cpu")
    torch.set_num_threads(4)
    sample = tokenizer(
        ["Den gamla bron är stor.", "Jag läser svenska."],
        padding=True,
        return_tensors="pt",
    )
    # Match wrapper argument order, not the tokenizer dictionary insertion order.
    names = ["input_ids", "attention_mask", "token_type_ids"]

    class Logits(torch.nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            ).logits

    with torch.inference_mode():
        torch.onnx.export(
            Logits(model).eval(),
            tuple(sample[name] for name in names),
            str(staging / "model.onnx"),
            input_names=names,
            output_names=["logits"],
            opset_version=17,
            dynamo=False,
            dynamic_axes={name: {0: "batch", 1: "sequence"} for name in names}
            | {"logits": {0: "batch"}},
        )
    for name in ("config.json", "tokenizer.json"):
        shutil.copy2(folder / name, staging / name)
    save_json(
        staging / "onnx-provenance.json",
        {
            "parameters": sum(p.numel() for p in model.parameters()),
            "source_sha256": sha256(folder / "model.safetensors"),
            "onnx_sha256": sha256(staging / "model.onnx"),
            "precision": "FP32",
            "opset": 17,
        },
    )
    from sg.onnx_inference import OnnxScorer

    texts = [
        "Den gamla bron är stor.",
        "Jag läser svenska.",
        "",
        "Jag läser svenska. " * 100,
    ]
    actual = OnnxScorer(staging).score(texts, batch_size=2)
    expected = score_texts(model, tokenizer, texts, batch_size=2)
    difference = max(abs(left - right) for left, right in zip(actual, expected))
    if difference > 2e-5:
        raise ValueError(f"ONNX parity check failed: {difference}")
    save_json(
        staging / "onnx-parity.json",
        {"max_absolute_error": difference, "tolerance": 2e-5, "cases": len(texts)},
    )
    for name in ("model.onnx", "onnx-provenance.json", "onnx-parity.json"):
        os.replace(staging / name, folder / name)
    print(
        json.dumps(
            {"onnx": str(folder / "model.onnx"), "max_absolute_error": difference}
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(ROOT / "model"))
    args = parser.parse_args()
    export(Path(args.model))
