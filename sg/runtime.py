"""Resolve published artifacts and select CUDA without importing PyTorch on CPU."""

import ctypes
import json
import os
from pathlib import Path

from .common import ROOT


def cuda_driver_available():
    try:
        driver = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        count = ctypes.c_int()
        return (
            driver.cuInit(0) == 0
            and driver.cuDeviceGetCount(ctypes.byref(count)) == 0
            and count.value > 0
        )
    except (OSError, AttributeError):
        return False


def automatic_device():
    if not cuda_driver_available():
        return "cpu"
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_artifact(identifier=None, backend="auto"):
    if identifier is not None and Path(identifier).is_dir():
        return Path(identifier)
    if identifier is None and (ROOT / "model/config.json").exists():
        return ROOT / "model"
    from huggingface_hub import snapshot_download

    revision = None
    if identifier is None:
        publication = json.loads(
            (ROOT / "hub_manifest.json").read_text(encoding="utf-8")
        )
        if not publication.get("published"):
            raise FileNotFoundError("No published trained checkpoint")
        identifier, revision = publication["model_id"], publication["model_revision"]
    common = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
    ]
    weights = (
        ["model.safetensors"]
        if backend == "torch"
        else ["model.onnx", "onnx-provenance.json"]
    )
    folder = Path(
        snapshot_download(
            identifier, revision=revision, allow_patterns=common + weights
        )
    )
    if backend == "auto" and not (folder / "model.onnx").exists():
        # HF safetensors checkpoints are also supported by the Torch path.
        # An execution/load error in a chosen backend is never substituted.
        folder = Path(
            snapshot_download(
                identifier,
                revision=revision,
                allow_patterns=common + ["model.safetensors"],
            )
        )
    return folder
