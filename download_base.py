"""Fetch only the pinned upstream files required for downstream training."""

from huggingface_hub import snapshot_download
from sg.common import ROOT, SETTINGS

if __name__ == "__main__":
    path = snapshot_download(
        SETTINGS["base_model"],
        revision=SETTINGS["base_revision"],
        allow_patterns=[
            "config.json",
            "pytorch_model.bin",
            "vocab.txt",
            "tokenizer_config.json",
        ],
        local_dir=ROOT / "cache/base",
    )
    print(path)
