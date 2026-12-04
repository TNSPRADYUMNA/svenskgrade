"""Download the exact public Swedish BERT checkpoint for the CPU pilot."""

from huggingface_hub import snapshot_download
from sg.common import ROOT

if __name__ == "__main__":
    print(
        snapshot_download(
            "KBLab/bert-base-swedish-cased",
            revision="ce7c3424687f042f1320e0528293d492c82918c4",
            local_dir=ROOT / "cache/bert-base",
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "vocab.txt",
                "tokenizer_config.json",
                "special_tokens_map.json",
            ],
        )
    )
