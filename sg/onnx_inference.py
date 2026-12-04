"""FP32 ONNX execution of the same trained checkpoint without importing PyTorch."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .windowing import chunks, aggregate


class OnnxScorer:
    def __init__(self, folder, threads=4):
        folder = Path(folder)
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if len(config.get("id2label", {})) != 1:
            raise ValueError("Expected a single-logit checkpoint")
        metadata = json.loads(
            (folder / "onnx-provenance.json").read_text(encoding="utf-8")
        )
        if metadata["parameters"] >= 1_300_000_000:
            raise ValueError("Model exceeds the parameter ceiling")
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.cls = self.tokenizer.token_to_id("[CLS]")
        self.sep = self.tokenizer.token_to_id("[SEP]")
        self.pad = self.tokenizer.token_to_id("[PAD]")
        if None in (self.cls, self.sep, self.pad):
            raise ValueError("Missing required special tokens")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.names = {item.name for item in self.session.get_inputs()}

    def score(
        self, texts, batch_size=32, max_length=128, overlap=32, minimum_weight=0.25
    ):
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        if not texts:
            return []
        windows = []
        for owner, encoding in enumerate(
            self.tokenizer.encode_batch(texts, add_special_tokens=False)
        ):
            windows.extend(
                (owner, [self.cls, *window, self.sep])
                for window in chunks(encoding.ids, max_length - 2, overlap)
            )
        windows.sort(key=lambda item: len(item[1]))
        scores = [[] for _ in texts]
        for start in range(0, len(windows), batch_size):
            subset = windows[start : start + batch_size]
            width = max(len(ids) for _, ids in subset)
            ids = np.full((len(subset), width), self.pad, dtype=np.int64)
            mask = np.zeros_like(ids)
            for i, (_, tokens) in enumerate(subset):
                ids[i, : len(tokens)] = tokens
                mask[i, : len(tokens)] = 1
            inputs = {
                "input_ids": ids,
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(ids),
            }
            logits = self.session.run(
                None, {key: value for key, value in inputs.items() if key in self.names}
            )[0][:, 0]
            if not np.isfinite(logits).all():
                raise ValueError("Model returned non-finite logits")
            probabilities = 1.0 / (
                1.0 + np.exp(-np.clip(logits.astype(np.float64), -700, 700))
            )
            for (owner, _), value in zip(subset, probabilities):
                scores[owner].append(float(value))
        return [
            0.0 if not text.strip() else aggregate(values, minimum_weight)
            for text, values in zip(texts, scores)
        ]
