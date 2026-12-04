"""Fine-tune a compact Swedish ELECTRA; select checkpoints using DaLAJ validation only."""

import argparse
from collections import defaultdict
from importlib.metadata import distributions
import json
import math
from pathlib import Path
import platform
import random
import time

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error, roc_auc_score
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from sg.common import (
    ROOT,
    SETTINGS,
    read_jsonl,
    save_json,
    seed_all,
    sha256,
    write_jsonl,
)
from sg.inference import score_texts


def select_training(rows, maximum, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    chosen = []
    for key in keys:
        group = sorted(groups[key], key=lambda row: row["id"])
        if maximum and len(chosen) + len(group) > maximum:
            continue
        chosen.extend(group)
    return chosen


def metrics(rows, scores):
    target = [row["score"] for row in rows]
    good = [row["label"] == "good" for row in rows]
    return {
        "spearman": float(spearmanr(target, scores).statistic),
        "roc_auc": float(roc_auc_score(good, scores)),
        "rmse": float(np.sqrt(mean_squared_error(target, scores))),
        "samples": len(rows),
    }


def train(args):
    seed_all(SETTINGS["seed"], args.threads)
    from sg.audit import audit_data

    audit_data()
    destination = Path(args.output).resolve()
    if destination.exists():
        raise FileExistsError(
            "Use a new output directory to preserve earlier experiments"
        )
    destination.mkdir(parents=True)
    train_rows = select_training(
        read_jsonl(ROOT / "data/processed/train.jsonl"),
        args.max_train_rows,
        SETTINGS["seed"],
    )
    if args.exclude_synthetic:
        # Select groups before filtering: the real-example subset is identical to
        # the matched augmented run, so augmentation is the only changed factor.
        train_rows = [
            row for row in train_rows if row["source"] != "synthetic-from-dalaj"
        ]
    validation = read_jsonl(ROOT / "data/processed/validation.jsonl")
    assert not (
        {row["group"] for row in train_rows} & {row["group"] for row in validation}
    )
    write_jsonl(
        destination / "training-selection.jsonl",
        [{"id": row["id"], "group": row["group"]} for row in train_rows],
    )
    base = args.base_model or (
        str(ROOT / "cache/base")
        if (ROOT / "cache/base/config.json").exists()
        else SETTINGS["base_model"]
    )
    revision = (
        None
        if Path(base).exists()
        else (args.base_revision or SETTINGS["base_revision"])
    )
    if args.base_model and not Path(base).exists() and not args.base_revision:
        raise ValueError(
            "A remote experimental encoder requires a pinned --base-revision"
        )
    tokenizer = AutoTokenizer.from_pretrained(
        base, revision=revision, trust_remote_code=False
    )
    config = AutoConfig.from_pretrained(base, revision=revision)
    config.num_labels = 1
    config.problem_type = "multi_label_classification"
    config.id2label, config.label2id = {0: "grammatical"}, {"grammatical": 0}
    model = AutoModelForSequenceClassification.from_pretrained(
        base,
        revision=revision,
        config=config,
        trust_remote_code=False,
    )
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if parameters >= 1_300_000_000:
        raise ValueError("Parameter limit exceeded")
    if args.freeze_layers:
        encoder = model.base_model
        for parameter in encoder.embeddings.parameters():
            parameter.requires_grad = False
        if hasattr(encoder, "embeddings_project"):
            for parameter in encoder.embeddings_project.parameters():
                parameter.requires_grad = False
        for layer in encoder.encoder.layer[: args.freeze_layers]:
            for parameter in layer.parameters():
                parameter.requires_grad = False
    model.to(args.device)
    tokenized = tokenizer(
        [row["text"] for row in train_rows],
        truncation=True,
        max_length=SETTINGS["max_length"],
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=0.01,
    )
    total_steps = math.ceil(len(train_rows) / args.batch_size) * args.epochs
    warmup = max(1, int(total_steps * 0.1))

    def schedule(step):
        return (
            step / warmup
            if step < warmup
            else 0.5
            * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    configuration = {
        **vars(args),
        "seed": SETTINGS["seed"],
        "parameters": parameters,
        "trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "base_model": args.base_model or SETTINGS["base_model"],
        "base_revision": args.base_revision or SETTINGS["base_revision"],
        "real_rows": sum(row["source"] != "synthetic-from-dalaj" for row in train_rows),
        "synthetic_rows": sum(
            row["source"] == "synthetic-from-dalaj" for row in train_rows
        ),
        "selected_rows": len(train_rows),
        "validation_rows": len(validation),
        "data_sha256": {
            split: sha256(ROOT / f"data/processed/{split}.jsonl")
            for split in ("train", "validation")
        },
        "selection_sha256": sha256(destination / "training-selection.jsonl"),
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "python": platform.python_version(),
        "device": args.device,
        "score_policy": "0.95 correct; 0.35 incorrect; heuristic targets",
        "windowing": {
            key: SETTINGS[key]
            for key in ("max_length", "inference_overlap", "minimum_window_weight")
        },
    }
    save_json(destination / "training_config.json", configuration)
    (destination / "environment.txt").write_text(
        "\n".join(
            sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions())
        ),
        encoding="utf-8",
        newline="\n",
    )
    history, best_auc, step = [], -1.0, 0
    start_time = time.perf_counter()
    by_group = defaultdict(list)
    for i, row in enumerate(train_rows):
        by_group[row["group"]].append(i)
    for epoch in range(args.epochs):
        model.train()
        keys = sorted(by_group)
        random.Random(SETTINGS["seed"] + epoch).shuffle(keys)
        order = [index for key in keys for index in by_group[key]]
        losses = []
        for offset in range(0, len(order), args.batch_size):
            indices = order[offset : offset + args.batch_size]
            batch = tokenizer.pad(
                [
                    {key: values[i] for key, values in tokenized.items()}
                    for i in indices
                ],
                padding=True,
                return_tensors="pt",
            )
            batch = {key: value.to(args.device) for key, value in batch.items()}
            targets = torch.tensor(
                [train_rows[i]["score"] for i in indices],
                dtype=torch.float32,
                device=args.device,
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(**batch).logits[:, 0]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
            pairs = defaultdict(list)
            for position, i in enumerate(indices):
                pairs[train_rows[i]["group"]].append(position)
            ranks = []
            for positions in pairs.values():
                high = max(positions, key=lambda p: float(targets[p]))
                low = min(positions, key=lambda p: float(targets[p]))
                if float(targets[high] - targets[low]) > 0.1:
                    ranks.append(torch.relu(0.5 - (logits[high] - logits[low])))
            if ranks:
                loss = loss + args.ranking_weight * torch.stack(ranks).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Training loss became non-finite")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach()))
            step += 1
            if step % 25 == 0:
                elapsed = time.perf_counter() - start_time
                print(
                    f"epoch={epoch+1} step={step}/{total_steps} loss={np.mean(losses[-25:]):.4f} elapsed_s={elapsed:.1f}",
                    flush=True,
                )
        predictions = score_texts(
            model,
            tokenizer,
            [row["text"] for row in validation],
            batch_size=64,
            max_length=SETTINGS["max_length"],
            overlap=SETTINGS["inference_overlap"],
            device=args.device,
        )
        measured = metrics(validation, predictions)
        record = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(losses)),
            "validation": measured,
            "elapsed_seconds": time.perf_counter() - start_time,
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if measured["roc_auc"] > best_auc:
            best_auc = measured["roc_auc"]
            configuration["best_epoch"] = epoch + 1
            model.config.svenskgrade = configuration["windowing"]
            model.save_pretrained(destination / "best", safe_serialization=True)
            tokenizer.save_pretrained(destination / "best")
            save_json(destination / "best/experiment.json", configuration)
        save_json(destination / "history.json", history)
    save_json(destination / "training_config.json", configuration)
    print(f"Selected checkpoint: {destination/'best'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="checkpoints/electra-main")
    parser.add_argument("--max-train-rows", type=int, default=16000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--freeze-layers", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--ranking-weight", type=float, default=0.1)
    parser.add_argument("--exclude-synthetic", action="store_true")
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--base-revision", default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if (
        args.epochs < 1
        or args.batch_size < 1
        or not 0 <= args.freeze_layers <= 12
        or args.max_train_rows < 0
        or args.threads < 1
    ):
        parser.error("Invalid training settings")
    train(args)
