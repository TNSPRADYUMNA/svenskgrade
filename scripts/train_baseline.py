"""Lexical ablation trained only on the same group-selected training rows."""

import argparse
import time
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from sg.common import ROOT, SETTINGS, read_jsonl, save_json
from scripts.train import metrics, select_training

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-train-rows", type=int, default=16000)
    args = parser.parse_args()
    rows = select_training(
        read_jsonl(ROOT / "data/processed/train.jsonl"),
        args.max_train_rows,
        SETTINGS["seed"],
    )
    validation = read_jsonl(ROOT / "data/processed/validation.jsonl")
    model = make_pipeline(
        TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=50000,
            sublinear_tf=True,
        ),
        Ridge(alpha=10.0, solver="lsqr"),
    )
    started = time.perf_counter()
    model.fit([row["text"] for row in rows], [row["score"] for row in rows])
    predictions = np.clip(model.predict([row["text"] for row in validation]), 0, 1)
    save_json(
        ROOT / "results/lexical-validation.json",
        {
            **metrics(validation, predictions),
            "training_rows": len(rows),
            "fit_and_evaluate_seconds": time.perf_counter() - started,
        },
    )
    joblib.dump(model, ROOT / "baseline.joblib")
    print(metrics(validation, predictions))
