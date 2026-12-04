import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from transformers import (
    BertTokenizerFast,
    ElectraConfig,
    ElectraForSequenceClassification,
)

from predict import read_records
from scripts.prepare_data import Groups, corrected_text, normalize, modal_corruptions
from sg.common import ROOT, SETTINGS, read_jsonl, save_json, sha256
from sg.inference import aggregate, chunks, load_model, score_texts
from scripts.train import select_training


def test_cpu_entry_points_do_not_import_training_libraries():
    code = (
        "import sys; import predict; import sg.onnx_inference; "
        "assert not ({'torch', 'transformers', 'sklearn', 'scipy'} & set(sys.modules))"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, timeout=30)


def test_modal_edits_use_real_verb_forms_and_skip_adverbs():
    for text in ("Jag kan inte komma.", "Jag kan också läsa.", "Jag kan xyz."):
        assert list(modal_corruptions(text)) == []
    assert list(modal_corruptions("Jag kan vara här.")) == [
        ("Jag kan är här.", "modal_inflection")
    ]
    assert list(modal_corruptions("Han kan läsa svenska.")) == [
        ("Han kan läser svenska.", "modal_inflection")
    ]


@pytest.fixture
def tiny_model(tmp_path):
    folder = tmp_path / "tiny"
    folder.mkdir()
    (folder / "vocab.txt").write_text(
        "\n".join(
            [
                "[PAD]",
                "[UNK]",
                "[CLS]",
                "[SEP]",
                "[MASK]",
                "Den",
                "gamla",
                "bron",
                "är",
                "stor",
                ".",
                "Jag",
                "läser",
                "svenska",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tokenizer = BertTokenizerFast(
        vocab_file=str(folder / "vocab.txt"), do_lower_case=False
    )
    tokenizer.save_pretrained(folder)
    torch.manual_seed(7)
    config = ElectraConfig(
        vocab_size=len(tokenizer),
        embedding_size=8,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=24,
        num_labels=1,
        problem_type="multi_label_classification",
    )
    model = ElectraForSequenceClassification(config)
    model.save_pretrained(folder, safe_serialization=True)
    return folder


def test_window_coverage_and_overlap():
    ids = list(range(1000))
    windows = chunks(ids, 126, 32)
    assert windows[0] == ids[:126] and windows[-1][-1] == 999
    assert {token for window in windows for token in window} == set(ids)
    assert all(len(window) <= 126 for window in windows)
    assert chunks([], 126, 32) == [[]]
    with pytest.raises(ValueError):
        chunks(ids, 10, 10)


def test_aggregation_penalizes_low_window_and_rejects_invalid_scores():
    assert aggregate([0.9]) == 0.9
    assert aggregate([0.9, 0.1]) < 0.5
    for invalid in ([float("nan")], [1.2], []):
        with pytest.raises(ValueError):
            aggregate(invalid)


def test_unicode_ids_and_invalid_records(tmp_path):
    source = tmp_path / "input.jsonl"
    source.write_text(
        '\ufeff{"id":42,"text":"Åäö"}\n{"id":"sv-2","text":""}\n', encoding="utf-8"
    )
    assert list(read_records(source)) == [
        {"id": 42, "text": "Åäö"},
        {"id": "sv-2", "text": ""},
    ]
    source.write_text('{"id":1,"text":null}', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        list(read_records(source))
    source.write_text('{"id":NaN,"text":"svenska"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        list(read_records(source))


def test_related_groups_and_correction_offsets():
    groups = Groups()
    groups.join("c", "b")
    groups.join("a", "c")
    assert groups.find("b") == groups.find("a")
    row = {
        "sentence": "Ett bil.",
        "label": "incorrect",
        "meta": {
            "error_span": {"start": 0, "stop": 3},
            "confusion_pair": {"correction": "En"},
        },
    }
    assert corrected_text(row) == "En bil."
    assert normalize("  En\n bil. ") == "En bil."


def test_group_selection_never_splits_related_rows():
    rows = [
        {"id": f"{group}-{i}", "group": group} for group in "abcd" for i in range(3)
    ]
    selected = select_training(rows, 7, 2026)
    assert selected == select_training(rows, 7, 2026)
    assert len(selected) == 6
    assert all(
        sum(row["group"] == group for row in selected) in {0, 3} for group in "abcd"
    )


def test_hf_reload_and_batch_scoring(tiny_model):
    model, tokenizer = load_model(str(tiny_model))
    scores = score_texts(
        model,
        tokenizer,
        ["Den gamla bron är stor.", "", "Jag läser svenska. " * 100],
        batch_size=2,
    )
    assert len(scores) == 3 and scores[1] == 0
    assert all(0 <= score <= 1 for score in scores)
    assert sum(p.numel() for p in model.parameters()) < 1_300_000_000


def test_runtime_selection_without_cuda_driver(monkeypatch):
    from sg import runtime

    def absent(_):
        raise OSError("No CUDA driver")

    monkeypatch.setattr(runtime.ctypes, "CDLL", absent)
    assert runtime.cuda_driver_available() is False


def test_auto_device_requires_driver_and_cuda_torch(monkeypatch):
    from sg import runtime

    monkeypatch.setattr(runtime, "cuda_driver_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert runtime.automatic_device() == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert runtime.automatic_device() == "cuda"


def test_onnx_matches_torch_and_preserves_long_text(tiny_model):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from scripts.export_onnx import export
    from sg.onnx_inference import OnnxScorer

    export(tiny_model)
    model, tokenizer = load_model(str(tiny_model))
    texts = ["Den gamla bron.", "", "Jag läser svenska. " * 100]
    expected = score_texts(model, tokenizer, texts, batch_size=2)
    actual = OnnxScorer(tiny_model).score(texts, batch_size=2)
    assert actual == pytest.approx(expected, abs=2e-5)
    # A CPU-only download contains no HF weight file. Exercise the real CLI
    # against that artifact subset, not just the scorer helper.
    (tiny_model / "model.safetensors").unlink()
    source, target = tiny_model / "input.jsonl", tiny_model / "scores.jsonl"
    source.write_text('{"id":"onnx-only","text":"Den gamla bron."}\n', encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "predict.py"),
            "--input",
            str(source),
            "--output",
            str(target),
            "--model",
            str(tiny_model),
            "--device",
            "cpu",
        ],
        cwd=ROOT,
        check=True,
        timeout=30,
    )
    assert read_jsonl(target)[0]["id"] == "onnx-only"


def test_predict_interface_and_atomic_error(tiny_model, tmp_path):
    source, target = tmp_path / "test.jsonl", tmp_path / "scores.jsonl"
    expected_ids = [1, "två", *range(2, 270)]
    source.write_text(
        "\n".join(
            json.dumps(
                {"id": identifier, "text": "Den gamla bron."}, ensure_ascii=False
            )
            for identifier in expected_ids
        )
        + "\n",
        encoding="utf-8",
    )
    command = [
        sys.executable,
        str(ROOT / "predict.py"),
        "--input",
        str(source),
        "--output",
        str(target),
        "--model",
        str(tiny_model),
        "--threads",
        "1",
    ]
    subprocess.run(command, check=True, timeout=60)
    rows = read_jsonl(target)
    assert [row["id"] for row in rows] == expected_ids
    assert all(set(row) == {"id", "score"} and 0 <= row["score"] <= 1 for row in rows)
    original = target.read_bytes()
    # Fail after the 256-record buffer has already written partial temporary
    # output; the previous completed output must still remain untouched.
    valid_input = source.read_text(encoding="utf-8")
    source.write_text(valid_input + '{"id":"bad","text":false}\n', encoding="utf-8")
    failed = subprocess.run(command, capture_output=True, timeout=60)
    assert failed.returncode != 0 and target.read_bytes() == original


def test_canonical_json_bytes(tmp_path):
    path = tmp_path / "result.json"
    save_json(path, {"text": "svenska"})
    assert b"\r" not in path.read_bytes()


def test_real_partition_isolation_when_available():
    folder = ROOT / "data/processed"
    if not (folder / "train.jsonl").exists():
        pytest.skip("Run python -m scripts.prepare_data to audit the real corpus")
    plan = ROOT / "results/experiment-plan.json"
    if plan.exists():
        registered = json.loads(plan.read_text(encoding="utf-8"))
        assert sha256(folder / "train.jsonl") == registered["data_sha256"]
    partitions = {
        name: read_jsonl(folder / f"{name}.jsonl")
        for name in ("train", "validation", "test")
    }
    previous_groups, previous_texts = set(), set()
    for name, rows in partitions.items():
        groups = {row["group"] for row in rows}
        texts = {normalize(row["text"]).casefold() for row in rows}
        assert not groups & previous_groups and not texts & previous_texts
        assert all("l1" not in row and "education_level" not in row for row in rows)
        assert all(row["original_split"] == name for row in rows)
        previous_groups.update(groups)
        previous_texts.update(texts)
