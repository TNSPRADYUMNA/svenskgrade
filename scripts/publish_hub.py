"""Publish a reviewed submission bundle. Credentials are read from stdin and held only in memory."""

import argparse
import getpass
import json
from pathlib import Path
import shutil
import sys
import time

from huggingface_hub import HfApi, get_token

from sg.common import ROOT, SETTINGS, save_json, sha256


def publish(api, namespace):
    ready = json.loads((ROOT / "cache/publish-ready.json").read_text(encoding="utf-8"))
    for relative, expected in ready["sha256"].items():
        if sha256(ROOT / relative) != expected:
            raise ValueError(f"Publication artifact changed: {relative}")
    model_id = namespace + "/svenskgrade-electra-small"
    dataset_id = namespace + "/svenskgrade-dalaj"
    staging = ROOT / "cache/dataset-upload"
    staging.mkdir(parents=True, exist_ok=True)
    for name in ("train.jsonl", "validation.jsonl", "test.jsonl", "provenance.json"):
        shutil.copy2(ROOT / "data/processed" / name, staging / name)
    shutil.copy2(ROOT / "cards/dataset.md", staging / "README.md")
    shutil.copy2(
        ROOT / "model/training-selection.jsonl", staging / "training-selection.jsonl"
    )
    api.create_repo(dataset_id, repo_type="dataset", private=False, exist_ok=True)
    data_commit = api.upload_folder(
        repo_id=dataset_id,
        repo_type="dataset",
        folder_path=staging,
        commit_message="Publish group-isolated DaLAJ data with provenance and training selection",
    )
    shutil.copy2(ROOT / "cards/model.md", ROOT / "model/README.md")
    shutil.copy2(ROOT / "LICENSE", ROOT / "model/LICENSE")
    shutil.copy2(ROOT / "NOTICE.md", ROOT / "model/NOTICE.md")
    api.create_repo(model_id, repo_type="model", private=False, exist_ok=True)
    model_commit = api.upload_folder(
        repo_id=model_id,
        repo_type="model",
        folder_path=ROOT / "model",
        commit_message="Publish evaluated Swedish ELECTRA grammaticality scorer",
    )
    save_json(
        ROOT / "hub_manifest.json",
        {
            "published": True,
            "model_id": model_id,
            "model_revision": model_commit.oid,
            "dataset_id": dataset_id,
            "dataset_revision": data_commit.oid,
            "model_sha256": sha256(ROOT / "model/model.safetensors"),
            "onnx_sha256": sha256(ROOT / "model/model.onnx"),
        },
    )
    save_json(
        ROOT / "dataset_manifest.json",
        {
            "published": True,
            "dataset_id": dataset_id,
            "dataset_revision": data_commit.oid,
        },
    )
    print(
        json.dumps(
            {
                "model_id": model_id,
                "model_revision": model_commit.oid,
                "dataset_id": dataset_id,
                "dataset_revision": data_commit.oid,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--token-stdin", action="store_true")
    parser.add_argument("--use-local-login", action="store_true")
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    # Piped stdin is not echoed. The token is never persisted by this script.
    if args.use_local_login:
        token = get_token()
    elif args.token_stdin:
        print("Waiting for Hugging Face credential on protected stdin.", flush=True)
        token = sys.stdin.readline().strip()
    else:
        token = getpass.getpass("Hugging Face token: ")
    if not token:
        raise ValueError("Missing Hugging Face credential")
    api = HfApi(token=token)
    account = api.whoami()["name"]
    if account.casefold() != args.namespace.casefold():
        raise ValueError("Authenticated account does not match requested namespace")
    print(
        f"Authenticated as {account}. Credential remains in process memory only.",
        flush=True,
    )
    deadline = time.monotonic() + 10800
    while not (ROOT / "cache/publish-ready.json").exists():
        if not args.wait:
            raise FileNotFoundError(
                "Publication bundle has not passed its final checks"
            )
        if time.monotonic() > deadline:
            raise TimeoutError("Publication bundle was not ready before the wait limit")
        time.sleep(5)
    publish(api, args.namespace)
