"""Required submission interface: JSONL {id,text} -> JSONL {id,score}."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

from sg.common import SETTINGS, seed_all


def read_records(path):
    def reject_constant(value):
        raise ValueError("Non-finite JSON constant")

    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            if len(line) > 2_000_000:
                raise ValueError(
                    f"Input line {line_number} exceeds the 2 MB safety limit"
                )
            try:
                row = json.loads(line, parse_constant=reject_constant)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid JSON on input line {line_number}") from exc
            if (
                not isinstance(row, dict)
                or "id" not in row
                or not isinstance(row.get("text"), str)
            ):
                raise ValueError(
                    f"Expected id and string text on input line {line_number}"
                )
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.batch_size < 1 or not 1 <= args.threads <= 64:
        parser.error("Batch size must be positive and threads must be 1–64")
    source, target = Path(args.input).resolve(), Path(args.output).resolve()
    if source == target:
        parser.error("Input and output must be different files")
    seed_all(SETTINGS["seed"], args.threads)
    from sg.inference import load_model, score_texts

    model, tokenizer = load_model(args.model, args.device)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=".scores-", suffix=".jsonl", dir=target.parent
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as output:
            pending = []

            def flush():
                scores = score_texts(
                    model,
                    tokenizer,
                    [row["text"] for row in pending],
                    batch_size=args.batch_size,
                    max_length=SETTINGS["max_length"],
                    overlap=SETTINGS["inference_overlap"],
                    minimum_weight=SETTINGS["minimum_window_weight"],
                    device=args.device,
                )
                for row, score in zip(pending, scores):
                    output.write(
                        json.dumps(
                            {"id": row["id"], "score": score},
                            ensure_ascii=False,
                            allow_nan=False,
                        )
                        + "\n"
                    )

            for row in read_records(source):
                pending.append(row)
                # A bounded buffer makes length sorting useful even when most texts need one window.
                if len(pending) == max(256, args.batch_size):
                    flush()
                    pending.clear()
            if pending:
                flush()
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
