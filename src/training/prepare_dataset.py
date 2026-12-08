"""Prepare and split cybersecurity instruction datasets for QLoRA fine-tuning."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from src.config import load_config, resolve_project_path
from src.prompts import TaskMode, format_alpaca_example


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dictionaries."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def save_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    """Write a list of dictionaries to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def normalize_record(raw: dict[str, Any]) -> dict[str, str]:
    """Normalize an instruction record from local or Hugging Face datasets."""
    instruction = (
        raw.get("instruction")
        or raw.get("question")
        or raw.get("prompt")
        or ""
    )
    output = (
        raw.get("output")
        or raw.get("response")
        or raw.get("answer")
        or raw.get("chosen")
        or ""
    )
    input_text = raw.get("input") or raw.get("context") or ""
    mode = raw.get("mode", TaskMode.GENERAL.value)
    if mode not in {m.value for m in TaskMode}:
        mode = TaskMode.GENERAL.value

    return format_alpaca_example(
        instruction=str(instruction),
        output=str(output),
        input_text=str(input_text),
        mode=mode,
    )


def prepare_datasets(
    seed_path: Path,
    train_out: Path,
    eval_out: Path,
    eval_ratio: float = 0.15,
    seed: int = 42,
    hf_dataset: str | None = None,
    hf_limit: int = 500,
) -> tuple[int, int]:
    """Load, format, optionally augment from Hugging Face, and split datasets."""
    raw_records = load_jsonl(seed_path)

    if hf_dataset:
        from datasets import load_dataset  # imported lazily to keep CLI fast

        ds = load_dataset(hf_dataset, split="train")
        if hf_limit > 0:
            ds = ds.select(range(min(hf_limit, len(ds))))
        raw_records.extend(dict(row) for row in ds)

    formatted = [
        normalize_record(r)
        for r in raw_records
        if (r.get("instruction") or r.get("question") or r.get("prompt"))
        and (r.get("output") or r.get("response") or r.get("answer") or r.get("chosen"))
    ]

    rng = random.Random(seed)
    rng.shuffle(formatted)

    eval_count = max(1, int(len(formatted) * eval_ratio)) if len(formatted) > 1 else 0
    eval_records = formatted[:eval_count]
    train_records = formatted[eval_count:]

    save_jsonl(train_records, train_out)
    save_jsonl(eval_records, eval_out)
    return len(train_records), len(eval_records)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare cybersecurity instruction datasets for QLoRA."
    )
    parser.add_argument(
        "--seed-path",
        type=Path,
        default=resolve_project_path("data/seed_cybersec_instructions.jsonl"),
        help="Path to local seed JSONL dataset.",
    )
    parser.add_argument(
        "--hf-dataset",
        type=str,
        default=None,
        help="Optional Hugging Face dataset ID to merge (e.g. TrendMicro/Primus-Instruct).",
    )
    parser.add_argument(
        "--hf-limit",
        type=int,
        default=500,
        help="Max rows to pull from the Hugging Face dataset.",
    )
    parser.add_argument("--eval-ratio", type=float, default=0.15)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_out = resolve_project_path(cfg["training"]["dataset_path"])
    eval_out = resolve_project_path(cfg["training"]["eval_dataset_path"])

    train_n, eval_n = prepare_datasets(
        seed_path=args.seed_path,
        train_out=train_out,
        eval_out=eval_out,
        eval_ratio=args.eval_ratio,
        hf_dataset=args.hf_dataset,
        hf_limit=args.hf_limit,
    )
    print(f"Prepared {train_n} training examples -> {train_out}")
    print(f"Prepared {eval_n} evaluation examples -> {eval_out}")


if __name__ == "__main__":
    main()
