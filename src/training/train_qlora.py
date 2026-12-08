"""QLoRA fine-tuning pipeline using Hugging Face Transformers, PEFT, and TRL."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from src.config import load_config, resolve_project_path


def build_bnb_config(model_cfg: dict[str, Any]) -> BitsAndBytesConfig | None:
    """Create a 4-bit QLoRA quantization config when CUDA and bitsandbytes are available."""
    if not model_cfg.get("use_4bit", True) or not torch.cuda.is_available():
        return None

    compute_dtype_name = model_cfg.get("bnb_4bit_compute_dtype", "float16")
    compute_dtype = getattr(torch, compute_dtype_name, torch.float16)

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=model_cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=model_cfg.get("use_double_quant", True),
    )


def build_lora_config(lora_cfg: dict[str, Any]) -> LoraConfig:
    """Build PEFT LoRA configuration from YAML settings."""
    return LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("lora_alpha", 32)),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=lora_cfg.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj"],
        ),
    )


def train(
    config_path: Path | None = None,
    base_model_override: str | None = None,
    epochs_override: int | None = None,
    dry_run: bool = False,
) -> Path:
    """Run QLoRA fine-tuning and save the resulting PEFT adapter."""
    cfg = load_config(config_path)
    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    train_cfg = cfg["training"]

    base_model_name = base_model_override or model_cfg["base_model_name"]
    output_dir = resolve_project_path(train_cfg["output_dir"])
    train_file = resolve_project_path(train_cfg["dataset_path"])
    eval_file = resolve_project_path(train_cfg["eval_dataset_path"])

    if not train_file.exists():
        raise FileNotFoundError(
            f"Training dataset not found at {train_file}. "
            "Run `python -m src.training.prepare_dataset` first."
        )

    data_files: dict[str, str] = {"train": str(train_file)}
    if eval_file.exists():
        data_files["eval"] = str(eval_file)
    dataset = load_dataset("json", data_files=data_files)

    lora_config = build_lora_config(lora_cfg)
    bnb_config = build_bnb_config(model_cfg)

    if dry_run:
        print(f"[DRY RUN] Base model: {base_model_name}")
        print(f"[DRY RUN] 4-bit QLoRA active: {bnb_config is not None}")
        print(f"[DRY RUN] Train samples: {len(dataset['train'])}")
        print(f"[DRY RUN] LoRA r={lora_config.r}, alpha={lora_config.lora_alpha}")
        print(f"[DRY RUN] Output dir: {output_dir}")
        return output_dir

    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "use_kernels": False,
        "device_map": "auto" if torch.cuda.is_available() else None,
    }
    if bnb_config is not None:
        model_kwargs["quantization_config"] = bnb_config
    else:
        model_kwargs["torch_dtype"] = (
            torch.float16 if torch.cuda.is_available() else torch.float32
        )

    model = AutoModelForCausalLM.from_pretrained(base_model_name, **model_kwargs)
    if bnb_config is not None:
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    num_epochs = epochs_override or int(train_cfg.get("num_train_epochs", 3))
    sft_args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=int(train_cfg.get("per_device_train_batch_size", 1)),
        gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 8)),
        learning_rate=float(train_cfg.get("learning_rate", 2e-4)),
        warmup_ratio=float(train_cfg.get("warmup_ratio", 0.05)),
        logging_steps=int(train_cfg.get("logging_steps", 10)),
        save_steps=int(train_cfg.get("save_steps", 50)),
        fp16=bool(train_cfg.get("fp16", True) and torch.cuda.is_available()),
        bf16=bool(train_cfg.get("bf16", False) and torch.cuda.is_available()),
        max_seq_length=int(model_cfg.get("max_seq_length", 1024)),
        dataset_text_field="text",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("eval"),
        args=sft_args,
    )
    trainer.train()

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Saved LoRA adapter and tokenizer to {output_dir}")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune LLM with QLoRA.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    train(
        config_path=args.config,
        base_model_override=args.base_model,
        epochs_override=args.epochs,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
