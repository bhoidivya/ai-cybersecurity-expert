"""Model loading and text generation service for the cybersecurity LLM."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from src.config import load_config, resolve_project_path
from src.prompts import TaskMode, format_chat_messages


class CybersecurityLLMService:
    """Manages base model + optional PEFT LoRA adapter inference."""

    def __init__(self, config_path: Path | None = None) -> None:
        self.cfg = load_config(config_path)
        self._model: Any = None
        self._tokenizer: Any = None
        self._adapter_loaded: bool = False

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    @property
    def adapter_loaded(self) -> bool:
        return self._adapter_loaded

    @property
    def base_model_name(self) -> str:
        return os.getenv("CYBERSEC_BASE_MODEL") or str(self.cfg["model"]["base_model_name"])

    def load(self) -> None:
        """Load tokenizer, base model (4-bit if CUDA available), and LoRA adapter."""
        if self.is_loaded:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        model_cfg = self.cfg["model"]
        base_name = self.base_model_name
        adapter_dir = resolve_project_path(model_cfg["adapter_dir"])

        self._tokenizer = AutoTokenizer.from_pretrained(
            base_name, trust_remote_code=True
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        model_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
            "use_kernels": False,
            "device_map": "auto" if torch.cuda.is_available() else None,
        }
        if model_cfg.get("use_4bit", True) and torch.cuda.is_available():
            dtype_name = model_cfg.get("bnb_4bit_compute_dtype", "float16")
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=model_cfg.get("bnb_4bit_quant_type", "nf4"),
                bnb_4bit_compute_dtype=getattr(torch, dtype_name, torch.float16),
                bnb_4bit_use_double_quant=model_cfg.get("use_double_quant", True),
            )
        else:
            model_kwargs["dtype"] = (
                torch.float16 if torch.cuda.is_available() else torch.bfloat16
            )

        base_model = AutoModelForCausalLM.from_pretrained(base_name, **model_kwargs)

        if adapter_dir.exists() and (adapter_dir / "adapter_config.json").exists():
            from peft import PeftModel

            self._model = PeftModel.from_pretrained(base_model, str(adapter_dir))
            self._adapter_loaded = True
        else:
            self._model = base_model
            self._adapter_loaded = False

        self._model.eval()

    def generate(
        self,
        instruction: str,
        context: str = "",
        mode: TaskMode | str = TaskMode.GENERAL,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        """Generate a cybersecurity response for the given prompt and mode."""
        if not self.is_loaded:
            self.load()

        import torch

        gen_cfg = self.cfg.get("generation", {})
        tokens = max_new_tokens or int(gen_cfg.get("max_new_tokens", 512))
        temp = temperature if temperature is not None else float(gen_cfg.get("temperature", 0.3))
        top_p = float(gen_cfg.get("top_p", 0.9))
        rep_penalty = float(gen_cfg.get("repetition_penalty", 1.1))

        messages = format_chat_messages(
            instruction=instruction, context=context, mode=mode
        )
        if hasattr(self._tokenizer, "apply_chat_template"):
            prompt_text = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt_text = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"

        inputs = self._tokenizer(prompt_text, return_tensors="pt")
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        do_sample = temp > 0.0
        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=tokens,
                do_sample=do_sample,
                temperature=temp if do_sample else None,
                top_p=top_p if do_sample else None,
                repetition_penalty=rep_penalty,
                pad_token_id=self._tokenizer.pad_token_id,
            )

        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = output_ids[0][prompt_len:]
        return str(self._tokenizer.decode(generated_ids, skip_special_tokens=True)).strip()
