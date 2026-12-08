"""Unit and API tests for the AI Cybersecurity Expert project."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import app, get_llm_service
from src.config import load_config, resolve_project_path
from src.prompts import TaskMode, format_alpaca_example, format_chat_messages, get_system_prompt
from src.training.prepare_dataset import load_jsonl, prepare_datasets


class StubLLMService:
    """Lightweight stub for FastAPI endpoint testing without loading weights."""

    base_model_name = "stub/cybersec-model"
    is_loaded = True
    adapter_loaded = True

    def generate(
        self,
        instruction: str,
        context: str = "",
        mode: TaskMode | str = TaskMode.GENERAL,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        resolved_mode = TaskMode(mode) if isinstance(mode, str) else mode
        return f"[{resolved_mode.value}] Response for: {instruction[:40]}"


def test_config_loads() -> None:
    cfg = load_config()
    assert "model" in cfg
    assert "lora" in cfg
    assert "training" in cfg
    assert cfg["lora"]["r"] == 16


def test_prompts_cover_all_modes() -> None:
    for mode in TaskMode:
        prompt = get_system_prompt(mode)
        assert isinstance(prompt, str) and len(prompt) > 20

    msgs = format_chat_messages("What is SSRF?", context="requests.get(url)", mode=TaskMode.VULNERABILITY)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert "Context:\nrequests.get(url)" in msgs[1]["content"]

    formatted = format_alpaca_example("Explain TLS 1.3", "TLS 1.3 uses 1-RTT.", mode=TaskMode.GENERAL)
    assert "<|im_start|>assistant\nTLS 1.3 uses 1-RTT.<|im_end|>" in formatted["text"]


def test_prepare_datasets(tmp_path: Path) -> None:
    seed_path = resolve_project_path("data/seed_cybersec_instructions.jsonl")
    train_out = tmp_path / "train.jsonl"
    eval_out = tmp_path / "eval.jsonl"

    train_n, eval_n = prepare_datasets(seed_path=seed_path, train_out=train_out, eval_out=eval_out)
    assert train_n > 0
    assert eval_n >= 1
    assert len(load_jsonl(train_out)) == train_n
    assert len(load_jsonl(eval_out)) == eval_n


def test_fastapi_endpoints() -> None:
    app.dependency_overrides[get_llm_service] = lambda: StubLLMService()
    client = TestClient(app)

    root = client.get("/")
    assert root.status_code == 200
    assert root.json()["status"] == "running"

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["adapter_loaded"] is True

    ask_resp = client.post(
        "/ask",
        json={"question": "Explain BGP RPKI", "mode": "general"},
    )
    assert ask_resp.status_code == 200
    assert ask_resp.json()["mode"] == "general"
    assert "[general]" in ask_resp.json()["answer"]

    for endpoint, expected_mode in [
        ("/analyze-vulnerability", "vulnerability"),
        ("/explain-cve", "cve_owasp"),
        ("/defensive-recommendations", "defensive"),
        ("/ccna-ccnp", "ccna_ccnp"),
    ]:
        resp = client.post(endpoint, json={"input_text": "Sample security query"})
        assert resp.status_code == 200
        assert resp.json()["mode"] == expected_mode
        assert f"[{expected_mode}]" in resp.json()["answer"]

    app.dependency_overrides.clear()
