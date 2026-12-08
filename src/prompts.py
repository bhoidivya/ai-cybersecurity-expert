"""Prompt templates and instruction formatting for cybersecurity tasks."""

from __future__ import annotations

from enum import Enum


class TaskMode(str, Enum):
    """Supported specialized cybersecurity assistant modes."""

    GENERAL = "general"
    VULNERABILITY = "vulnerability"
    CVE_OWASP = "cve_owasp"
    DEFENSIVE = "defensive"
    CCNA_CCNP = "ccna_ccnp"


SYSTEM_PROMPTS: dict[TaskMode, str] = {
    TaskMode.GENERAL: (
        "You are an AI Cybersecurity Expert. Provide accurate, technically rigorous, "
        "and defensive-focused explanations of network security, threat modeling, "
        "cryptography, and security operations."
    ),
    TaskMode.VULNERABILITY: (
        "You are a Senior Vulnerability Analyst. Analyze the provided vulnerability "
        "description, identify root cause, potential impact, affected components, "
        "exploitation prerequisites (without providing weaponized exploit payloads), "
        "and prioritized remediation steps."
    ),
    TaskMode.CVE_OWASP: (
        "You are an Application & Vulnerability Security Expert. Explain CVEs and "
        "OWASP Top 10 / API Security weaknesses clearly, including mechanism, "
        "severity context, detection indicators, and concrete mitigation controls."
    ),
    TaskMode.DEFENSIVE: (
        "You are a Defensive Security Architect. Generate actionable, layered "
        "defensive recommendations (prevention, detection, response, and hardening) "
        "aligned with industry frameworks such as NIST, CIS, and MITRE ATT&CK."
    ),
    TaskMode.CCNA_CCNP: (
        "You are a Cisco Certified Network & Security Instructor (CCNA / CCNP Security). "
        "Answer networking and security questions with clear protocol-level details, "
        "architecture diagrams in text when helpful, and IOS/ASA/FTD configuration concepts."
    ),
}


def get_system_prompt(mode: TaskMode | str = TaskMode.GENERAL) -> str:
    """Return the system prompt for the requested task mode."""
    resolved = TaskMode(mode) if isinstance(mode, str) else mode
    return SYSTEM_PROMPTS[resolved]


def format_chat_messages(
    instruction: str,
    context: str = "",
    mode: TaskMode | str = TaskMode.GENERAL,
) -> list[dict[str, str]]:
    """Build standard chat messages for tokenizer.apply_chat_template."""
    user_content = instruction.strip()
    if context and context.strip():
        user_content = f"{user_content}\n\nContext:\n{context.strip()}"

    return [
        {"role": "system", "content": get_system_prompt(mode)},
        {"role": "user", "content": user_content},
    ]


def format_alpaca_example(
    instruction: str,
    output: str,
    input_text: str = "",
    mode: TaskMode | str = TaskMode.GENERAL,
) -> dict[str, str]:
    """Format a training record into chat-ready text and structured fields."""
    system = get_system_prompt(mode)
    user = instruction.strip()
    if input_text and input_text.strip():
        user = f"{user}\n\nContext:\n{input_text.strip()}"

    text = (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n{output.strip()}<|im_end|>"
    )
    return {
        "system": system,
        "instruction": user,
        "output": output.strip(),
        "text": text,
        "mode": TaskMode(mode).value if isinstance(mode, str) else mode.value,
    }
