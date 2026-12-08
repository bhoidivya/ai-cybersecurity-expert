"""Streamlit frontend for the AI Cybersecurity Expert."""

from __future__ import annotations

import os
import requests
import streamlit as st

API_BASE_URL = os.getenv("CYBERSEC_API_URL", "http://127.0.0.1:8000")

MODE_OPTIONS = {
    "General Cybersecurity Q&A": "general",
    "Vulnerability Analysis": "vulnerability",
    "CVE & OWASP Explainer": "cve_owasp",
    "Defensive Recommendations": "defensive",
    "CCNA / CCNP Security Tutor": "ccna_ccnp",
}

EXAMPLE_PROMPTS = {
    "general": "Explain how TLS 1.3 improves both security and latency compared to TLS 1.2.",
    "vulnerability": "A web endpoint accepts a `url` query parameter and calls `requests.get(url)` server-side without IP validation.",
    "cve_owasp": "Explain OWASP A01:2021 Broken Access Control and how to prevent IDOR.",
    "defensive": "Provide a defense-in-depth ransomware protection strategy for an enterprise network.",
    "ccna_ccnp": "Explain how DHCP Snooping and Dynamic ARP Inspection (DAI) prevent Layer 2 MITM attacks.",
}


def check_health(api_url: str) -> dict | None:
    try:
        resp = requests.get(f"{api_url}/health", timeout=3)
        if resp.ok:
            return resp.json()
    except requests.RequestException:
        return None
    return None


def main() -> None:
    st.set_page_config(
        page_title="AI Cybersecurity Expert",
        page_icon="🛡️",
        layout="wide",
    )

    st.title("🛡️ AI Cybersecurity Expert — Fine-Tuned LLM")
    st.caption(
        "Technical cybersecurity assistant powered by Hugging Face Transformers, "
        "PEFT (QLoRA), FastAPI, and Streamlit."
    )

    with st.sidebar:
        st.header("Configuration")
        api_url = st.text_input("FastAPI Backend URL", value=API_BASE_URL).rstrip("/")
        selected_label = st.selectbox("Assistant Mode", list(MODE_OPTIONS.keys()))
        mode = MODE_OPTIONS[selected_label]

        temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.3, step=0.05)
        max_new_tokens = st.slider("Max New Tokens", min_value=64, max_value=1024, value=512, step=64)

        st.divider()
        health = check_health(api_url)
        if health:
            st.success("API Connected")
            st.write(f"**Base Model:** `{health['base_model']}`")
            st.write(f"**LoRA Adapter:** {'Loaded' if health['adapter_loaded'] else 'Not loaded (base model)'}")
        else:
            st.warning("FastAPI backend not reachable. Start it with `uvicorn src.api.main:app --reload`.")

        if st.button("Load Example Prompt"):
            st.session_state["prefill_question"] = EXAMPLE_PROMPTS[mode]

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    default_q = st.session_state.pop("prefill_question", "")
    with st.expander("Optional Technical Context (logs, CVE details, config snippet)", expanded=False):
        context_input = st.text_area("Context", height=100, placeholder="Paste vulnerability description, config, or log snippet...")

    prompt = st.chat_input("Ask a cybersecurity, CVE, OWASP, or CCNA/CCNP question...") or default_q

    if prompt:
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing... (first request loads the model and may take 30–90s)"):
                try:
                    resp = requests.post(
                        f"{api_url}/ask",
                        json={
                            "question": prompt,
                            "context": context_input,
                            "mode": mode,
                            "max_new_tokens": max_new_tokens,
                            "temperature": temperature,
                        },
                        timeout=300,
                    )
                    if not resp.ok:
                        detail = resp.text
                        try:
                            detail = resp.json().get("detail", detail)
                        except ValueError:
                            pass
                        st.error(f"Backend error ({resp.status_code}): {detail}")
                    else:
                        data = resp.json()
                        answer = data["answer"]
                        st.markdown(answer)
                        st.session_state["messages"].append({"role": "assistant", "content": answer})
                except requests.RequestException as exc:
                    st.error(f"Failed to reach FastAPI backend: {exc}")


if __name__ == "__main__":
    main()
