# AI Cybersecurity Expert – Fine-Tuned LLM

## Demo

![AI Cybersecurity Expert UI](screenshots/demo.png)

A modular cybersecurity assistant fine-tuned with **QLoRA / LoRA (PEFT)** on cybersecurity instruction datasets, served via **FastAPI** and **Streamlit**.

## Features
- **Network Security Concepts**: TLS 1.3, Zero Trust, BGP/RPKI, IDS/IPS, segmentation.
- **Vulnerability Analysis**: Root-cause, impact, and remediation breakdown from vulnerability descriptions.
- **CVE & OWASP Explanations**: Deep dives into CVEs (e.g., Log4Shell) and OWASP Top 10 weaknesses.
- **Defensive Recommendations**: Layered prevention, detection, and recovery controls.
- **CCNA / CCNP Security Q&A**: 802.1X/ISE, IPsec IKEv2, DHCP Snooping & DAI, Cisco IOS/ASA concepts.

## Tech Stack
- Python, PyTorch, Hugging Face `transformers`, `peft`, `bitsandbytes`, `trl`, `datasets`
- FastAPI + Uvicorn
- Streamlit

## Project Structure
```
ai-cybersecurity-expert/
├── configs/config.yaml                  # Model, LoRA, training, and API config
├── data/seed_cybersec_instructions.jsonl # Curated seed instruction dataset
├── src/
│   ├── config.py                        # YAML config loader
│   ├── prompts.py                       # Mode-specific system prompts & templates
│   ├── training/
│   │   ├── prepare_dataset.py           # Dataset formatting & train/eval split
│   │   └── train_qlora.py               # QLoRA fine-tuning script
│   ├── api/
│   │   ├── model_service.py             # Lazy HF + PEFT inference service
│   │   └── main.py                      # FastAPI endpoints
│   └── ui/
│       └── app.py                       # Streamlit chat interface
└── tests/                               # Unit & API tests
```

## Quickstart

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Note on VRAM**: `configs/config.yaml` defaults to `Qwen/Qwen2.5-1.5B-Instruct` with 4-bit QLoRA so it fits on 4 GB GPUs (e.g. GTX 1650). On 16 GB+ GPUs, you can switch `base_model_name` to a 7B/8B model.

### 2. Prepare the Dataset
```powershell
python -m src.training.prepare_dataset
```
Optionally merge an open-source Hugging Face cybersecurity dataset:
```powershell
python -m src.training.prepare_dataset --hf-dataset TrendMicro/Primus-Instruct --hf-limit 500
```

### 3. Fine-Tune with QLoRA
Validate setup with a dry run first:
```powershell
python -m src.training.train_qlora --dry-run
```
Run training:
```powershell
python -m src.training.train_qlora
```

### 4. Start the FastAPI Backend
```powershell
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```

### 5. Start the Streamlit Frontend
```powershell
streamlit run src/ui/app.py
```

### 6. Run Tests
```powershell
pytest
```
