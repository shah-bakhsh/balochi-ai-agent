# 🌍 Balochi AI Agent

[![Python Version](https://img.shields.io/badge/python-3.11%2B-blue.svg?style=flat-square)](https://www.python.org/)
[![Google ADK Version](https://img.shields.io/badge/Google--ADK-2.0-orange.svg?style=flat-square)](https://google.github.io/adk-docs/)
[![MCP Protocol](https://img.shields.io/badge/MCP-1.0.0-green.svg?style=flat-square)](https://modelcontextprotocol.io/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Hugging%20Face-yellow.svg?style=flat-square)](https://huggingface.co/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](https://opensource.org/licenses/MIT)
[![Build Status](https://img.shields.io/badge/tests-passing-brightgreen.svg?style=flat-square)](#testing)

> **The first multi-agent AI system for the Balochi language** — translation, OCR, and speech recognition powered by Google ADK 2.0, MCP (Model Context Protocol), and custom HuggingFace models.

<p align="center">
  <img src="thumbnail.png" alt="Balochi AI Agent Thumbnail" width="560" height="280">
</p>

---

## 📌 Table of Contents

- [Problem Statement](#-problem-statement)
- [Solution Overview](#-solution-overview)
- [System Architecture](#-system-architecture)
- [Project Directory Structure](#-project-directory-structure)
- [Quickstart & Setup](#-quickstart--setup)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Environment Variables](#environment-variables)
- [Usage Guide](#-usage-guide)
  - [Running the Agent](#running-the-agent)
  - [Downloading Model Weights Locally](#downloading-model-weights-locally)
- [MCP Server Interface](#-mcp-server-interface)
- [Security & Input Validation](#-security--input-validation)
- [Testing & Evaluations](#-testing--evaluations)
- [Deployment Guide](#-deployment-guide)
  - [Deploying to HuggingFace Spaces](#deploying-to-huggingface-spaces)
  - [Deploying to Google Cloud Run](#deploying-to-google-cloud-run)
- [Troubleshooting](#-troubleshooting)
- [Author & License](#-author--license)

---

## 🔍 Problem Statement

**Balochi is spoken by ~15 million people** across Pakistan, Iran, Afghanistan, and the Gulf states — yet it remains one of the most underserved languages in modern AI and NLP.

| Reality | Impact |
|:---|:---|
| **No mainstream translation APIs** support Balochi | Speakers are excluded from cross-language communication |
| **No OCR systems** recognize Balochi Nastaliq script | Historical documents, books, and signage cannot be digitized |
| **No speech recognition** exists for Balochi | Voice interfaces, accessibility tools, and audio transcription are impossible |
| **~15 million speakers, near-zero AI tooling** | An entire language community is invisible to the AI revolution |

Existing multilingual models (Google Translate, GPT, etc.) either do not support Balochi at all or produce unusable outputs. The language's unique Nastaliq script, diverse dialects, and limited digitized corpora present severe engineering challenges. **This project bridges that digital divide.**

---

## 💡 Solution Overview

**Balochi AI Agent** is a state-of-the-art multi-agent system that brings three core AI capabilities to the Balochi language:

| Capability | What it does | Powered by | Status |
|:---:|:---|:---|:---:|
| 🔤 **Translation** | Balochi ↔ English bidirectional translation | `Helsinki-NLP/opus-mt` (Urdu proxy) | Active / Production-Ready |
| 📷 **OCR** | Extract Balochi Nastaliq script from images | `shahbakhsh/balochi-ocr-gemma4` | Active / Production-Ready |
| 🎙️ **ASR** | Transcribe Balochi speech audio to text | `shahbakhsh/balochi-asr-gemma4` | Active / Production-Ready |

All three capabilities are orchestrated by a **single intelligent router** that validates inputs for safety, parses intents, and transfers execution to the specialized sub-agent — all built on the robust **Google ADK 2.0** framework.

---

## 🏗️ System Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                          BALOCHI AI AGENT                                │
│                     ADK 2.0 Multi-Agent System                           │
│                                                                          │
│                        ┌──────────────┐                                  │
│                        │  User Input  │                                  │
│                        └──────┬───────┘                                  │
│                               │                                          │
│                               ▼                                          │
│                 ┌─────────────────────────────┐                          │
│                 │   validate_user_input        │  ← Security gate        │
│                 │   (empty / length / injection)│    (input_validator.py) │
│                 └──────────────┬────────────────┘                        │
│                         pass ──┤── fail → rejection message              │
│                               │                                          │
│                               ▼                                          │
│                 ┌─────────────────────────────┐                          │
│                 │   classify_request           │  ← Heuristic router     │
│                 │   (keyword + signal scoring) │    (agent.py)           │
│                 └──────────────┬────────────────┘                        │
│                               │                                          │
│                               ▼                                          │
│                 ┌─────────────────────────────┐                          │
│                 │  Orchestrator LLM (Gemini)   │  ← Final routing       │
│                 │  balochi_orchestrator         │    decision             │
│                 └───┬─────────┼─────────┬──────┘                        │
│                     │         │         │                                │
│          ┌──────────┘         │         └──────────┐                    │
│          ▼                    ▼                     ▼                    │
│  ┌────────────────┐  ┌────────────────┐  ┌─────────────────┐           │
│  │ translation    │  │   ocr_agent    │  │    asr_agent    │           │
│  │ _agent         │  │                │  │                 │           │
│  │                │  │ Tool:          │  │ Tool:           │           │
│  │ Tool:          │  │ extract_       │  │ transcribe_     │           │
│  │ translate_     │  │ balochi_text   │  │ balochi_speech  │           │
│  │ balochi        │  │                │  │                 │           │
│  └───────┬────────┘  └───────┬────────┘  └────────┬────────┘           │
│          │                   │                     │                    │
│          └─────────┐         │         ┌───────────┘                    │
│                    ▼         ▼         ▼                                │
│          ┌───────────────────────────────────────┐                      │
│          │         MCP Server (server.py)        │                      │
│          │                                       │                      │
│          │  translate_balochi()     → HF API     │                      │
│          │  extract_balochi_text()  → HF API     │                      │
│          │  transcribe_balochi_speech() → HF API │                      │
│          └───────────────────────────────────────┘                      │
│                              │                                          │
│                              ▼                                          │
│                   HuggingFace Inference API                              │
│                   (Custom-trained models)                                │
└──────────────────────────────────────────────────────────────────────────┘
```

- **Input Validation**: The security gate ([input_validator.py](app/input_validator.py)) verifies that the input is non-empty, fits within length limitations, uses a secure file format, and has no prompt injection attacks.
- **Routing**: [agent.py](app/agent.py) scores input signal heuristics to check if the input is standard text, image path, or audio path. It then triggers Gemini Flash to officially transfer the session to the specialized sub-agent.
- **Sub-agents**: Each specialized agent ([translation_agent.py](app/translation_agent.py), [ocr_agent.py](app/ocr_agent.py), and [asr_agent.py](app/asr_agent.py)) uses their dedicated system instructions and MCP-exposing tool definitions.
- **MCP Server**: The Model Context Protocol server ([server.py](mcp_server/server.py)) handles API execution, automatic network retries, and fallback routing for Hugging Face inference.

---

## 📁 Project Directory Structure

```
balochi_ai_agent/
├── app/
│   ├── __init__.py              # Exports root_agent for agents-cli discovery
│   ├── __main__.py              # Entry point for `python -m app`
│   ├── agent.py                 # Root orchestrator (validate → classify → route)
│   ├── translation_agent.py     # Balochi ↔ English translation sub-agent
│   ├── ocr_agent.py             # Image → Balochi text sub-agent
│   ├── asr_agent.py             # Audio → Balochi text sub-agent
│   └── input_validator.py       # Input validation & prompt injection guard
├── mcp_server/
│   ├── __init__.py
│   └── server.py                # MCP tool server (3 HuggingFace tools)
├── evals/
│   ├── test_routing.json        # Evaluation: orchestrator routing decisions
│   └── test_tools.json          # Evaluation: sub-agent tool calls
├── tests/
│   ├── __init__.py
│   └── test_agent.py            # Automated Unit & Integration test suite
├── .env.example                 # Template for environment configuration
├── .gitignore                   # Safe configuration for Git exclusion rules
├── CONTEXT.md                   # Technical design & background context
├── download_model.py            # Local model weight downloader
├── pyproject.toml               # Package dependencies & entry point scripts
├── README.md                    # This developer documentation
└── test_all_tools.py            # Tool suite manual verification CLI script
```

---

## ⚡ Quickstart & Setup

### Prerequisites
- **Python 3.11 or newer**
- A **Google AI API key** (Gemini model orchestration)
- A **HuggingFace API token** (custom AI models inference)

### Installation
1. **Clone the repository**:
   ```bash
   git clone https://github.com/shahbakhsh/balochi-ai-agent.git
   cd balochi_ai_agent
   ```

2. **Set up a Virtual Environment**:
   ```bash
   python -m venv .venv
   
   # Activate on Linux/macOS:
   source .venv/bin/activate
   # Activate on Windows:
   .venv\Scripts\activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -e ".[dev]"
   ```

### Environment Variables
Copy `.env.example` to `.env` and fill in your API tokens:
```bash
cp .env.example .env
```
Ensure your `.env` contains:
```env
# Google AI API Key (required)
GOOGLE_API_KEY=your-gemini-api-key-here

# HuggingFace API Token (required for translation/OCR/ASR)
HF_TOKEN=your-huggingface-token-here

# Optional: Override the model (default: gemini-2.5-flash)
GOOGLE_GENAI_MODEL=gemini-2.5-flash
```

---

## 🎮 Usage Guide

### Running the Agent
You can start an interactive chat session with the Balochi AI agent using several methods:

**Using the `agents-cli` (Google ADK):**
```bash
agents-cli run app
```

**Using the `adk` CLI:**
```bash
adk run app
```

**Using Python modules directly:**
```bash
python -m app
```

**Using the global script command** (once installed in editable mode via pip):
```bash
balochi-ai
```

---

### Downloading Model Weights Locally
If you want to inspect, test, or run inference on the Balochi Translation model (`Bakhteyar/Balochi-Model`) locally:
```bash
python download_model.py
```
This utility loads your `HF_TOKEN` from the environment and pulls down `model.safetensors` alongside config structures to the local `models/Balochi_Model/` directory.

---

## 🔌 MCP Server Interface

The MCP server ([server.py](mcp_server/server.py)) runs over `stdio` transport. It exposes three developer tools:

### `translate_balochi`
- **Arguments**:
  - `text` (string): Text content to translate.
  - `direction` (string): Either `bal-to-en` (Balochi-to-English) or `en-to-bal` (English-to-Balochi).
- **Behavior**: Translates the text and returns a status dictionary.

### `extract_balochi_text`
- **Arguments**:
  - `image_path` (string): Absolute file path to an image containing Balochi text.
- **Behavior**: Extracts Nastaliq script from `.png`, `.jpg`, etc. using `shahbakhsh/balochi-ocr-gemma4`.

### `transcribe_balochi_speech`
- **Arguments**:
  - `audio_path` (string): Absolute file path to audio recording.
- **Behavior**: Transcribes Balochi voice content to text using `shahbakhsh/balochi-asr-gemma4`.

---

## 🛡️ Security & Input Validation

The system implements multi-layered security gates inside [input_validator.py](app/input_validator.py) to protect LLM prompts and APIs:

1. **Length Threshold**: Rejects any text inputs exceeding 2000 characters to prevent buffer issues or system overload.
2. **File Safety**: Enforces strict extension validation for inputs:
   - *Images*: PNG, JPG, JPEG, WEBP, BMP, TIFF
   - *Audio*: WAV, MP3, FLAC, OGG, M4A, AAC
3. **Prompt Injection Protection**: Employs 16 regex patterns to catch:
   - Instruction overrides (e.g. *"ignore previous instructions"*)
   - Delimiter escapes (e.g. `</system>`, `[INST]`)
   - Role hijack attempts (e.g. *"you are now a pirate"*)
   - Jailbreak codes (e.g. *"DAN mode"*, *"developer mode"*)

---

## 🧪 Testing & Evaluations

The project includes unit, integration, and routing evaluation test suites.

### Running Unit Tests
Unit tests run completely offline and mock out live network connections to verify code logic:
```bash
pytest tests/test_agent.py -v -s -k "not integration"
```

### Running Integration Tests
Integration tests test live HTTP connections against HuggingFace and Gemini models:
```bash
pytest tests/test_agent.py -v -s -k "integration"
```

### Running Routing & Tool Evaluations
Evaluate agent graph-routing accuracy with preset JSON test suites:
```bash
agents-cli eval app evals/
```

---

## 🚀 Deployment Guide

### Deploying to HuggingFace Spaces
You can deploy this agent as a Dockerized app in HuggingFace Spaces:

1. **Create a new Space** in [huggingface.co/spaces](https://huggingface.co/spaces):
   - Choose **Docker** as the SDK.
   - Choose **CPU Basic** (free tier is fully compatible).
2. **Create Dockerfile**: A `Dockerfile` is provided in the repository configuration:
   ```dockerfile
   FROM python:3.11-slim
   WORKDIR /app
   COPY . .
   RUN pip install --no-cache-dir -e .
   EXPOSE 8080
   CMD ["python", "-m", "app"]
   ```
3. **Configure Environment Variables**:
   Go to your Space settings and add:
   - `GOOGLE_API_KEY`
   - `HF_TOKEN`
4. **Push to HuggingFace Remote**:
   ```bash
   git remote add space https://huggingface.co/spaces/YOUR_USERNAME/balochi-ai-agent
   git push space main
   ```

### Deploying to Google Cloud Run
You can easily deploy to GCP Cloud Run using the `adk` deployment command:
```bash
adk deploy cloud_run \
  --project YOUR_GCP_PROJECT_ID \
  --region us-central1 \
  --service-name balochi-ai-agent \
  app
```

---

## 🛠️ Troubleshooting

- **Error: `429 RESOURCE_EXHAUSTED`**:
  *Cause:* Your Gemini API key has exceeded its free tier rate limit.
  *Fix:* Wait 1 minute or configure a paid billing tier in Google AI Studio.
- **Error: `503 Service Unavailable` on Hugging Face**:
  *Cause:* The custom translation, OCR, or ASR model is currently cold-booting on the Hugging Face server.
  *Fix:* The client includes automatic retries. Wait 20 seconds and resubmit your request.
- **Error: `HF_TOKEN not found`**:
  *Cause:* Your token is either missing or your `.env` file is not configured.
  *Fix:* Double check that your `.env` contains `HF_TOKEN=hf_...` and is loaded correctly.

---

## 📜 Author & License

Developed with 💖 by **Shah Bakhsh** — building open NLP infrastructure for underserved language communities.

This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for details.
